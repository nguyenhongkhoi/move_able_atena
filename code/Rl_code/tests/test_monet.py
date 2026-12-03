"""Kiểm mô hình MONET (2026-11-30): active warden, cận Prop. 2.2, chi Cor. 2.3, Gamma0 (22)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from common.config_manager import apply_experiment, load_config, set_by_dotted
from common.seed import restore_torch_rng, torch_rng_state
from envs import CovertMAEnv
from envs.beamforming import sinr
from envs.robust_aod import K0, gamma0_aod, theta_bound

CFG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _cfg(exp: str = "monet_pmax", **sets) -> dict:
    cfg = apply_experiment(load_config(CFG), exp)
    set_by_dotted(cfg, "time.N_s", 12)
    set_by_dotted(cfg, "time.T_b", 4)
    set_by_dotted(cfg, "beamforming.wmmse_iters", 3)
    set_by_dotted(cfg, "env.pga_target_iters", 2)
    for k, v in sets.items():
        set_by_dotted(cfg, k.replace("__", "."), v)
    return cfg


def test_dims():
    env = CovertMAEnv(_cfg(), n_envs=2, device="cpu", seed=0)
    N = env.N
    assert env.act_dim == 3 * N + 1                     # bỏ margin
    base = CovertMAEnv(_cfg(monet__obs_extra=False), n_envs=2, device="cpu", seed=0)
    assert env.obs_dim == base.obs_dim + 4
    obs = env.reset(seed=1, p_max_dBm=30.0)
    assert obs.shape == (2, env.obs_dim) and torch.isfinite(obs).all()


def test_fourier_networks_follow_the_monet_agent_interface():
    from networks.factory import build_actor, build_critic, n_params

    obs = torch.randn(3, 172)
    cfg = {"type": "fourier", "log_std_init": -1.0}
    actor = build_actor(172, 19, cfg)
    critic = build_critic(172, cfg)
    actor.set_bias(0, 1.1)
    assert actor.mean[-1].bias[0].item() == pytest.approx(1.1)
    assert actor.dist(obs).mean.shape == (3, 19)
    assert critic(obs).shape == (3,)
    (actor.mean_fn(obs).square().mean() + critic(obs).square().mean()).backward()
    for enc in (actor.mean[0].enc, critic.features.enc):
        assert torch.isfinite(enc.weight.grad).all() and torch.any(enc.weight.grad != 0)

    qc_cfg = {**cfg, "type": "vqc"}
    assert n_params(build_actor(172, 19, qc_cfg)) - n_params(actor) == 64
    assert n_params(build_critic(172, qc_cfg)) - n_params(critic) == 64


def test_actor_trial_uses_shared_critic_and_equivalent_frozen_amplitude():
    from networks.amplitude import AmplitudeFeatures
    from networks.factory import build_actor, build_critic, n_params
    from networks.fourier import FourierFeatures
    from networks.mlp import ValueNet

    amplitude = load_config(CFG.with_name("qppo_amplitude_mlp.yaml"))["network"]
    fourier = load_config(CFG.with_name("ppo_fourier_mlp.yaml"))["network"]
    obs_dim, act_dim = 172, 19
    critics = [build_critic(obs_dim, cfg) for cfg in (amplitude, fourier)]
    assert all(isinstance(critic, ValueNet) for critic in critics)
    assert n_params(critics[0]) == n_params(critics[1])
    actor = build_actor(obs_dim, act_dim, amplitude)
    features = actor.mean[0]
    assert isinstance(features, AmplitudeFeatures)
    assert isinstance(build_actor(obs_dim, act_dim, fourier).mean[0], FourierFeatures)

    unitary = features.unitary()
    torch.testing.assert_close(unitary.mH @ unitary, torch.eye(16, dtype=unitary.dtype), rtol=2e-5, atol=2e-6)
    obs = torch.cat([torch.zeros(1, obs_dim), torch.randn(7, obs_dim)])
    mean = actor.mean_fn(obs)
    assert mean.shape == (8, act_dim)
    mean.square().sum().backward()
    for param in (features.enc.weight, features.local_angles, features.strong_angles):
        assert torch.isfinite(param.grad).all() and torch.any(param.grad != 0)
    frozen = features.freeze()
    torch.testing.assert_close(frozen(obs), features(obs), rtol=2e-5, atol=2e-6)
    actor.mean[0] = frozen
    torch.testing.assert_close(actor.mean_fn(obs), mean, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("qubits,readout,local_block,width", [
    (4, "zz_ring", True, 4),
    (4, "z_zz_all", True, 10),
    (6, "zz_ring", True, 6),
    (6, "z_zz_all", True, 21),
    (4, "zz_ring", False, 4),
    (6, "z_zz_all", False, 21),
])
def test_qimarl_ablation_frozen_readout(qubits, readout, local_block, width):
    from networks.amplitude import AmplitudeFeatures

    features = AmplitudeFeatures(172, qubits, 2, readout=readout, local_block=local_block)
    assert features.out_dim == width
    assert ("local_angles" in features.state_dict()) == local_block
    obs = torch.cat((torch.zeros(1, 172), torch.randn(3, 172)))
    expected = features(obs)
    assert expected.shape == (4, width)
    expected.sum().backward()
    assert torch.isfinite(features.strong_angles.grad).all()
    torch.testing.assert_close(features.freeze()(obs), expected.detach(), rtol=2e-5, atol=2e-6)


def test_qimarl_matched_actor_preserves_critics():
    from networks.factory import build_actor, build_critic, n_params

    cfg_h = load_config(CFG.with_name("qppo_amplitude_mlp.yaml"))["network"]
    cfg_m = load_config(CFG.with_name("ppo_mlp_matched_amp.yaml"))["network"]
    h = n_params(build_actor(172, 19, cfg_h))
    m = n_params(build_actor(172, 19, cfg_m))
    assert abs(m - h) / h < 0.02
    assert n_params(build_critic(172, cfg_h)) == n_params(build_critic(172, cfg_m)) == 11251


@pytest.mark.parametrize("plan_name", ["monet_qimarl_table", "monet_qimarl_ablation"])
def test_qimarl_checkpoint_validation_samples_channels_on_cpu(plan_name, monkeypatch):
    import argparse
    import json
    from types import SimpleNamespace

    import evaluation
    from common.config_manager import add_common_args, config_from_args
    from common.qimarl_protocol import VALIDATION_SEED
    from monet_plan import build_jobs
    from networks.factory import build_actor
    from train import evaluate_during_train

    plan = CFG.parent.parent / "plans" / f"{plan_name}.json"
    job = next(j for j in build_jobs(json.loads(plan.read_text(encoding="utf-8")))
               if j["method"] in ("qppo_amplitude_mlp", "qppo_amplitude_6q_all"))
    cfg = config_from_args(add_common_args(argparse.ArgumentParser()).parse_args(job["args"]))
    cfg["time"].update(N_s=2, T_b=2)
    cfg["env"]["pga_target_iters"] = 1
    cfg["beamforming"]["wmmse_iters"] = 1
    actor = build_actor(172, 19, cfg["network"])
    if job["method"] == "qppo_amplitude_6q_all":
        assert actor.mean[0].out_dim == 21
        assert actor.mean[-1].weight.shape == (19, 21)
    observed = []

    class ValidationEnv(CovertMAEnv):
        def reset(self, *args, **kwargs):
            observed.append((self.sampling_device.type, self.B, kwargs["seed"], kwargs["p_max_dBm"]))
            return super().reset(*args, **kwargs)

    monkeypatch.setattr(evaluation, "CovertMAEnv", ValidationEnv)
    agent = SimpleNamespace(inference_action=lambda: actor.deterministic)
    metrics = evaluate_during_train(cfg, agent, torch.device("cpu"))
    assert math.isfinite(metrics["R_bar"])
    assert observed == [("cpu", 32, VALIDATION_SEED, p) for p in (0.0, 10.0, 20.0, 30.0)]


def test_qimarl_unseen_aod_uses_larger_radius_known_to_ap():
    from common.qimarl_protocol import CONDITIONS, configure_test
    from evaluation import _cfg_for

    cfg = _cfg("monet_fd")
    configure_test(cfg)
    shifted = _cfg_for(cfg, tuple(CONDITIONS["unseen_aod"].items()))
    nominal, unseen = [CovertMAEnv(c, n_envs=3, device="cpu") for c in (cfg, shifted)]
    for env in (nominal, unseen):
        env.skip_obs_features = True
        env.reset(seed=cfg["eval"]["eval_seed_base"], p_max_dBm=30.0)
    torch.testing.assert_close(nominal.mon["rho_true"], unseen.mon["rho_true"], rtol=0, atol=0)
    eps_rho = unseen.est_model()["eps_rho"]
    assert torch.all(eps_rho > nominal.est_model()["eps_rho"])
    torch.testing.assert_close(eps_rho, unseen.mon["eps_a"] * shifted["monet"]["L_rho"])
    observed_error = torch.linalg.vector_norm(unseen.mon["rho_hat"] - unseen.mon["rho_true"][:, :1], dim=-1)
    assert torch.all(observed_error <= eps_rho[:, None, None] + 1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("corr", [1.0, 0.8])
def test_qimarl_cpu_sampling_matches_cuda_channels(corr):
    from dataclasses import fields

    cfg = _cfg("monet_fd", monet__data_fading_corr=corr)
    envs = [CovertMAEnv(cfg, n_envs=3, device=device, sampling_device="cpu") for device in ("cpu", "cuda:0")]
    for env in envs:
        env.skip_obs_features = True
        env.reset(seed=200007, p_max_dBm=30.0)
    cpu, gpu = envs
    for a, b in ((cpu.geo, gpu.geo), (cpu.blocks, gpu.blocks)):
        for field in fields(a):
            torch.testing.assert_close(getattr(a, field.name), getattr(b, field.name).cpu(), rtol=0, atol=0)
    for name in cpu.mon:
        torch.testing.assert_close(cpu.mon[name], gpu.mon[name].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cpu.truth()["Hc"], gpu.truth()["Hc"].cpu(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["qppo_amplitude_mlp", "ppo_fourier_mlp"])
def test_actor_trial_full_duplex_config_and_checkpoint(name, tmp_path):
    import argparse
    import json

    from agents import LagPPO
    from common.config_manager import add_common_args, config_from_args
    from evaluate import load_policy
    from monet_plan import build_jobs

    plan_path = CFG.parent.parent / "plans" / "monet_actor_trial.json"
    jobs = build_jobs(json.loads(plan_path.read_text(encoding="utf-8")))
    job = next(job for job in jobs if job["method"] == name)
    parser = add_common_args(argparse.ArgumentParser())
    cfg = config_from_args(parser.parse_args(job["args"]))
    direct = config_from_args(parser.parse_args(["--config", str(CFG.with_name(f"{name}.yaml"))]))
    assert cfg == direct
    assert cfg["experiment"] == "monet_fd"
    assert cfg["eval"]["validation_seed_base"] != cfg["eval"]["eval_seed_base"]
    set_by_dotted(cfg, "time.N_s", 4)
    set_by_dotted(cfg, "time.T_b", 2)
    device = torch.device("cpu")
    env = CovertMAEnv(cfg, n_envs=2, device=device)
    assert env.data_jamming and env.data_jam_feedback
    env.skip_obs_features = True
    obs = env.reset(seed=2, p_max_dBm=30)
    assert obs.shape == (2, 172) and env.act_dim == 19
    assert torch.all(env.mon["data_noise_true"] > 1)

    agent = LagPPO(env.obs_dim, env.act_dim, cfg, device)
    agent.obs_rms.update(obs)
    actor = agent.actor
    torch.save({"agent": agent.state_dict()}, tmp_path / "best_model.pt")
    expected = agent.policy_action(obs)
    torch.testing.assert_close(agent.inference_action()(obs), expected, rtol=2e-5, atol=2e-6)
    assert agent.actor is actor and all(param.requires_grad for param in actor.parameters())
    policy = load_policy(cfg, tmp_path, "best_model.pt", device)
    torch.testing.assert_close(policy.act(env, obs), expected, rtol=2e-5, atol=2e-6)


def test_full_duplex_observation_and_block_feedback():
    for antennas, obs_dim in ((4, 142), (6, 172), (8, 202)):
        env = CovertMAEnv(_cfg("monet_fd", system__N=antennas), n_envs=2, device="cpu")
        env.skip_obs_features = True
        obs = env.reset(seed=1, p_max_dBm=30)
        assert obs.shape == (2, obs_dim) and env.act_dim == 3 * antennas + 1
        assert torch.isfinite(obs).all()
        reported = env.mon["data_noise_est"]
        torch.testing.assert_close(obs[:, -3:], reported[:, 0].log().float())
        torch.testing.assert_close(obs[:, 2 * antennas:2 * antennas + 2 * env.L],
                                   env.mon["rho_hat"][:, 0, :env.L].flatten(1).float())
        for _ in range(env.T_b):
            obs, _, _, _, info = env.step_controls(W_fixed=env.W_prev)
            torch.testing.assert_close(info["data_noise_est"], reported[:, 0])
        torch.testing.assert_close(obs[:, -3:], reported[:, 1].log().float())


def test_data_jam_drift_preserves_first_slot_and_feedback():
    block = CovertMAEnv(_cfg("monet_fd"), n_envs=4, device="cpu")
    drifting = CovertMAEnv(_cfg("monet_fd", monet__data_fading_corr=0.8), n_envs=4, device="cpu")
    for env in (block, drifting):
        env.skip_obs_features = True
        env.reset(seed=7, p_max_dBm=30)

    static_noise = block.mon["data_noise_true"]
    drifting_noise = drifting.mon["data_noise_true"]
    torch.testing.assert_close(static_noise[:, :, 0], drifting_noise[:, :, 0], rtol=0, atol=0)
    torch.testing.assert_close(block.mon["data_noise_est"], drifting.mon["data_noise_est"], rtol=0, atol=0)
    assert torch.any(drifting_noise[:, :, 1] != drifting_noise[:, :, 0])
    torch.testing.assert_close(block.user_noise(oracle=True), drifting.user_noise(oracle=True), rtol=0, atol=0)
    drifting.step_controls(W_fixed=drifting.W_prev)
    torch.testing.assert_close(drifting.user_noise(oracle=True), drifting_noise[:, 0, 1], rtol=0, atol=0)
    torch.testing.assert_close(drifting.user_noise(), block.user_noise(), rtol=0, atol=0)


def test_full_duplex_same_pilot_channel_and_detector_but_rate_uses_true_interference():
    pilot = CovertMAEnv(_cfg("monet_fd_pilot_control"), n_envs=3, device="cpu")
    fd = CovertMAEnv(_cfg("monet_fd", monet__data_jam_feedback=False), n_envs=3, device="cpu")
    for env in (pilot, fd):
        env.skip_obs_features = True
    old_obs = pilot.reset(seed=4, p_max_dBm=30)
    fd_obs = fd.reset(seed=4, p_max_dBm=30)
    torch.testing.assert_close(old_obs, fd_obs, rtol=0, atol=0)
    torch.testing.assert_close(pilot.gen.get_state(), fd.gen.get_state(), rtol=0, atol=0)
    assert pilot.p_th == fd.p_th

    W = pilot.W_prev
    _, _, _, _, clean = pilot.step_controls(W_fixed=W)
    _, _, _, _, jammed = fd.step_controls(W_fixed=W)
    torch.testing.assert_close(jammed["P_w_true"], clean["P_w_true"], rtol=0, atol=0)
    torch.testing.assert_close(jammed["dep"], clean["dep"], rtol=0, atol=0)
    assert torch.all(jammed["R_sum"] < clean["R_sum"])
    Hc = fd.truth()["Hc"]
    expected = torch.log2(1.0 + sinr(Hc, fd.W_prev, jammed["data_noise_true"])).sum(-1)
    torch.testing.assert_close(jammed["R_sum"], expected)


def test_full_duplex_whitening_uses_report_and_preserves_warden_link():
    env = CovertMAEnv(_cfg("monet_fd"), n_envs=3, device="cpu")
    env.skip_obs_features = True
    env.reset(seed=5, p_max_dBm=30)
    report = env.user_noise()
    for oracle in (False, True):
        noise = env.user_noise(oracle)
        raw = env.est_model(oracle=oracle)
        scaled = env.est_model(oracle=oracle, normalize_users=True)
        torch.testing.assert_close(scaled["h0"], raw["h0"], rtol=0, atol=0)
        torch.testing.assert_close(scaled["G0"], raw["G0"], rtol=0, atol=0)
        torch.testing.assert_close(scaled["Sigma_k"], raw["Sigma_k"] / noise[..., None, None])
        torch.testing.assert_close(sinr(scaled["Hc"], env.W_prev), sinr(raw["Hc"], env.W_prev, noise))

    import sys
    from common.paths import BASELINE_DIR
    sys.path.insert(0, str(BASELINE_DIR))
    from bsum_pda.policy import BSUMPDAPolicy
    from envs.channel import channels, field_response
    bsum = BSUMPDAPolicy(env.cfg, env.device)
    rho, gains, mask = bsum._model(env)
    rec = channels(field_response(env.T, rho, mask), gains)
    est = env.estimates()
    torch.testing.assert_close(rec[:, 1:], est["Hc"] / report.sqrt()[..., None])
    torch.testing.assert_close(rec[:, 0], est["h0"])


def test_full_duplex_no_jam_and_resumed_interference_rng():
    cfg = _cfg("monet_fd", monet__P_J_dBm=None, monet__c_a=0.0)
    env = CovertMAEnv(cfg, n_envs=2, device="cpu")
    obs = env.reset(seed=6, p_max_dBm=30)
    assert torch.isfinite(obs).all()
    assert torch.all(env.user_noise(oracle=True) == 1.0)
    assert torch.all(env.user_noise() >= 1.0)

    saved = env.state_dict()
    resumed = CovertMAEnv(cfg, n_envs=2, device="cpu")
    resumed.load_state_dict(saved)
    expected = env.reset(p_max_dBm=30)
    actual = resumed.reset(p_max_dBm=30)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cần CUDA để nạp checkpoint lên GPU")
def test_full_duplex_cuda_resume_restores_cpu_cuda_and_channel_rng(tmp_path):
    device = torch.device("cuda")
    cfg = _cfg("monet_fd")
    env = CovertMAEnv(cfg, n_envs=2, device=device, seed=7)
    resumed = CovertMAEnv(cfg, n_envs=2, device=device, seed=8)
    env.skip_obs_features = resumed.skip_obs_features = True
    env.reset(p_max_dBm=30)
    path = tmp_path / "last.pt"
    torch.save({"env": env.state_dict(), **torch_rng_state(device)}, path)
    expected_cpu = torch.rand(4)
    expected_cuda = torch.rand(4, device=device)
    expected_obs = env.reset(p_max_dBm=30)

    saved = torch.load(path, map_location=device, weights_only=True)
    resumed.load_state_dict(saved["env"])
    restore_torch_rng(saved, device)
    torch.testing.assert_close(torch.rand(4), expected_cpu, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(4, device=device), expected_cuda, rtol=0, atol=0)
    torch.testing.assert_close(resumed.reset(p_max_dBm=30), expected_obs, rtol=0, atol=0)


def test_aod_error_within_bound():
    """||rho_true - rho_hat_j|| <= eps_rho cho mọi slot, mọi path warden (eps_a lớn); warden đứng yên."""
    env = CovertMAEnv(_cfg(monet__eps_a_max=0.1, system__L_warden=2),
                      n_envs=16, device="cpu", seed=0)
    env.reset(seed=3, p_max_dBm=30.0)
    m = env.mon
    L0 = env.sampler.Lw
    bidx = torch.clamp(torch.arange(env.N_s) // env.T_b, max=env.n_blocks - 1)
    d = torch.linalg.vector_norm(m["rho_true"][:, :, :L0] - m["rho_hat"][:, bidx, :L0], dim=-1)   # [B,Ns,L0]
    assert (d <= m["eps_rho"][..., None] + 1e-12).all()
    assert (d.amax() > 0.2 * m["eps_rho"].amax())        # không suy biến
    # warden đứng yên: AoD thật giống nhau mọi slot, eps_rho hằng theo slot
    assert torch.equal(m["rho_true"], m["rho_true"][:, :1].expand_as(m["rho_true"]))
    assert torch.equal(m["eps_rho"], m["eps_rho"][:, :1].expand_as(m["eps_rho"]))
    # ước lượng ở các block khác nhau (rút lại sai số mỗi lần training)
    assert not torch.equal(m["rho_hat"][:, 0], m["rho_hat"][:, 1])
    # sai số gain trong quả cầu
    g0h = env.blocks.g_hat[:, bidx, 0]
    dg = torch.linalg.vector_norm(m["g0_true"] - g0h, dim=-1)
    assert (dg <= m["eps_g"] * (1 + 1e-9)).all()


def test_theta_bound_valid():
    """||Delta F0 W||_2 <= theta(W, T) với Delta rho bất kỳ trong quả cầu eps_rho (Prop. 2.2)."""
    torch.manual_seed(0)
    B, N, K, L0 = 64, 6, 3, 2
    Tc = (torch.rand(B, N, 2, dtype=torch.float64) - 0.5) * 4.0
    rho = torch.randn(B, L0, 2, dtype=torch.float64) * 0.5
    eps = torch.rand(B, dtype=torch.float64) * 0.1
    d = torch.randn(B, L0, 2, dtype=torch.float64)
    d = d / torch.linalg.vector_norm(d, dim=-1, keepdim=True) * eps[:, None, None] * torch.rand(B, L0, 1, dtype=torch.float64)
    ph_hat = K0 * torch.einsum("bnd,bld->bln", Tc, rho)
    ph = K0 * torch.einsum("bnd,bld->bln", Tc, rho + d)
    F_hat = torch.polar(torch.ones_like(ph_hat), ph_hat)
    dF = torch.polar(torch.ones_like(ph), ph) - F_hat
    W = torch.complex(torch.randn(B, N, K, dtype=torch.float64), torch.randn(B, N, K, dtype=torch.float64))
    lhs = torch.linalg.matrix_norm(dF @ W, ord=2)
    assert (lhs <= theta_bound(W, F_hat, Tc, eps, L0) * (1 + 1e-9)).all()


def test_gamma0_aod_term_low_rank():
    torch.manual_seed(1)
    B, N, L0 = 4, 7, 1
    Tc = (torch.rand(B, N, 2, dtype=torch.float64) - 0.5) * 4.0
    F0 = torch.polar(torch.ones(B, L0, N, dtype=torch.float64), torch.rand(B, L0, N, dtype=torch.float64) * 6.28)
    z = torch.zeros(B, N, dtype=torch.complex128)
    G = gamma0_aod(z, F0, torch.ones(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64),
                   Tc, torch.full((B,), 0.05, dtype=torch.float64))
    ev = torch.linalg.eigvalsh(G)
    assert (ev[:, : N - 2 * L0].abs() < 1e-9 * ev[:, -1:]).all()          # hạng <= 2 L0


def test_robust_chi_never_violates():
    """chi theo Cor. 2.3: không slot nào vi phạm covert thật, kể cả sai số AoD lớn + jam."""
    import pytest
    with pytest.raises(ValueError):                       # mô hình di chuyển đã bỏ
        CovertMAEnv(_cfg(monet__v_w=1.0), n_envs=2, device="cpu", seed=0)
    cfg = _cfg(monet__eps_a_max=0.1, monet__P_J_dBm=20.0)
    env = CovertMAEnv(cfg, n_envs=16, device="cpu", seed=0)
    g = torch.Generator().manual_seed(0)
    for ep in range(2):
        env.reset(seed=10 + ep, p_max_dBm=30.0)
        for _ in range(env.N_s):
            a = torch.rand(env.B, env.act_dim, generator=g) * 2 - 1
            _, _, _, _, info = env.step(a)
            assert not info["viol"].any()
            assert (info["P_w_true"] <= info["P_w_bar"] * (1 + 1e-9)).all()


def test_gain_only_design_is_unsafe():
    """Baseline bản hội nghị (chi bỏ qua AoD) vi phạm khi eps_a lớn -> lý do của Prop. 2.2 (H1)."""
    cfg = _cfg(monet__eps_a_max=0.1, monet__chi_mode="gain_only", monet__gamma0_mode="gain_only")
    env = CovertMAEnv(cfg, n_envs=32, device="cpu", seed=0)
    env.reset(seed=5, p_max_dBm=30.0)
    n_viol = 0
    for _ in range(env.N_s):
        _, _, _, _, info = env.step_controls(a_mu=torch.zeros(env.B, dtype=torch.float64))
        n_viol += int(info["viol"].sum())
    assert n_viol > 0


def test_conference_mode_untouched():
    """monet tắt: est_model trùng công thức cũ (gốc tọa độ, Gamma0, chi) — các test cũ phủ phần còn lại."""
    cfg = load_config(CFG)
    set_by_dotted(cfg, "time.N_s", 6)
    env = CovertMAEnv(cfg, n_envs=3, device="cpu", seed=0)
    env.reset(seed=2, p_max_dBm=20.0)
    assert not env.monet and env.mon is None
    est = env.estimates()
    assert torch.equal(est["Tc"], env.T) and (est["eps_rho"] == 0).all()
    assert math.isclose(float(env.mu_mmse(est, torch.zeros(3, dtype=torch.float64))[0]), float(est["mu_ref"][0]))


def test_estimated_pga_moves_with_zero_aod_error():
    """Sai số AoD bằng 0 vẫn phải giữ hướng PGA khi gain chưa biết chính xác."""
    from envs.gradient import pga_target

    cfg = _cfg("monet", monet__eps_a_max=0.0)
    env = CovertMAEnv(cfg, n_envs=4, device="cpu", seed=0)
    env.reset(seed=4, p_max_dBm=30.0)
    est = env.estimates()
    assert (est["eps_rho"] == 0).all()
    assert (est["eps_g"] > 0).all()

    pga = pga_target(env, env.T, iters=2)
    assert torch.isfinite(pga["mag0"]).all()
    assert (pga["mag0"].amax(dim=(1, 2)) > 0).all()
    assert (pga["T_target"] - env.T).abs().amax() > 0


def test_oracle_pga_has_finite_gradient_and_moves():
    """CSI hoàn hảo vẫn phải có gradient theo vị trí khi sai số AoD bằng 0."""
    from pga.policy import PGAPolicy, rate_and_W

    cfg = _cfg("monet", pga__iters_per_slot=2, pga__oracle=True, pga__oracle_bf="wmmse")
    dev = torch.device("cpu")
    env = CovertMAEnv(cfg, n_envs=4, device=dev, seed=0)
    env.skip_obs_features = True
    obs = env.reset(seed=4, p_max_dBm=30.0)
    initial = env.T.clone()
    target = initial.clone().requires_grad_(True)

    rate, _ = rate_and_W(env, target, oracle=True)
    (grad,) = torch.autograd.grad(rate.sum(), target)
    assert torch.isfinite(grad).all()
    assert grad.abs().amax() > 0

    with torch.no_grad():
        control = PGAPolicy(cfg, dev).act(env, obs)
        *_, info = env.step_controls(**control)
    assert (env.T - initial).abs().amax() > 0
    assert (info["eta_mov"] < 1).any()
    assert not info["viol"].any()


def test_oracle_wmmse_bound():
    """Kiểm tra tham chiếu WMMSE perfect-CSI trên cùng kênh với oracle MMSE."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "base_line_code"))
    from evaluation import evaluate_point
    from pga.policy import PGAPolicy
    cfg = _cfg("monet", pga__iters_per_slot=2, pga__oracle=True)
    r = {}
    for bf in ("mmse", "wmmse"):
        set_by_dotted(cfg, "pga.oracle_bf", bf)
        dev = torch.device("cpu")
        m = evaluate_point(cfg, PGAPolicy(cfg, dev), 30.0, 0.0, 2, dev)
        assert m["viol_rate"] == 0.0
        r[bf] = m["R_bar"]
    assert r["wmmse"] >= r["mmse"] - 0.05, r


def test_bsum_monet_model_and_run():
    """BSUM-PDA trên MONET: (rho, g) dồn pha tái tạo đúng kênh ước lượng tại T bất kỳ; chạy không vi phạm."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "base_line_code"))
    from bsum_pda.policy import BSUMPDAPolicy
    from envs.channel import channels, field_response
    from evaluation import evaluate_point
    cfg = _cfg("monet", bsum__solver="dykstra", bsum__S_max=50, bsum__M_max=2, bsum__slot_pda_iters=50)
    dev = torch.device("cpu")
    env = CovertMAEnv(cfg, n_envs=3, device="cpu", seed=0)
    env.reset(seed=2, p_max_dBm=30.0)
    pol = BSUMPDAPolicy(cfg, dev)
    rho, g, mask = pol._model(env)
    T = env.T + 0.3 * torch.rand_like(env.T)
    h = channels(field_response(T, rho, mask), g)
    e = env.est_model(T)
    assert torch.allclose(h[:, 1:], e["Hc"], atol=1e-9) and torch.allclose(h[:, 0], e["h0"], atol=1e-9)
    m = evaluate_point(cfg, BSUMPDAPolicy(cfg, dev), 30.0, 0.0, 2, dev)
    assert m["viol_rate"] == 0.0 and m["R_bar"] > 0.0


def test_oracle_mu_grid_not_worse():
    """Genie chọn mu theo slot trên kênh thật (lưới chứa a_mu = 0) không thua bản mu cố định."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "base_line_code"))
    from evaluation import evaluate_point
    from pga.policy import PGAPolicy
    dev = torch.device("cpu")
    cfg = _cfg("monet", pga__iters_per_slot=2, pga__oracle=True, pga__oracle_bf="wmmse")
    r = {}
    for name, grid in (("fixed", [0.0]), ("best", [-1.0, 0.0, 1.0])):
        set_by_dotted(cfg, "pga.oracle_a_mu_grid", grid)
        m = evaluate_point(cfg, PGAPolicy(cfg, dev), 30.0, 0.0, 2, dev)
        assert m["viol_rate"] == 0.0
        r[name] = m["R_bar"]
    assert r["best"] >= r["fixed"] - 1e-9, r


def test_pj_random_in_training_fixed_in_eval():
    """Train (p_max_dBm=None): gamma_J khác nhau giữa các instance; đánh giá: gamma_J cố định theo P_J_dBm."""
    env = CovertMAEnv(_cfg("monet"), n_envs=16, device="cpu", seed=0)
    env.reset()
    gj = env.mon["gammaJ"]
    assert gj.std() > 0 and (gj > 0).all()
    env.reset(seed=1, p_max_dBm=30.0)
    beta_w = env.geo.beta[:, 0]
    exp = 10.0 ** ((env.mon_cfg["P_J_dBm"] - 30.0) / 10.0) * beta_w
    assert torch.allclose(env.mon["gammaJ"], exp)
    env2 = CovertMAEnv(_cfg("monet", monet__P_J_dBm=None, monet__P_J_train_dBm=None), n_envs=4, device="cpu", seed=0)
    env2.reset()
    assert (env2.mon["gammaJ"] == 0).all()
