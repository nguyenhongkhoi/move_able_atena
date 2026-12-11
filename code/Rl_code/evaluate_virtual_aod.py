"""Evaluate frozen MONET policies over the Mao-style virtual AoD grid."""

import argparse
import math
from pathlib import Path
import sys
import time

import torch

from common.config_manager import load_config, save_yaml
from common.logger import read_csv, write_csv
from common.paths import BASELINE_DIR
from common.seed import resolve_device
from common.sum_rate import SLOT_RATE_COLUMNS, slot_rate_rows, sum_rates_across_episodes, write_slot_rate_report
from envs import CovertMAEnv
from envs.beamforming import project_power, sinr, wmmse
from evaluate import load_policy
from evaluate_fourier_cache import CONFIG
from networks.fourier_cache_motion import FourierCachePolicy
from networks.mlp_mask_ranker import load_mlp_proposer
from networks.mps_matched_mlp import MPSMatchedMLP
from networks.vqc_mask_ranker import VQCFourierContextProposer
from study_fourier_physics_features import MIN_GAIN, RATE_GUARD, make_ranker, rank_action
from diag_pga_multistart import PGABudget, PGAGlobalPlanner, PGAMultiStart
from train_mlp_physics import load_mask_proposer

sys.path.insert(0, str(BASELINE_DIR))
from gs_full.policy import GSFullPolicy
from bsum_pda.policy import BSUMPDAPolicy
from fpa_wmmse.policy import FPAWMMSEPolicy
from greedy_wmmse.policy import GreedyWMMSEPolicy


MU_GRID = (0.0, 0.10, 0.20, 0.30, 0.35)
METHODS = ("fourier", "physics", "pga_wmmse")
# mps_physics: MPS chấm mask, critic Fourier dùng chung; mps_own_physics: critic riêng trên ngữ cảnh MPS
PHYSICS_METHODS = ("physics", "mlp_physics", "vqc_physics", "mps_physics", "mps_own_physics", "mps_own_wmmse",
                   "mps_own_warm1", "mlp_matched_mps_wmmse")
MPS_OWN_METHODS = ("mps_own_physics", "mps_own_wmmse", "mps_own_warm1")
MPS_METHODS = ("mps_physics", *MPS_OWN_METHODS)
# Chẩn đoán: giữ bộ chọn vị trí, thay beamformer học được bằng WMMSE (như PGA) lúc thực thi
WMMSE_EXECUTION = ("physics_wmmse", "mps_own_wmmse", "mlp_matched_mps_wmmse")
# Beamformer học được + đúng 1 vòng WMMSE khởi tạo từ nó, giữ bản có rate ước lượng cao hơn
WARM1_EXECUTION = ("physics_warm1", "mps_own_warm1")
FOURIER_BEAM_VARIANTS = ("physics_wmmse", "physics_warm1")
PGA_METHODS = ("pga_wmmse", "pga_frozen")
# Chẩn đoán cực trị cục bộ của PGA (diag_pga_multistart.py), không phải baseline
PGA_DIAG_METHODS = ("pga_ms1", "pga_ms8", "pga_global", "pga_budget", "greedy_wmmse", "greedy_mmse", "greedy_mrt")
# greedy_wmmse: baseline kiểu QIMARL, tìm vị trí bằng tìm kiếm theo tọa độ, cùng WMMSE + chi với PGA
# greedy_mmse: cùng tìm kiếm greedy nhưng thực thi chỉ bằng MMSE robust (phạt Gamma0) + co chi, không WMMSE
# greedy_mrt: cung tim kiem greedy, beam MRT (khong ne warden) va chi co chi robust
GREEDY_METHODS = ("greedy_wmmse", "greedy_mmse", "greedy_mrt")
ZERO_AOD_VARIANTS = (*FOURIER_BEAM_VARIANTS, "pga_frozen")
FOURIER_PHYSICS_METHODS = ("physics", *FOURIER_BEAM_VARIANTS)
SHARED_PHYSICS_METHODS = (*FOURIER_PHYSICS_METHODS, "vqc_physics", "mps_physics")
CHI_HUNG = ("hung_ppo_chi", "hung_td3_chi")  # Hung train lai voi rescale chi (Cor. 2.3)
# Hung train lai voi beam khoi tao MMSE robust + phan du hoc duoc + co chi (bf_mode mmse_residual)
MMSE_HUNG = ("hung_ppo_mmse", "hung_td3_mmse")
# nhu tren nhung beam khoi tao WMMSE robust (bf_mode wmmse_residual)
WMMSE_HUNG = ("hung_ppo_wmmse", "hung_td3_wmmse")
TRAINED_HUNG = (*CHI_HUNG, *MMSE_HUNG, *WMMSE_HUNG)
CHECKPOINT_METHODS = ("ppo_mlp", "hung_ppo", "hung_td3", *TRAINED_HUNG)
SOLVER_METHODS = ("mao_ma_pda", "mao_ma_pda_chi", "fpa_wmmse")
ADDED_BASELINES = ("hung_ppo", "hung_td3", *TRAINED_HUNG, *SOLVER_METHODS)
BASELINE_LABELS = {
    "mao_ma_pda": ("bsum_pda", BSUMPDAPolicy),
    "mao_ma_pda_chi": ("bsum_pda", BSUMPDAPolicy),
    "fpa_wmmse": ("fpa_wmmse", FPAWMMSEPolicy),
}
LABELS = {"fourier": "Fourier", "physics": "Fourier + physics",
          "vqc_physics": "VQC masks + physics", "pga_wmmse": "PGA–WMMSE"}
EPISODE_COLUMNS = ("mean_covert_sum_rate", "viol_rate", "chi_mean", "eta_mov_mean", "changed_frac")


def make_environment(args, method, mu, device):
    cfg = load_config(CONFIG)
    cfg["system"]["N"] = getattr(args, "antennas", 6)
    cfg["monet"]["virtual_aod_mu"] = mu
    cfg["monet"]["P_J_dBm"] = getattr(args, "jam_dBm", 20.)
    if method == "sac_mlp":
        cfg["algo"] = "sac_mlp"
        cfg["env"]["interface_overrides"].update(bf_mode="raw", rescale=True)
    elif method in CHECKPOINT_METHODS:
        saved = load_config(args.ppo_run / "config.yaml")
        algo = "ppo_mlpm" if method == "ppo_mlp" else method if method in TRAINED_HUNG else method + "_orig"
        if saved.get("algo") != algo or saved.get("experiment") != "monet_fd" or saved.get("seed") != args.train_seed:
            raise ValueError(f"Expected full-duplex {algo}, seed {args.train_seed}")
        if any(saved["system"][key] != cfg["system"][key] for key in ("N", "K")):
            raise ValueError("Checkpoint dimensions differ from the reference grid")
        for key in ("algo", "trainer", "env", "network", "ppo", "cmdp", "beamforming"):
            cfg[key] = saved[key]
        if method in TRAINED_HUNG and not saved["env"].get("interface_overrides", {}).get("rescale"):
            raise ValueError(f"{method} needs a checkpoint trained with chi rescaling")
        if method in MMSE_HUNG and saved["env"].get("interface_overrides", {}).get("bf_mode") != "mmse_residual":
            raise ValueError(f"{method} needs a checkpoint trained with bf_mode=mmse_residual")
        if method in WMMSE_HUNG and saved["env"].get("interface_overrides", {}).get("bf_mode") != "wmmse_residual":
            raise ValueError(f"{method} needs a checkpoint trained with bf_mode=wmmse_residual")
        if method.startswith("hung_td3"):
            cfg["td3"] = saved["td3"]
    elif method in SOLVER_METHODS:
        name, _ = BASELINE_LABELS[method]
        saved = load_config(BASELINE_DIR / "configs" / f"{name}.yaml")
        config_key = "bsum" if method.startswith("mao_ma_pda") else name
        cfg["algo"], cfg["trainer"], cfg["env"] = method, "none", saved["env"]
        cfg[config_key] = saved[config_key]
        cfg["env"].update(obs_grad=False, obs_target=False)
        cfg["env"]["interface_overrides"] = dict(use_margin=False)
        if method.startswith("mao_ma_pda"):
            # Ban goc khong co chi; ban "+ chi" thu nho W sau solver theo Cor. 2.3
            cfg["env"]["interface_overrides"]["rescale"] = method == "mao_ma_pda_chi"
            # The smoke run checks the protocol and solver with a short iteration budget.
            if args.slots is not None:
                cfg["bsum"].update(M_max=1, S_max=5, slot_pda_iters=5)
        else:
            cfg["time"]["keep_positions"] = False
            cfg["eval"].update(eval_seed_base=args.seed_base, eval_batch=20,
                               tune_seed_offset=1_000_000, n_tune_ep=args.tune_episodes)
    elif method in (*PGA_METHODS, *PGA_DIAG_METHODS):
        cfg["env"].update(obs_target=True, move_deadzone=.1, interface_overrides={
            "pos_action": "pga_guided", "bf_mode": {"pga_frozen": "learned", "greedy_mmse": "mmse", "greedy_mrt": "mrt"}.get(method, "wmmse"),
            "use_margin": False,
        })
    if method not in ("sac_mlp", *CHECKPOINT_METHODS, *SOLVER_METHODS, "pga_wmmse", *PGA_DIAG_METHODS):
        cfg["env"]["frozen_beamformer_checkpoint"] = str(
            (args.checkpoint_dir / "finetuned_leakage_projected.pt").resolve(strict=True))
    if method == "pga_budget" and args.wmmse_iters is not None:
        cfg["beamforming"]["wmmse_iters"] = args.wmmse_iters
    env = CovertMAEnv(cfg, n_envs=args.batch, device=device, seed=0, sampling_device="cpu")
    if method in ("pga_budget", *GREEDY_METHODS):
        # policy tự tính đích PGA khi cần; quan sát không tính lại (thời gian đo đúng phần đã chạy)
        env.skip_obs_features = True
    return env, cfg


@torch.no_grad()
def check_pairing(args, device):
    physical, _ = make_environment(args, "fourier", None, device)
    exact, _ = make_environment(args, "pga_wmmse", 0.0, device)
    noisy, _ = make_environment(args, "physics", .35, device)
    for env in (physical, exact, noisy):
        env.reset(seed=args.seed_base, p_max_dBm=30., mu_a=0., keep_positions=False)
    for env in (exact, noisy):
        for key in ("rho_true", "g0_true", "eps_g", "gammaJ", "data_noise_true", "data_noise_est"):
            torch.testing.assert_close(env.mon[key], physical.mon[key], rtol=0., atol=0.)
        torch.testing.assert_close(env.blocks.g_true, physical.blocks.g_true, rtol=0., atol=0.)
        torch.testing.assert_close(env.blocks.g_hat, physical.blocks.g_hat, rtol=0., atol=0.)
    torch.testing.assert_close(exact.mon["rho_hat"], exact.mon["rho_true"][:, :1].expand_as(exact.mon["rho_hat"]),
                               rtol=0., atol=0.)
    error = noisy.mon["rho_hat"] - exact.mon["rho_hat"]
    assert 0 < error.abs().amax().item() <= .35 + 1e-12
    torch.testing.assert_close(noisy.mon["eps_rho"], torch.full_like(noisy.mon["eps_rho"], math.sqrt(2.) * .35))
    print("PAIRING PASS: the true channels, gain errors and jam are identical", flush=True)


def warm_beamformer_once(env, est):
    """Score the frozen beam and one WMMSE update using AP estimates."""
    base = project_power(env.frozen_beamformer(env, est), env.p_max)
    a_mu = torch.zeros_like(env.p_max)
    updated = wmmse(est["H"], est["Sigma_k"], est["G0"], env.mu_mmse(est, a_mu), env.p_max,
                    n_iter=1, bisection_steps=env.bisection_steps, W_init=base, mu_rel=env.mu_rel(a_mu))
    p_eff = torch.full_like(env.p_max, env.p_th)
    base_scaled, _ = env.chi_rescale(base, est, p_eff)
    updated_scaled, _ = env.chi_rescale(updated, est, p_eff)
    rate_base = torch.log2(1. + sinr(est["Hc"], base_scaled)).sum(-1)
    rate_updated = torch.log2(1. + sinr(est["Hc"], updated_scaled)).sum(-1)
    use_updated = rate_updated > rate_base
    return torch.where(use_updated[:, None, None], updated, base), use_updated


@torch.no_grad()
def evaluate_point(args, method, mu, device, ranker, *, proposer=None, use_mask_shortlist=True,
                   use_critic=True, min_gain=MIN_GAIN, rate_guard=RATE_GUARD):
    env, cfg = make_environment(args, method, mu, device)
    power = getattr(args, "power_dBm", 30.)
    point = "nominal" if mu is None else f"{mu:.2f}"
    env_step_policy = method in ("sac_mlp", *PGA_METHODS, *CHECKPOINT_METHODS)
    if method == "sac_mlp":
        from train_monet_sac import load_sac_policy
        policy = load_sac_policy(args.sac_checkpoint, env, args.train_seed)
    elif method in CHECKPOINT_METHODS:
        policy = load_policy(cfg, args.ppo_run, args.ppo_checkpoint, device)
    elif method in SOLVER_METHODS:
        _, factory = BASELINE_LABELS[method]
        policy = factory(cfg, device)
        env.skip_obs_features = not policy.needs_obs
        if method == "fpa_wmmse":
            policy.tune(cfg, {"p_max_dBm": power, "mu_a": 0.}, device)
            cfg["fpa_wmmse"]["selected_a_mu"] = policy.a_mu
    elif method in PGA_METHODS:
        policy = GSFullPolicy(cfg, device)
    elif method == "pga_budget":
        policy = PGABudget(args.pga_iters, args.pga_step, args.hold_slots)
    elif method in GREEDY_METHODS:
        policy = GreedyWMMSEPolicy(sweeps=args.greedy_sweeps, step_frac=args.greedy_step)
    elif method == "pga_global":
        policy = PGAGlobalPlanner(starts=args.global_starts, iters=args.global_iters)
    elif method in PGA_DIAG_METHODS:
        policy = PGAMultiStart(starts=1 if method == "pga_ms1" else args.local_starts)
    else:
        policy = FourierCachePolicy(env, args.checkpoint_dir, proposer=proposer,
                                    use_mask_shortlist=use_mask_shortlist)
    if method in ("sac_mlp", *CHECKPOINT_METHODS, *SOLVER_METHODS, *PHYSICS_METHODS, *ZERO_AOD_VARIANTS, *PGA_DIAG_METHODS):
        # Verify both true and estimated input channels, including the jam realizations.
        reference, _ = make_environment(args, "pga_wmmse", mu, device)
        for scenario in (env, reference):
            scenario.reset(seed=args.seed_base, p_max_dBm=power, mu_a=0., keep_positions=False)
        for key, value in env.mon.items():
            torch.testing.assert_close(value, reference.mon[key], atol=0., rtol=0.)
        for key in ("g_true", "g_hat"):
            torch.testing.assert_close(getattr(env.blocks, key), getattr(reference.blocks, key), atol=0., rtol=0.)
        torch.testing.assert_close(env.T, reference.T, atol=0., rtol=0.)
        del reference
        print(f"PAIRING PASS {method} mu={point} obs_dim={env.obs_dim} act_dim={env.act_dim}", flush=True)
    checkpoint_run = args.ppo_run.name if method in CHECKPOINT_METHODS else ""
    if method in (*CHECKPOINT_METHODS, *SOLVER_METHODS, *PHYSICS_METHODS, *PGA_METHODS, *FOURIER_BEAM_VARIANTS,
                  *PGA_DIAG_METHODS):
        cfg["reproducibility"] = dict(train_seed=args.train_seed, checkpoint_run=checkpoint_run,
                                      checkpoint=args.ppo_checkpoint if checkpoint_run else "", seed_base=args.seed_base,
                                      eval_p_max_dBm=power)
        if method in (*PHYSICS_METHODS, *ZERO_AOD_VARIANTS):
            cfg["reproducibility"]["frozen_common_checkpoint"] = "monet/fourier_cache_exact_2026-12-04"
            cfg["env"].pop("frozen_beamformer_checkpoint", None)
        if method in (*PHYSICS_METHODS, *FOURIER_BEAM_VARIANTS):
            cfg["reproducibility"]["selector_train_seed_base"] = (
                args.selector_train_seed_base if getattr(args, "selector_train_seed_base", None) is not None
                else 238000 + args.train_seed * 1000
            )
            cfg["reproducibility"]["proposer"] = {
                "mlp_physics": "mlp", "vqc_physics": "vqc", "mps_physics": "mps",
                "mlp_matched_mps_wmmse": "mlp_matched_mps", **dict.fromkeys(MPS_OWN_METHODS, "mps")
            }.get(method, "fourier")
            if method == "mlp_matched_mps_wmmse":
                cfg["reproducibility"].update(physics_critic_checkpoint=str(args.mlp_rankers),
                                              mlp_checkpoint=str(args.mlp_proposer))
        if method == "vqc_physics":
            cfg["reproducibility"].update(
                critic_context="fourier",
                vqc_proposer_checkpoint=args.vqc_proposer.name,
                fourier_context_checkpoint=(args.fourier_proposer or Path("fourier.pt")).name,
                physics_critic_checkpoint=args.rankers.name,
            )
        if method in MPS_OWN_METHODS:
            cfg["reproducibility"].update(
                critic_context="mps", mps_proposer_checkpoint=str(args.mps_proposer), mps_bond=proposer.bond,
                physics_critic_checkpoint=str(args.mps_rankers),
            )
        if method == "mps_physics":
            cfg["reproducibility"].update(
                critic_context="fourier", mps_proposer_checkpoint=str(args.mps_proposer),
                mps_bond=proposer.mask_ranker.bond,
                fourier_context_checkpoint=(args.fourier_proposer or Path("fourier.pt")).name,
                physics_critic_checkpoint=args.rankers.name,
            )
        if method in WARM1_EXECUTION:
            cfg["reproducibility"]["warm_wmmse_iters"] = 1
        elif method in WMMSE_EXECUTION:
            cfg["reproducibility"]["execution_beamformer"] = "wmmse"
        if method in PGA_DIAG_METHODS:
            cfg["reproducibility"]["diagnostic"] = dict(
                policy=type(policy).__name__, starts=policy.starts,
                iters=getattr(policy, "iters", None), seed_offset=policy.seed_offset,
                step=getattr(policy, "step", None), hold_slots=getattr(policy, "hold_slots", None),
                wmmse_iters=env.wmmse_iters)
        save_yaml(cfg, args.out / f"config_{method}_{point}.yaml")
    timing = args.timing
    env.profile_ap = env.timing = timing
    durations = []
    n_slots = env.N_s if args.slots is None else args.slots
    if not 1 <= n_slots <= env.N_s:
        raise ValueError("slots are outside the episode")
    totals = torch.zeros((n_slots, len(SLOT_RATE_COLUMNS)), dtype=torch.float64, device=device)
    rows = []
    columns = (*EPISODE_COLUMNS, "mean_raw_sum_rate")
    accepted = None

    def beamformer(est):
        nonlocal accepted
        beam, accepted = warm_beamformer_once(env, est)
        return beam

    if method in WARM1_EXECUTION:
        columns += ("warm_accept_frac",)
    for batch in range(-int(timing), args.episodes // args.batch):
        seed = args.seed_base + batch
        if hasattr(policy, "reset_episode"):
            policy.reset_episode(env)
        if method in PGA_DIAG_METHODS:
            policy.reset_seed(seed)
        obs = env.reset(seed=seed, p_max_dBm=power, mu_a=0., keep_positions=False)
        metrics = totals.new_zeros((args.batch, len(columns)))
        for slot in range(n_slots):
            changed = torch.zeros(args.batch, dtype=torch.bool, device=device)
            obs_time = env.last_obs_time if timing else 0.
            start = time.perf_counter() if timing else 0.
            if method in PGA_DIAG_METHODS:
                action, changed = policy.act(env)
            elif env_step_policy or method in SOLVER_METHODS:
                action = policy.act(env, obs)
            else:
                if use_critic and method in (*PHYSICS_METHODS, *FOURIER_BEAM_VARIANTS):
                    action, changed = rank_action(env, policy, obs, ranker, "physics",
                                                  min_gain=min_gain, rate_guard=rate_guard)
                else:
                    action = policy.act(env, obs)["T_raw"]
            elapsed = time.perf_counter() - start if timing else 0.
            if method in PGA_DIAG_METHODS:
                obs, _, _, _, info = env.step_controls(T_raw=action)
            elif env_step_policy:
                obs, _, _, _, info = env.step(action)
            elif method in SOLVER_METHODS:
                obs, _, _, _, info = env.step_controls(**action)
            elif method in WMMSE_EXECUTION:
                obs, _, _, _, info = env.step_controls(T_raw=action, bf_mode="wmmse")
            elif method in WARM1_EXECUTION:
                obs, _, _, _, info = env.step_controls(T_raw=action, beamformer=beamformer)
            else:
                obs, _, _, _, info = env.step_controls(T_raw=action)
            if batch < 0:
                continue
            if timing:
                durations.append(1000. * (obs_time + elapsed + env.last_ap_step_time))
            totals[slot] += sum_rates_across_episodes(info)
            measured = (info["R_sum_covert"], info["viol"].double(), info["chi"], info["eta_mov"],
                        changed.double(), info["R_sum"])
            if method in WARM1_EXECUTION:
                measured += (accepted.double(),)
            metrics += torch.stack(measured, dim=1)
        if batch < 0:
            continue
        if not metrics.isfinite().all():
            raise RuntimeError(f"Nonfinite metrics for {method}, mu={mu:g}, seed={seed}")
        for instance, values in enumerate((metrics / n_slots).tolist()):
            rows.append(dict(mu=mu, method=method, train_seed=args.train_seed, seed=seed, instance=instance,
                             **dict(zip(columns, values))))
        print(f"BATCH {method} mu={point} {len(rows)}/{args.episodes}", flush=True)
    means = {column: math.fsum(r[column] for r in rows) / len(rows) for column in columns}
    summary = dict(mu=mu, method=method, episodes=len(rows), slots=n_slots, seed_base=args.seed_base,
                   batch=args.batch, N=env.N, K=env.K, p_max_dBm=power, P_J_dBm=cfg["monet"]["P_J_dBm"],
                   eps_rho=None if mu is None else math.sqrt(2.) * mu, train_seed=args.train_seed,
                   checkpoint_run=checkpoint_run, **means)
    if method == "fpa_wmmse":
        summary["selected_a_mu"] = policy.a_mu
    if method in GREEDY_METHODS:
        summary.update(execution_bf=env.itf["bf_mode"], greedy_sweeps=policy.sweeps, greedy_step_frac=policy.step_frac,
                       greedy_evals_per_slot=policy.evaluations / (n_slots * (args.episodes // args.batch + int(timing))))
    if method == "pga_budget":
        summary.update(pga_iters=policy.iters, pga_step=policy.step, hold_slots=policy.hold_slots or 0,
                       wmmse_iters=env.wmmse_iters)
    if timing:
        summary["ms_per_slot"] = math.fsum(durations) / len(durations)
        summary["p95_ms"] = torch.tensor(durations).quantile(.95).item()
        summary["max_ms"] = max(durations)
    print(f"DONE_POINT {method} mu={point} rate={means['mean_covert_sum_rate']:.6f} "
          f"viol={means['viol_rate']:.4%} chi={means['chi_mean']:.6f}", flush=True)
    return summary, rows, slot_rate_rows(totals, len(rows), mu=mu, method=method, train_seed=args.train_seed)


def run_group(args):
    if args.batch < 1 or args.episodes < 1 or args.episodes % args.batch:
        raise ValueError("episodes must be a positive multiple of batch")
    if not all(mu is None or 0 <= mu <= .35 for mu in args.mu):
        raise ValueError("mu must be in [0, 0.35]")
    if args.timing and args.batch != 1:
        raise ValueError("Timing requires batch 1")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.check_pairing:
        check_pairing(args, device)
    rankers = {}
    for methods, path in ((SHARED_PHYSICS_METHODS, args.rankers),
                          (("mlp_physics", "mlp_matched_mps_wmmse"), args.mlp_rankers),
                          (MPS_OWN_METHODS, args.mps_rankers)):
        requested = set(methods).intersection(args.methods)
        if requested:
            saved = torch.load(path, map_location=device, weights_only=True)
            ranker = make_ranker(saved["input_dim"]).to(device).eval()
            ranker.load_state_dict(saved["models"]["physics"])
            rankers.update(dict.fromkeys(requested, ranker))
    proposers = {}
    if "mlp_physics" in args.methods:
        proposers["mlp_physics"] = load_mlp_proposer(args.mlp_proposer, device)
    if "mlp_matched_mps_wmmse" in args.methods:
        saved = torch.load(args.mlp_proposer, map_location="cpu", weights_only=True)
        if saved["kind"] != "mlp_matched_mps" or saved["antennas"] != args.antennas:
            raise ValueError("Expected a parameter-matched MLP checkpoint for the evaluated antenna count")
        model = MPSMatchedMLP(saved["input_dim"], saved["antennas"], saved["bond"])
        model.load_state_dict(saved["model"])
        proposers["mlp_matched_mps_wmmse"] = model.to(device).eval().requires_grad_(False)
    if "vqc_physics" in args.methods or set(MPS_METHODS).intersection(args.methods) or (
        set(FOURIER_PHYSICS_METHODS).intersection(args.methods) and args.fourier_proposer
    ):
        reference_path = args.fourier_proposer or args.checkpoint_dir / "fourier.pt"
        # Chỉ MPS + critic riêng (mps_own_*): Fourier chỉ dùng để đối chiếu số chiều, bỏ qua nếu không có file
        only_own = set(args.methods) <= set(MPS_OWN_METHODS)
        reference = (None if only_own and not Path(reference_path).is_file()
                     else load_mask_proposer(reference_path, device, "fourier"))
        if reference is not None:
            proposers.update(dict.fromkeys(FOURIER_PHYSICS_METHODS, reference))
        if "vqc_physics" in args.methods:
            mask_ranker = load_mask_proposer(args.vqc_proposer, device, "vqc")
            if mask_ranker.circuit.enc.in_features != reference.encoder.in_features:
                raise ValueError("VQC and Fourier mask checkpoints expect different observation dimensions")
            proposers["vqc_physics"] = VQCFourierContextProposer(mask_ranker, reference)
        if set(MPS_METHODS).intersection(args.methods):
            mps = load_mask_proposer(args.mps_proposer, device, "mps")
            if mps.antennas != args.antennas:
                raise ValueError("The MPS checkpoint was fitted for a different antenna count")
            if reference is not None and mps.encoder.in_features != reference.encoder.in_features:
                raise ValueError("MPS and Fourier mask checkpoints expect different observation dimensions")
            # mps_physics: MPS chỉ thay bộ chấm mask, critic giữ ngữ cảnh Fourier như phép đối chứng VQC
            if reference is not None:
                proposers["mps_physics"] = VQCFourierContextProposer(mps, reference)
            # mps_own_physics: critic riêng học trên ngữ cảnh <X>, <Z> của chính MPS
            proposers.update(dict.fromkeys(MPS_OWN_METHODS, mps))
    if args.nominal:
        args.mu = (None,)
    summaries, episodes, by_slot = [], [], []
    for mu in dict.fromkeys(args.mu):
        for method in dict.fromkeys(args.methods):
            summary, rows, slots = evaluate_point(args, method, mu, device, rankers.get(method),
                                                  proposer=proposers.get(method))
            summaries.append(summary)
            episodes.extend(rows)
            by_slot.extend(slots)
            write_csv(args.out / "summary.csv", summaries)
            write_csv(args.out / "episodes.csv", episodes)
            write_slot_rate_report(args.out, by_slot)
    if ("vqc_physics" in args.methods or set(MPS_METHODS).intersection(args.methods)
            or set(ZERO_AOD_VARIANTS).intersection(args.methods)
            or {"physics", "pga_wmmse"}.issubset(args.methods)
            or ("pga_wmmse" in args.methods and set(PGA_DIAG_METHODS).intersection(args.methods))):
        histories = {}
        for row in episodes:
            key = (row["seed"], row["instance"])
            histories.setdefault((row["method"], row["mu"]), {})[key] = row["mean_covert_sum_rate"]
        contrasts = (("pga_wmmse", "physics"), ("physics_wmmse", "physics"), ("pga_frozen", "physics"),
                     ("pga_wmmse", "physics_wmmse"), ("pga_wmmse", "pga_frozen"),
                     ("physics_warm1", "physics"), ("physics_warm1", "pga_wmmse"),
                     ("vqc_physics", "physics"), ("mps_physics", "physics"), ("mps_physics", "pga_wmmse"),
                     ("mps_own_physics", "physics"), ("mps_own_physics", "pga_wmmse"),
                     ("mps_own_physics", "mps_physics"),
                     ("mps_own_wmmse", "pga_wmmse"), ("mps_own_wmmse", "mps_own_physics"),
                     ("mlp_matched_mps_wmmse", "mps_own_wmmse"),
                     ("physics_wmmse", "pga_wmmse"),
                     ("mps_own_warm1", "pga_wmmse"), ("mps_own_warm1", "mps_own_physics"),
                     *((name, "pga_wmmse") for name in PGA_DIAG_METHODS))
        pairs = [paired_row(histories, method, mu, ref, mu) for mu in dict.fromkeys(args.mu)
                 for method, ref in contrasts if (method, mu) in histories and (ref, mu) in histories]
        if pairs:
            write_csv(args.out / "paired.csv", pairs)
    print("GROUP_DONE", flush=True)


def paired_row(histories, method, mu, reference, reference_mu):
    first = histories[(method, mu)]
    second = histories[(reference, reference_mu)]
    if first.keys() != second.keys():
        raise ValueError("Methods did not evaluate the same episodes")
    diff = torch.tensor([value - second[key] for key, value in first.items()], dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    indices = torch.randint(diff.numel(), (4000, diff.numel()), generator=generator)
    bootstrap = diff[indices].mean(dim=1)
    return dict(method=method, mu=mu, reference=reference, reference_mu=reference_mu, episodes=diff.numel(),
                delta=diff.mean().item(), ci_low=bootstrap.quantile(.025).item(), ci_high=bootstrap.quantile(.975).item())


def plot_summary(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    grid = sorted({row["mu"] for row in rows})
    for method, marker in zip(METHODS, ("o", "s", "^")):
        points = [row for row in rows if row["method"] == method]
        for ax, key, label in zip(axes, ("mean_covert_sum_rate", "chi_mean"),
                                  ("Covert sum rate (bit/s/Hz)", r"Mean beam scaling $\chi$")):
            ax.plot([r["mu"] for r in points], [r[key] for r in points], marker=marker, label=LABELS[method])
            ax.set(xlabel=r"Maximum virtual AoD error $\mu$", ylabel=label, xticks=grid)
            ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def merge_groups(args):
    grid = sorted(set(args.mu))
    if grid[0] != 0 or any(not 0 <= mu <= .35 for mu in grid):
        raise ValueError("The merged grid must start at mu=0 and stay within [0, 0.35]")
    summaries, episodes, slots = [], [], []
    for source in args.inputs:
        source_run = source.resolve().parents[2].name
        summaries.extend(dict(row, source_run=source_run) for row in read_csv(source / "summary.csv")
                         if row["mu"] in grid)
        episodes.extend(row for row in read_csv(source / "episodes.csv") if row["mu"] in grid)
        slots.extend(row for row in read_csv(source / "sum_rate_by_slot.csv") if row["mu"] in grid)
    summaries.sort(key=lambda row: (row["mu"], METHODS.index(row["method"])))
    if len(summaries) != len(grid) * len(METHODS) or {
        (row["method"], row["mu"]) for row in summaries
    } != {(method, mu) for method in METHODS for mu in grid}:
        raise ValueError("Incomplete sweep or duplicate grid points")
    protocol = ("episodes", "slots", "seed_base", "batch", "N", "K", "p_max_dBm", "P_J_dBm")
    if len({tuple(row[key] for key in protocol) for row in summaries}) != 1:
        raise ValueError("Sweep points differ in their evaluation settings")
    histories = {}
    for row in episodes:
        values = histories.setdefault((row["method"], row["mu"]), {})
        key = row["seed"], row["instance"]
        if key in values:
            raise ValueError("Duplicate episode")
        values[key] = row["mean_covert_sum_rate"]
    for row in summaries:
        if len(histories[(row["method"], row["mu"])]) != row["episodes"]:
            raise ValueError("Episode rows do not match the summary")
    pairs = [paired_row(histories, method, mu, reference, mu) for mu in grid
             for method, reference in (("physics", "fourier"), ("fourier", "pga_wmmse"), ("physics", "pga_wmmse"))]
    pairs.extend(paired_row(histories, method, mu, method, 0.) for method in METHODS for mu in grid[1:])
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "paired.csv", pairs)
    write_slot_rate_report(args.out, slots)
    plot_summary(summaries, args.out / "virtual_aod_sweep.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="task", required=True)
    run = subparsers.add_parser("evaluate")
    run.add_argument("--checkpoint-dir", type=Path)
    run.add_argument("--rankers", type=Path)
    run.add_argument("--mlp-proposer", type=Path)
    run.add_argument("--fourier-proposer", type=Path)
    run.add_argument("--vqc-proposer", type=Path)
    run.add_argument("--mps-proposer", type=Path)
    run.add_argument("--mps-rankers", type=Path)
    run.add_argument("--mlp-rankers", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--ppo-run", type=Path)
    run.add_argument("--ppo-checkpoint", default="best_model.pt")
    run.add_argument("--methods", nargs="+",
                     choices=(*METHODS, "mlp_physics", "mlp_matched_mps_wmmse", "vqc_physics", "mps_physics",
                              *MPS_OWN_METHODS, "ppo_mlp", "sac_mlp",
                              *ADDED_BASELINES,
                              *ZERO_AOD_VARIANTS,
                              *PGA_DIAG_METHODS),
                     default=METHODS)
    run.add_argument("--train-seed", type=int, default=0)
    run.add_argument("--sac-checkpoint", type=Path)
    run.add_argument("--antennas", type=int, choices=range(3, 9), default=6)
    run.add_argument("--power-dBm", type=float, default=30.)
    run.add_argument("--jam-dBm", type=float, default=20.)
    run.add_argument("--tune-episodes", type=int, default=50)
    run.add_argument("--mu", nargs="+", type=float, default=MU_GRID)
    run.add_argument("--seed-base", type=int, default=200000)
    run.add_argument("--selector-train-seed-base", type=int)
    run.add_argument("--episodes", type=int, default=100)
    run.add_argument("--batch", type=int, default=20)
    run.add_argument("--slots", type=int)
    run.add_argument("--check-pairing", action="store_true")
    run.add_argument("--local-starts", type=int, default=8, help="Số điểm xuất phát của pga_ms8")
    run.add_argument("--global-starts", type=int, default=32, help="Số bố trí ngẫu nhiên của pga_global")
    run.add_argument("--global-iters", type=int, default=40, help="Số bước leo dốc của pga_global")
    run.add_argument("--pga-iters", type=int, default=10, help="Số bước leo dốc của pga_budget")
    run.add_argument("--pga-step", type=float, default=.05, help="Cỡ bước (lambda) của pga_budget")
    run.add_argument("--hold-slots", type=int, help="pga_budget chỉ chạy PGA ở k slot đầu mỗi block")
    run.add_argument("--wmmse-iters", type=int, help="Số vòng WMMSE của pga_budget (mặc định theo config)")
    run.add_argument("--greedy-sweeps", type=int, default=5, help="Số vòng quét của greedy_wmmse")
    run.add_argument("--greedy-step", type=float, default=.5, help="Cỡ bước đầu của greedy_wmmse (phần Δmax)")
    run.add_argument("--timing", action="store_true")
    run.add_argument("--nominal", action="store_true", help="Use native AoD rather than the virtual sweep")
    run.set_defaults(func=run_group)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--inputs", required=True, type=Path, nargs="+")
    merge.add_argument("--out", required=True, type=Path)
    merge.add_argument("--mu", nargs="+", type=float, default=MU_GRID)
    merge.set_defaults(func=merge_groups)
    args = parser.parse_args()
    if args.task == "evaluate":
        if "sac_mlp" in args.methods and args.sac_checkpoint is None:
            run.error("sac_mlp requires --sac-checkpoint")
        if "mlp_matched_mps_wmmse" in args.methods and not (args.mlp_proposer and args.mlp_rankers):
            run.error("mlp_matched_mps_wmmse requires --mlp-proposer and --mlp-rankers")
        if any(method in CHECKPOINT_METHODS for method in args.methods) and args.ppo_run is None:
            run.error("--ppo-run is required for checkpoint policies")
        if (args.check_pairing or any(method in ("fourier", *PHYSICS_METHODS, *ZERO_AOD_VARIANTS)
                                      for method in args.methods)) and not args.checkpoint_dir:
            run.error("--checkpoint-dir is required for the mask policies or --check-pairing")
        if set(SHARED_PHYSICS_METHODS).intersection(args.methods) and args.rankers is None:
            run.error("--rankers is required for the shared physics critic")
        if "vqc_physics" in args.methods and (args.antennas != 6 or args.vqc_proposer is None):
            run.error("vqc_physics requires --antennas 6 and --vqc-proposer")
        if set(MPS_METHODS).intersection(args.methods) and args.mps_proposer is None:
            run.error("mps_physics and mps_own_physics require --mps-proposer")
        if set(MPS_OWN_METHODS).intersection(args.methods) and args.mps_rankers is None:
            run.error("mps_own_physics requires --mps-rankers")
        if (set(ZERO_AOD_VARIANTS) - set(WMMSE_EXECUTION) - set(WARM1_EXECUTION)).intersection(args.methods) and (
                args.nominal or set(args.mu) != {0.}):
            run.error("The component swaps and warm beam pilot require --mu 0")
    args.func(args)


if __name__ == "__main__":
    main()
