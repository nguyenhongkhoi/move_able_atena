"""Unit test agent (LagPPO, TD3) và baseline (FPA-WMMSE, PGA, PGA-oracle, BSUM-PDA)."""
from __future__ import annotations

import os

import torch

from agents import LagPPO, compute_gae
from common.config_manager import apply_smoke_test, load_config, set_by_dotted
from common.paths import DEFAULT_CONFIG
from envs import CovertMAEnv
from evaluation import NetPolicy, evaluate_point

DEVICE = torch.device(os.environ.get("TEST_DEVICE", "cpu"))


def small_cfg(**over):
    cfg = apply_smoke_test(load_config(DEFAULT_CONFIG))
    for k, v in over.items():
        set_by_dotted(cfg, k.replace("__", "."), v)
    return cfg


# ----------------------------------------------------------------------------- GAE / PPO
def test_gae_terminal():
    r = torch.ones(3, 1)
    v = torch.zeros(3, 1)
    d = torch.tensor([[0.0], [0.0], [1.0]])
    adv, ret = compute_gae(r, v, torch.tensor([100.0]), d, gamma=0.5, lam=1.0)
    # terminal -> không bootstrap 100: G = 1 + .5 + .25, 1 + .5, 1
    assert torch.allclose(ret[:, 0], torch.tensor([1.75, 1.5, 1.0]))


def test_ppo_ratio_is_one_before_first_update():
    """Sanity check [Của tôi, Sec. 6.3]: obs/action/logp/value lưu khớp -> ratio = 1."""
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE, seed=0)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    obs = env.reset()
    O, U, LP = [], [], []
    for _ in range(env.N_s):
        on = ag.norm(obs)
        u, lp, vr, vc = ag.act(on)
        obs, r, c, done, info = env.step(torch.tanh(u))
        O.append(on), U.append(u), LP.append(lp)
    M = len(O) * env.B
    batch = {"obs": torch.cat(O), "u": torch.cat(U), "logp": torch.cat(LP),
             "adv_r": torch.randn(M), "adv_c": torch.zeros(M), "ret_r": torch.randn(M), "ret_c": torch.zeros(M)}
    st = ag.update(batch, check_ratio=True)
    assert st["ratio_check"] < 1e-5
    assert ag.dual_update(0.5) > 0 and ag.dual_update(0.0) >= 0


def test_value_norm_returns_raw_scale():
    """E4: critic học trên thang chuẩn hóa nhưng values()/act() trả return ở thang gốc."""
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE, seed=0)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    assert ag.ret_rms is not None
    on = ag.norm(env.reset())
    M = 64
    obs = on.repeat(M // on.shape[0], 1)
    u, lp, _, _ = ag.act(obs)
    ret = 500.0 + 50.0 * torch.randn(M, device=DEVICE)
    batch = {"obs": obs, "u": u, "logp": lp, "adv_r": torch.randn(M, device=DEVICE),
             "adv_c": torch.zeros(M, device=DEVICE), "ret_r": ret, "ret_c": torch.zeros(M, device=DEVICE)}
    st = ag.update(batch)
    assert abs(float(ag.ret_rms.mean) - 500.0) < 30.0
    assert st["loss_v"] < 10.0                     # thang chuẩn hóa, không phải ~2500
    vr, _ = ag.values(obs)
    assert (vr - 500.0).abs().mean() < 150.0       # thang gốc
    ag2 = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    ag2.load_state_dict(ag.state_dict())
    assert torch.allclose(ag2.values(obs)[0], vr)


def test_hung_ppo_has_single_critic():
    cfg = small_cfg(env__interface="hung", ppo__lagrangian=False)
    env = CovertMAEnv(cfg, n_envs=2, device=DEVICE)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    assert ag.vc is None and ag.dual_update(10.0) == 0.0


def test_evaluate_point_keys():
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=1, device=DEVICE)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    m = evaluate_point(cfg, NetPolicy(ag.policy_action), 30.0, 0.0, 2, DEVICE)
    for k in ("R_bar", "R_bar_raw", "viol_rate", "dep_min", "inference_time_ms", "R_end_block"):
        assert k in m
    assert m["viol_rate"] == 0.0 and m["R_bar"] <= m["R_bar_raw"] + 1e-9


# ----------------------------------------------------------------------------- TD3
def test_pga_guided_target_equals_pga_baseline():
    """E5 (v4): đích PGA trong env (state + action) trùng đúng nước đi của baseline PGA (cùng code ascent)."""
    from pga.policy import PGAPolicy
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=8, device=DEVICE, seed=2)
    env.reset(p_max_dBm=30)
    assert env.itf["pos_action"] == "pga_guided" and env._tpga is not None
    pol = PGAPolicy(cfg, DEVICE)
    pol.G, pol.step = env.pga_iters, env.pga_step
    assert torch.allclose(env._tpga, pol._ascent(env), atol=1e-10)
    # β = 1 (b = +1), residual 0 -> T_raw = đích PGA (trừ anten trong deadzone đứng yên)
    N = env.N
    a = torch.zeros(env.B, env.act_dim, device=DEVICE)
    a[:, :N] = 1.0
    T_raw = env.action_to_controls(a)["T_raw"]
    d = env._tpga - env.T
    small = torch.linalg.vector_norm(d, dim=-1, keepdim=True) < env.move_deadzone * env.dmax
    assert torch.allclose(T_raw, torch.where(small, env.T, env._tpga), atol=1e-12)


def test_td3_update_runs():
    from hung_td3.td3 import TD3, ReplayBuffer
    cfg = load_config(DEFAULT_CONFIG.parents[3] / "code/base_line_code/configs/hung_td3.yaml")
    cfg = apply_smoke_test(cfg)
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE)
    ag = TD3(env.obs_dim, env.act_dim, cfg, DEVICE)
    buf = ReplayBuffer(env.obs_dim, env.act_dim, 100)
    obs = env.reset()
    for _ in range(env.N_s):
        a = ag.act(obs, 0.1)
        obs2, r, c, done, info = env.step(a)
        buf.add(obs, a, r, obs2, torch.zeros(env.B))
        obs = obs2
    assert len(buf) == 4 * env.N_s
    for _ in range(4):
        st = ag.update(buf.sample(16, DEVICE))
    assert torch.isfinite(st["loss_q"])


# ----------------------------------------------------------------------------- baseline không học
def test_fpa_wmmse_policy():
    from fpa_wmmse.policy import FPAWMMSEPolicy
    cfg = small_cfg(env__antenna_mode="fpa")
    pol = FPAWMMSEPolicy(cfg, DEVICE)
    m = evaluate_point(cfg, pol, 30.0, 0.0, 2, DEVICE)
    assert m["viol_rate"] == 0.0 and pol.a_mu in pol.grid


def test_pga_and_oracle():
    from pga.policy import PGAPolicy
    cfg = small_cfg(pga__iters_per_slot=2)
    for oracle in (False, True):
        m = evaluate_point(cfg, PGAPolicy(cfg, DEVICE, oracle=oracle), 30.0, 0.0, 2, DEVICE)
        assert m["viol_rate"] == 0.0 and m["R_bar"] >= 0.0
    cfg = small_cfg(pga__mode="hold", pga__hold_move_slots_per_block=1, pga__iters_per_slot=2)
    m = evaluate_point(cfg, PGAPolicy(cfg, DEVICE), 30.0, 0.0, 2, DEVICE)
    assert m["viol_rate"] == 0.0


def test_pda_and_zf_init():
    from bsum_pda.pda import pda_beamformer, phi_beta, zf_covert_init
    from envs.covert import leakage_true
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=8, device=DEVICE)
    env.reset(p_max_dBm=30)
    est = env.estimates()
    W = zf_covert_init(est["Hc"], est["h0"], env.p_max, env.p_th)
    assert torch.all(leakage_true(W, est["h0"]) <= env.p_th * (1 + 1e-9))
    phi, beta = phi_beta(est["Hc"], W)
    W2 = pda_beamformer(est["Hc"], est["h0"], W, phi, beta, env.p_max, env.p_th, S_max=30)
    assert torch.isfinite(W2.abs()).all()


def test_sca_curvature_is_upper_bound_and_monotone():
    """Chặn độ cong L_f, L_g phải >= đạo hàm bậc hai thật theo mọi hướng; bước SCA không làm tăng f."""
    from bsum_pda.pda import phi_beta, zf_covert_init
    from bsum_pda.sca import curvature_bounds, f_and_g, sca_update_antenna
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=16, device=DEVICE, seed=3)
    env.reset(p_max_dBm=30)
    est = env.estimates()
    W = zf_covert_init(est["Hc"], est["h0"], env.p_max, env.p_th)
    phi, beta = phi_beta(est["Hc"], W)
    rho, g, mask = env.geo.rho_hat, env.blocks.g_hat[:, 0], env.geo.path_mask
    T = env.T.clone()
    n = 1
    Lf, Lg = curvature_bounds(T, n, W, phi, beta, rho, g, mask)
    h = 1e-4
    for _ in range(10):
        u = torch.randn(env.B, 2, dtype=torch.float64)
        u = u / u.norm(dim=-1, keepdim=True)
        Tp, Tm = T.clone(), T.clone()
        Tp[:, n] += h * u
        Tm[:, n] -= h * u
        f0, g0 = f_and_g(T, W, phi, beta, rho, g, mask)
        fp, gp = f_and_g(Tp, W, phi, beta, rho, g, mask)
        fm, gm = f_and_g(Tm, W, phi, beta, rho, g, mask)
        d2f = (fp - 2 * f0 + fm) / h ** 2
        d2g = (gp - 2 * g0 + gm) / h ** 2
        assert torch.all(d2f <= Lf * (1 + 1e-3) + 1e-6)
        assert torch.all(d2g <= Lg * (1 + 1e-3) + 1e-6)
    f0, _ = f_and_g(T, W, phi, beta, rho, g, mask)
    T1 = sca_update_antenna(T, n, W, phi, beta, rho, g, mask, env.p_th, env.A, env.d_min, 100)
    f1, g1 = f_and_g(T1, W, phi, beta, rho, g, mask)
    # MM: f(t1) <= cận trên(t1) <= cận trên(t0) = f(t0) (dung sai cho Dykstra hội tụ gần đúng)
    assert torch.all(f1 <= f0 + 1e-3 * (1 + f0.abs()))


def _sca_setup(seed=3, B=16):
    from bsum_pda.pda import phi_beta, zf_covert_init
    cfg = small_cfg()
    env = CovertMAEnv(cfg, n_envs=B, device=DEVICE, seed=seed)
    env.reset(p_max_dBm=30)
    est = env.estimates()
    W = zf_covert_init(est["Hc"], est["h0"], env.p_max, env.p_th)
    phi, beta = phi_beta(est["Hc"], W)
    return env, W, phi, beta, env.geo.rho_hat, env.blocks.g_hat[:, 0], env.geo.path_mask


def test_mao_curvature_is_valid_and_looser():
    """H_f, H_g theo biên độ từng hạng tử của Mao: d2f/du2 <= u^T H u, và H_Mao ⪰ H_gộp."""
    from bsum_pda.sca import curvature_matrices, f_and_g
    env, W, phi, beta, rho, g, mask = _sca_setup()
    T, n, h = env.T.clone(), 2, 1e-4
    Hf, Hg = curvature_matrices(T, n, W, phi, beta, rho, g, mask, mao=True)
    Hf2, Hg2 = curvature_matrices(T, n, W, phi, beta, rho, g, mask, mao=False)
    assert torch.all(torch.linalg.eigvalsh(Hf - Hf2) >= -1e-9 * (1 + Hf.abs().amax()))
    for _ in range(10):
        u = torch.randn(env.B, 2, dtype=torch.float64)
        u = u / u.norm(dim=-1, keepdim=True)
        Tp, Tm = T.clone(), T.clone()
        Tp[:, n] += h * u
        Tm[:, n] -= h * u
        f0, g0 = f_and_g(T, W, phi, beta, rho, g, mask)
        fp, gp = f_and_g(Tp, W, phi, beta, rho, g, mask)
        fm, gm = f_and_g(Tm, W, phi, beta, rho, g, mask)
        qf = torch.einsum("bi,bij,bj->b", u, Hf, u)
        qg = torch.einsum("bi,bij,bj->b", u, Hg, u)
        assert torch.all((fp - 2 * f0 + fm) / h ** 2 <= qf * (1 + 1e-3) + 1e-6)
        assert torch.all((gp - 2 * g0 + gm) / h ** 2 <= qg * (1 + 1e-3) + 1e-6)


def test_sca_cvxpy_step_monotone_and_feasible():
    """Bước SCA đúng Mao giải bằng cvxpy: f không tăng, leakage <= p_th (W ZF đã thỏa (6))."""
    import pytest
    pytest.importorskip("cvxpy")
    from bsum_pda.sca import f_and_g, sca_update_antenna
    env, W, phi, beta, rho, g, mask = _sca_setup(seed=5, B=8)
    T = env.T.clone()
    f0, _ = f_and_g(T, W, phi, beta, rho, g, mask)
    T1 = sca_update_antenna(T, 1, W, phi, beta, rho, g, mask, env.p_th, env.A, env.d_min, solver="cvxpy")
    f1, g1 = f_and_g(T1, W, phi, beta, rho, g, mask)
    assert torch.all(f1 <= f0 + 1e-6 * (1 + f0.abs()))
    assert torch.all(g1 <= env.p_th * (1 + 1e-5))
    assert torch.all(T1 >= -1e-7) and torch.all(T1 <= env.A + 1e-7)


def test_bsum_policy_ma_and_fpa():
    import importlib.util
    from bsum_pda.policy import BSUMPDAPolicy
    solver = "cvxpy" if importlib.util.find_spec("cvxpy") else "dykstra"
    for mode in ("ma", "fpa"):
        cfg = small_cfg(env__antenna_mode=mode, bsum__solver=solver)
        m = evaluate_point(cfg, BSUMPDAPolicy(cfg, DEVICE), 30.0, 0.0, 2, DEVICE)
        assert m["viol_rate"] == 0.0 and m["R_bar"] >= 0.0


# ----------------------------------------------------------------------------- 2026-11-07: F1, F2, gs_full
def test_indicator_cost_equals_violation():
    """F1: cmdp.cost_type = indicator -> cost = 1{P_w > p_th} = info['viol']."""
    cfg = small_cfg(cmdp__cost_type="indicator", csi__mu_a=0.35)
    env = CovertMAEnv(cfg, n_envs=8, device=DEVICE, seed=1)
    env.reset(p_max_dBm=30)
    a = torch.zeros(env.B, env.act_dim, device=DEVICE)
    a[:, -1] = -1.0                                                   # margin 0 -> dễ vi phạm khi mu_a lớn
    _, _, c, _, info = env.step(a)
    assert torch.equal(c.bool(), info["viol"].bool())
    assert set(c.unique().tolist()) <= {0.0, 1.0}


def test_lambda_bins_dual_update():
    """F2: mỗi khoảng mu_a có Lambda riêng; khoảng không vi phạm giữ 0, khoảng vi phạm tăng."""
    cfg = small_cfg(cmdp__lambda_bins_mu_a=[0.0, 0.05, 0.1, 0.2, 0.36], cmdp__alpha_lambda=1.0)
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE, seed=0)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    mu = torch.tensor([0.0, 0.07, 0.15, 0.35, 0.36], dtype=torch.float64)
    bins = ag.bin_index(mu)
    assert bins.tolist() == [0, 1, 2, 3, 3]
    cost = torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0])
    ag.dual_update_bins(cost, bins)
    lb = ag.lam_bins.tolist()
    assert lb[0] == 0.0 and lb[1] == 0.0 and abs(lb[2] - 0.49) < 1e-9 and abs(lb[3] - 0.99) < 1e-9
    sd = ag.state_dict()
    ag2 = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    ag2.load_state_dict(sd)
    assert ag2.lam_bins.tolist() == lb


def test_lambda_grid_mu_p_f3():
    """F3: lưới Lambda (mu_a × p_max): chỉ số ô = i_mu * J_p + i_p; ô không vi phạm giữ 0."""
    mu_e = [0.0, 0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325, 0.375]
    p_e = [-100.0, 10.0, 20.0, 25.0, 100.0]
    cfg = small_cfg(cmdp__lambda_bins_mu_a=mu_e, cmdp__lambda_bins_p_max_dBm=p_e, cmdp__alpha_lambda=1.0)
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE, seed=0)
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE)
    assert ag.n_bins == 32
    mu = torch.tensor([0.0, 0.0, 0.05, 0.35, 0.35], dtype=torch.float64)
    pm = torch.tensor([30.0, 0.0, 15.0, 30.0, 24.9], dtype=torch.float64)
    bins = ag.bin_index(mu, pm)
    assert bins.tolist() == [3, 0, 5, 31, 30]
    ag.dual_update_bins(torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]), bins)
    lb = ag.lam_bins.tolist()
    assert lb[3] == 0.0 and lb[0] == 0.0 and abs(lb[31] - 0.99) < 1e-9 and lb[30] == 0.0


def test_mu_a_train_values_f3():
    """F3: mu_a lúc train chỉ nhận giá trị trong lưới; ưu tiên hơn mu_a_train_range."""
    grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    cfg = small_cfg(csi__mu_a_train_range=[0.0, 0.35], csi__mu_a_train_values=grid)
    env = CovertMAEnv(cfg, n_envs=64, device=DEVICE, seed=0)
    env.reset()
    m = env.geo.mu_a.cpu().to(torch.float64)
    g = torch.tensor(grid, dtype=torch.float64)
    assert torch.all((m[:, None] - g[None, :]).abs().min(1).values < 1e-12)
    assert (m == 0.0).any() and (m > 0.3).any()
    env.reset(mu_a=0.2)                                               # đánh giá: mu_a cố định vẫn dùng được
    assert torch.all(env.geo.mu_a == 0.2)


def test_mu_robust_experiment_f3():
    """Kịch bản mu_robust bật đủ F1 + F3 và margin ban đầu ~22.5 dB."""
    from common.config_manager import apply_experiment
    cfg = apply_experiment(load_config(DEFAULT_CONFIG), "mu_robust")
    assert cfg["cmdp"]["cost_type"] == "indicator"
    assert len(cfg["cmdp"]["lambda_bins_mu_a"]) == 9 and len(cfg["cmdp"]["lambda_bins_p_max_dBm"]) == 5
    assert cfg["eval"]["viol_aggregate"] == "max"
    assert cfg["network"]["margin_head"]["enabled"] and cfg["beamforming"]["margin_max_dB"] == 30.0


def test_margin_head_f4():
    """F4: nhánh margin theo (p_n, mu_n): lịch khởi tạo đúng, không phụ thuộc chuẩn hóa obs, lưu/nạp được."""
    from common.config_manager import apply_experiment
    cfg = apply_experiment(apply_smoke_test(load_config(DEFAULT_CONFIG)), "mu_robust")
    env = CovertMAEnv(cfg, n_envs=8, device=DEVICE, seed=0)
    assert env.obs_cond_idx is not None
    ag = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE, cond_idx=env.obs_cond_idx)
    ag.set_action_bias(env.act_dim - 1, cfg["network"]["margin_bias_init"])
    assert ag.actor.use_mhead and ag.actor.mean[-1].out_features == env.act_dim - 1
    mmax = cfg["beamforming"]["margin_max_dB"]
    margins = []
    for mu in (0.0, 0.1, 0.35):
        obs = env.reset(p_max_dBm=30, mu_a=mu)
        ag.obs_rms.update(obs * 5.0 + 3.0)                         # thống kê lệch: (p, mu) vẫn phải thô
        a = ag.policy_action(obs)
        assert a.shape == (env.B, env.act_dim)
        margins.append(env.action_to_controls(a)["margin_db"].mean().item())
    assert margins[0] < 1.0 and 17.0 < margins[1] < 23.0 and margins[2] > 29.0
    ag2 = LagPPO(env.obs_dim, env.act_dim, cfg, DEVICE, cond_idx=env.obs_cond_idx)
    ag2.load_state_dict(ag.state_dict())
    obs = env.reset(p_max_dBm=30, mu_a=0.1)
    assert torch.allclose(ag.policy_action(obs), ag2.policy_action(obs))
    # Hung (obs hung, không margin) -> không có nhánh riêng
    hcfg = small_cfg(env__interface="hung")
    henv = CovertMAEnv(hcfg, n_envs=2, device=DEVICE, seed=0)
    assert henv.obs_cond_idx is None


def test_bc_teacher_matches_gs_full():
    """BC: nhãn thầy trên displacement_full tái tạo đúng vị trí đích của gs_full (pga_guided, beta = 1)."""
    import bc_pretrain
    from common.config_manager import load_config as _lc
    cfg_bc = apply_smoke_test(_lc(DEFAULT_CONFIG.parent / "lagppo_bc.yaml"))
    env = CovertMAEnv(cfg_bc, n_envs=4, device=DEVICE, seed=3)
    assert env.itf["pos_action"] == "displacement_full" and not env.obs_target
    env.reset(seed=11, p_max_dBm=30)
    a = bc_pretrain.teacher_action(env)
    assert a.shape == (env.B, env.act_dim) and float(a.abs().max()) <= 1.0
    T_bc = env.action_to_controls(a)["T_raw"]
    from gs_full.policy import GSFullPolicy
    cfg_gs = small_cfg()
    env2 = CovertMAEnv(cfg_gs, n_envs=4, device=DEVICE, seed=3)
    env2.reset(seed=11, p_max_dBm=30)
    T_gs = env2.action_to_controls(GSFullPolicy(cfg_gs, DEVICE).act(env2, None))["T_raw"]
    assert torch.allclose(T_bc, T_gs, atol=1e-6)
    # một vòng gom + hồi quy chạy được, loss giảm
    ag = LagPPO(env.obs_dim, env.act_dim, cfg_bc, DEVICE, cond_idx=env.obs_cond_idx)
    O, Y, _ = bc_pretrain.collect(env, ag, 1, student_drives=False, noise=0.0)
    ag.obs_rms.update(O)
    opt = torch.optim.Adam(ag.actor.parameters(), lr=1e-2)
    l0 = bc_pretrain.fit(ag, O, Y, 1, 64, opt, DEVICE)
    l1 = bc_pretrain.fit(ag, O, Y, 20, 64, opt, DEVICE)
    assert l1 < l0


def test_gs_full_matches_beta_one():
    """gs_full: beta = 1, margin 0 dB, mu_w = mu_ref; chạy được qua evaluate_point."""
    from gs_full.policy import GSFullPolicy
    cfg = small_cfg()
    pol = GSFullPolicy(cfg, DEVICE)
    env = CovertMAEnv(cfg, n_envs=4, device=DEVICE, seed=0)
    env.reset(p_max_dBm=30)
    ctrl = env.action_to_controls(pol.act(env, None))
    assert torch.allclose(ctrl["margin_db"], torch.zeros_like(ctrl["margin_db"]))
    m = evaluate_point(cfg, pol, 30.0, 0.0, 2, DEVICE)
    assert m["R_bar"] >= 0.0 and abs(m["margin_dB"]) < 1e-9


def test_pda_output_feasible():
    """Sửa 2026-11-07: PDA trả W thỏa (C1) công suất và (C3) leakage ước lượng <= p_th, ở mọi p_max."""
    from bsum_pda.pda import pda_beamformer, phi_beta, zf_covert_init
    from envs.covert import leakage_true
    cfg = small_cfg()
    for p in (0.0, 30.0):
        env = CovertMAEnv(cfg, n_envs=8, device=DEVICE, seed=3)
        env.reset(p_max_dBm=p)
        est = env.estimates()
        W = zf_covert_init(est["Hc"], est["h0"], env.p_max, env.p_th)
        phi, beta = phi_beta(est["Hc"], W)
        W2 = pda_beamformer(est["Hc"], est["h0"], W, phi, beta, env.p_max, env.p_th, S_max=20)
        pw = (W2.abs() ** 2).sum((-1, -2))
        assert torch.all(pw <= env.p_max * (1 + 1e-9))
        assert torch.all(leakage_true(W2, est["h0"]) <= env.p_th * (1 + 1e-6))
