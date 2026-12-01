"""Kiểm mô hình MONET (2026-11-30): active warden, cận Prop. 2.2, chi Cor. 2.3, Gamma0 (22)."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from common.config_manager import apply_experiment, load_config, set_by_dotted
from envs import CovertMAEnv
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
