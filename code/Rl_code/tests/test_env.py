"""Unit test môi trường — sanity checks [Của tôi, Sec. 6.3] + 04_algorithm.md mục F.

Chạy (trên MÁY CHẠY):
    python -m pytest code/Rl_code/tests -q
    TEST_DEVICE=cuda python -m pytest code/Rl_code/tests -q     # (tùy chọn) kiểm trên GPU
"""
from __future__ import annotations

import copy
import math
import os

import pytest
import torch

from common.config_manager import load_config, set_by_dotted
from common.paths import DEFAULT_CONFIG
from envs import CovertMAEnv
from envs.beamforming import mmse_precoder, mu_from_action, sinr, wmmse
from envs.covert import (dep_min, leakage_true, p_threshold, rescale_chi, robust_leakage_amp,
                         worst_case_dg0)
from envs.positions import min_pair_distance, move_and_repair

DEVICE = os.environ.get("TEST_DEVICE", "cpu")
TOL = 1e-7


def make_cfg(**over) -> dict:
    cfg = load_config(DEFAULT_CONFIG)
    for k, v in over.items():
        set_by_dotted(cfg, k.replace("__", "."), v)
    return cfg


def make_env(B=32, seed=0, **over) -> CovertMAEnv:
    return CovertMAEnv(make_cfg(**over), n_envs=B, device=DEVICE, seed=seed)


def rand_action(env, gen=None):
    return 2 * torch.rand(env.B, env.act_dim, generator=gen, device=env.device) - 1


# ----------------------------------------------------------------------------- covert
def test_dep_equals_target_at_threshold():
    """xi*(p_th) = 1 - eps_c   [Eq. (12)–(13)]."""
    tau, eps = 1.5, 0.05
    pth = p_threshold(tau, eps)
    assert abs(dep_min(torch.tensor(pth, dtype=torch.float64), tau).item() - (1 - eps)) < 1e-12


def test_p_th_value():
    """p_th ≈ 0.0276 sigma_w^2 (≈ -15.6 dB)   [Của tôi, Sec. 3.1]."""
    pth = p_threshold(1.5, 0.05)
    assert abs(pth - 0.0276) < 2e-4
    assert abs(10 * math.log10(pth) + 15.6) < 0.1


@pytest.mark.parametrize("mode", ["mmse", "wmmse"])
def test_rescaling_satisfies_C1_C3(mode):
    """Sau rescaling: (C3) và (C1) đúng, (C3) chặt khi chi < 1   [Corollary 1]."""
    env = make_env(B=64)
    env.reset()
    g = torch.Generator(device=env.device).manual_seed(1)
    for _ in range(3):                                    # di chuyển vài bước cho vị trí đa dạng
        env.step(rand_action(env, g))
    est = env.estimates()
    a_mu = 2 * torch.rand(env.B, generator=g, device=env.device, dtype=torch.float64) - 1
    mu_w = mu_from_action(a_mu, est["mu_ref"])
    if mode == "mmse":
        W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], mu_w, env.p_max)
    else:
        W0 = wmmse(est["H"], est["Sigma_k"], est["G0"], mu_w, env.p_max, 8)
    p = torch.full_like(env.p_max, env.p_th)
    W, chi = rescale_chi(W0, est["h0"], est["F0"], est["eps_g"], p)
    amp = robust_leakage_amp(W, est["h0"], est["F0"], est["eps_g"])
    pw = (W.abs() ** 2).sum((-1, -2))
    assert torch.all(amp <= math.sqrt(env.p_th) * (1 + TOL))
    assert torch.all(pw <= env.p_max * (1 + TOL))
    tight = chi < 1
    assert torch.allclose(amp[tight], torch.full_like(amp[tight], math.sqrt(env.p_th)), rtol=1e-6)
    assert torch.all((W0.abs() ** 2).sum((-1, -2)) <= env.p_max * (1 + TOL))


def test_proposition1_worst_case_boundary_error():
    """Prop. 1: với Delta g0 xấu nhất trên mặt cầu ||Delta g0|| = eps_g: P_w <= Pbar_w <= p_th."""
    env = make_env(B=64)
    env.reset()
    env.step(rand_action(env))
    est = env.estimates()
    W0 = wmmse(est["H"], est["Sigma_k"], est["G0"], est["mu_ref"] * 1e-2, env.p_max, 8)
    W, _ = rescale_chi(W0, est["h0"], est["F0"], est["eps_g"], torch.full_like(env.p_max, env.p_th))
    g0h = est["g_hat"][:, 0]
    dg = worst_case_dg0(W, g0h, est["F0"], est["eps_g"], env.geo.path_mask[0])
    assert torch.allclose(torch.linalg.vector_norm(dg, dim=-1), est["eps_g"], rtol=1e-6)
    h0 = torch.einsum("bln,bl->bn", est["F0"].conj(), g0h + dg)
    P = leakage_true(W, h0)
    Pbar = robust_leakage_amp(W, est["h0"], est["F0"], est["eps_g"]) ** 2
    assert torch.all(P <= Pbar * (1 + TOL))
    assert torch.all(Pbar <= env.p_th * (1 + TOL))
    # tìm kiếm phải tốt hơn (hoặc bằng) 200 hướng ngẫu nhiên trên mặt cầu
    best_rand = torch.zeros_like(P)
    for _ in range(200):
        d = torch.complex(torch.randn_like(g0h.real), torch.randn_like(g0h.real)) * env.geo.path_mask[0]
        d = d / torch.linalg.vector_norm(d, dim=-1, keepdim=True) * est["eps_g"][:, None]
        hr = torch.einsum("bln,bl->bn", est["F0"].conj(), g0h + d)
        best_rand = torch.maximum(best_rand, leakage_true(W, hr))
    assert torch.all(P >= best_rand * (1 - 1e-6))


def test_no_violation_when_no_angle_error():
    """mu_a = 0, sai số gain bị chặn + rescaling -> cost ≡ 0, viol = 0   [Của tôi, Sec. 5.2]."""
    for mode in ("ball", "sphere", "worst"):
        env = make_env(B=16, csi__warden_err_mode=mode, time__N_s=12, time__T_b=4)
        env.reset()
        done = False
        while not done:
            _, r, c, done, info = env.step(rand_action(env))
            assert torch.all(c <= 1e-9), mode
            assert not info["viol"].any(), mode
            assert torch.all(info["dep"][info["dep_valid"]] >= 1 - 0.05 - 1e-9)


# ----------------------------------------------------------------------------- kênh
def test_expected_channel_gain():
    """E||h_k||^2 ≈ N beta_k (1 + nu^2)   [Của tôi, Sec. 2.1–2.2]."""
    env = make_env(B=4000, seed=3)
    env.reset()
    tr = env.truth()
    N = env.N
    ratio_u = (tr["Hc"].abs() ** 2).sum(-1) / (N * env.geo.beta[:, 1:])
    assert abs(ratio_u.mean().item() - (1 + env.sampler.nu ** 2)) < 0.04
    # warden: E||h0||^2 ≈ N beta_0 (sai số bị chặn nhỏ, delta0 = 0.1)
    ratio_w = (tr["h0"].abs() ** 2).sum(-1) / (N * env.geo.beta[:, 0])
    assert abs(ratio_w.mean().item() - 1.0) < 0.06


def test_warden_independent_and_far():
    """Warden độc lập với user, d0 ∈ [300, 450] m (tác giả chốt)."""
    env = make_env(B=2000)
    env.reset()
    d = env.geo.dist_m
    assert torch.all(d[:, 0] >= 300) and torch.all(d[:, 0] <= 450)
    assert torch.all(d[:, 1:] >= 200) and torch.all(d[:, 1:] <= 300)
    c = torch.corrcoef(torch.stack([d[:, 0], d[:, 1:].mean(1)]))[0, 1]
    assert abs(c.item()) < 0.1


def test_virtual_aod_error_bound():
    """rho_hat - rho ∈ [-mu, mu]^2 cho mọi path   [Gốc-Mao, Sec. IV]."""
    env = make_env(B=200, csi__mu_a_train_range=[0.0, 0.35])
    env.reset()
    e = (env.geo.rho_hat - env.geo.rho).abs()
    mu = env.geo.mu_a[:, None, None, None]
    assert torch.all(e <= mu + 1e-12)
    env.reset(mu_a=0.0)
    assert torch.allclose(env.geo.rho_hat, env.geo.rho)


def test_common_random_numbers():
    """Cùng seed -> cùng kênh, bất kể hành động (công bằng giữa thuật toán)."""
    e1, e2 = make_env(B=8, seed=7), make_env(B=8, seed=99)
    e1.reset(seed=123, p_max_dBm=20)
    e2.reset(seed=123, p_max_dBm=20)
    assert torch.equal(e1.blocks.g_true, e2.blocks.g_true)
    assert torch.equal(e1.geo.rho, e2.geo.rho)
    e1.step(rand_action(e1))
    e2.step(torch.zeros(e2.B, e2.act_dim))
    assert torch.equal(e1.blocks.g_true, e2.blocks.g_true)


def test_mixed_monet_virtual_aod_keeps_scalar_channel_draws():
    env = make_env(B=3, monet__enabled=True, monet__data_jamming=True, monet__P_J_dBm=20,
                   env__obs_grad=False, env__obs_target=False)
    levels = torch.tensor([0., .05, .20], dtype=torch.float64)
    env.reset(seed=17, p_max_dBm=30., mu_a=0., virtual_aod_mu=levels)
    mixed = env.mon
    for index, level in enumerate(levels.tolist()):
        env.mon_cfg["virtual_aod_mu"] = level
        env.reset(seed=17, p_max_dBm=30., mu_a=0.)
        for key in ("rho_hat", "rho_true", "eps_rho", "virtual_aod_mu", "g0_true", "data_noise_true"):
            torch.testing.assert_close(mixed[key][index], env.mon[key][index], rtol=0., atol=0.)


# ----------------------------------------------------------------------------- kích thước
@pytest.mark.parametrize("N,L", [(4, 4), (6, 4), (8, 4), (6, 3), (6, 15)])
def test_obs_and_action_dims(N, L):
    K = 4
    for itf, mode in (("proposed", "ma"), ("proposed", "fpa"), ("hung", "ma"), ("hung", "fpa"),
                      ("abl_full_action", "ma"), ("abl_no_margin", "ma")):
        env = make_env(B=2, system__N=N, system__L_users=L, system__L_warden=L,
                       env__interface=itf, env__antenna_mode=mode)
        obs = env.reset()
        assert obs.shape == (2, env.obs_dim)
        if itf == "hung":
            assert env.obs_dim == 2 * (K + 1) * N + 2 * N + 2
        else:   # + 3N: gradient (phương án A) + (2N + 1): đích PGA và mức tăng dự đoán (E7, v4)
            assert env.obs_dim == 2 * N + 4 * (K + 1) * L + 2 * (K + 1) * N + 2 * K + 4 + 3 * N + 2 * N + 1
        # v3/v4: proposed/abl_* dùng grad_guided/pga_guided (3N), Hung dùng vị trí tuyệt đối (2N)
        pos = 0 if mode == "fpa" else (2 * N if itf == "hung" else 3 * N)
        exp = {"proposed": pos + 2, "hung": pos + 2 * N * K, "abl_full_action": pos + 2 * N * K,
               "abl_no_margin": pos + 1}[itf]
        assert env.act_dim == exp
        obs2, r, c, done, info = env.step(rand_action(env))
        assert obs2.shape == obs.shape and torch.isfinite(obs2).all() and torch.isfinite(r).all()


def test_default_dims_match_docs():
    env = make_env(B=1)
    assert env.obs_dim == 195 and env.act_dim == 20            # 164 + 3N (grad) + 2N+1 (đích PGA, v4); act 3N + 2
    env = make_env(B=1, env__obs_grad=False, env__obs_target=False)
    assert env.obs_dim == 164
    env = make_env(B=1, env__obs_target=False)
    assert env.obs_dim == 182                                  # v2/v3
    env = make_env(B=1, env__interface_overrides={"pos_action": "displacement"})
    assert env.act_dim == 14                                   # v2


def _split_action(env, beta, res, rest=0.0):
    """Ghép action grad_guided: [b (N) | residual (2N) | a_mu | a_m]."""
    N = env.N
    return torch.cat([torch.full((env.B, N), float(beta)), torch.full((env.B, 2 * N), float(res)),
                      torch.full((env.B, env.act_dim - 3 * N), float(rest))], dim=-1)


def test_grad_guided_action_follows_gradient():
    """E1: residual = 0 -> T_raw - T = Δmax β ĝ đúng hướng gradient đã cache trong state."""
    from envs.gradient import grad_unit_mag
    env = make_env(B=16, seed=3, env__interface_overrides={"pos_action": "grad_guided"})   # v3
    env.reset(p_max_dBm=30)
    unit, _ = grad_unit_mag(env, env.T)
    assert torch.allclose(env._gdir, unit)
    ctrl = env.action_to_controls(_split_action(env, beta=0.0, res=0.0))     # b=0 -> β=0.5
    d = ctrl["T_raw"] - env.T
    expect = env.dmax * 0.5 * unit
    expect = torch.where(torch.linalg.vector_norm(expect, dim=-1, keepdim=True) < env.move_deadzone * env.dmax,
                         torch.zeros_like(expect), expect)
    assert torch.allclose(d, expect, atol=1e-12)


def test_deadzone_hold_gives_eta_one():
    """E2: β = 0 và residual nhỏ -> mọi anten đứng yên, eta = 1, vị trí không đổi."""
    env = make_env(B=8, seed=5)
    env.reset(p_max_dBm=20)
    T0 = env.T.clone()
    # residual 0.2 -> ||Δ|| = 0.25·0.2·√2·Δmax ≈ 0.07 Δmax < 0.1 Δmax
    _, _, _, _, info = env.step(_split_action(env, beta=-1.0, res=0.2))
    assert torch.equal(env.T, T0)
    assert torch.allclose(info["eta_mov"], torch.ones_like(info["eta_mov"]))
    # đi hết bước theo gradient -> có di chuyển (eta < 1), TRỪ instance mà repair phải trả mọi anten
    # về chỗ cũ (lưới FPA cách đúng d_min, bước Δmax làm các anten kề nhau va nhau) -> rep_frac > 0
    _, _, _, _, info = env.step(_split_action(env, beta=1.0, res=0.0))
    moved = info["eta_mov"] < 1.0
    assert (moved | (info["rep_frac"] > 0)).all()
    assert moved.double().mean() >= 0.5


def test_gradient_feature_points_uphill():
    """Đi một bước nhỏ theo hướng gradient trong state -> rate ước lượng tăng (gần như mọi instance)."""
    from envs.gradient import est_rate_and_grad
    env = make_env(B=64, seed=4)
    env.reset(p_max_dBm=30)
    r0, g = est_rate_and_grad(env, env.T)
    gn = g / torch.linalg.vector_norm(g, dim=(-1, -2), keepdim=True).clamp_min(1e-12)
    r1, _ = est_rate_and_grad(env, env.T + 1e-3 * gn)
    assert (r1 >= r0 - 1e-9).float().mean() > 0.95
    obs = env._obs()
    assert obs.shape[-1] == env.obs_dim and torch.isfinite(obs).all()


# ----------------------------------------------------------------------------- vị trí
def test_repair_invariants():
    """Sau move+repair: trong vùng, ||d|| <= Delta_max, mọi cặp >= d_min."""
    env = make_env(B=256)
    env.reset()
    g = torch.Generator(device=env.device).manual_seed(5)
    for _ in range(20):
        T_prev = env.T
        T_raw = T_prev + 0.6 * torch.randn(T_prev.shape, generator=g, device=env.device, dtype=T_prev.dtype)
        T_new, rep = move_and_repair(T_prev, T_raw, env.A, env.d_min, env.dmax, env.I_rep)
        assert torch.all(T_new >= -1e-12) and torch.all(T_new <= env.A + 1e-12)
        assert torch.all(torch.linalg.vector_norm(T_new - T_prev, dim=-1) <= env.dmax + 1e-9)
        assert torch.all(min_pair_distance(T_new) >= env.d_min - 1e-8)
        assert torch.all((rep >= 0) & (rep <= 1))
        env.T = T_new


def test_fpa_positions_fixed_and_keep_positions():
    env = make_env(B=4, env__antenna_mode="fpa", time__N_s=6, time__T_b=3)
    env.reset()
    grid = env.T.clone()
    for _ in range(6):
        env.step(rand_action(env))
    assert torch.equal(env.T, grid)

    env = make_env(B=4, time__N_s=6, time__T_b=3)
    env.reset()
    grid = env.fpa_positions
    for _ in range(6):
        env.step(torch.ones(env.B, env.act_dim))
    moved = env.T.clone()
    assert not torch.allclose(moved, grid.expand_as(moved))
    env.reset()                                   # giữ vị trí (tác giả chốt)
    assert torch.equal(env.T, moved)
    env.reset(keep_positions=False)
    assert torch.allclose(env.T, grid.expand_as(env.T))


# ----------------------------------------------------------------------------- beamforming
def test_wmmse_improves_over_mmse_init():
    """WMMSE (mu nhỏ) cho rate ước lượng trung bình >= MMSE khởi tạo."""
    env = make_env(B=256, seed=11)
    env.reset(p_max_dBm=30)
    est = env.estimates()
    mu = est["mu_ref"] * 1e-3
    W_init = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], mu, env.p_max)
    W = wmmse(est["H"], est["Sigma_k"], est["G0"], mu, env.p_max, 8)
    r0 = torch.log2(1 + sinr(est["Hc"], W_init)).sum(-1).mean()
    r1 = torch.log2(1 + sinr(est["Hc"], W)).sum(-1).mean()
    assert r1 >= r0 - 1e-6
    assert torch.all((W.abs() ** 2).sum((-1, -2)) <= env.p_max * (1 + TOL))


def test_snr_calibration():
    """SNR trung bình mỗi user (không covert) ở 30 dBm nằm quanh 20–25 dB   [Của tôi, Sec. 6.1]."""
    env = make_env(B=2000)
    env.reset(p_max_dBm=30)
    tr = env.truth()
    snr = env.p_max / env.K * (tr["Hc"].abs() ** 2).sum(-1).mean(-1)   # MRT/chia đều công suất, cận trên thô
    snr_db = 10 * torch.log10(snr).mean().item()
    assert 15.0 < snr_db < 30.0, snr_db


# ----------------------------------------------------------------------------- reward kiểu Hung
def test_hung_reward_zero_if_violate():
    env = make_env(B=64, env__interface="hung", time__N_s=5, time__T_b=5)
    env.reset(p_max_dBm=30)
    _, r, c, done, info = env.step(rand_action(env))
    ok = info["c3_ok_est"]
    assert torch.all(r[~ok] == 0)
    assert torch.allclose(r[ok], info["R_sum"][ok].float())
    # không rescale -> ở 30 dBm với W ngẫu nhiên gần như chắc chắn vi phạm
    assert (~ok).float().mean() > 0.5
