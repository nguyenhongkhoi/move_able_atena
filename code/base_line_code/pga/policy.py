"""B2/B3 — PGA, PGA-hold, PGA-oracle [Của tôi, Sec. 6.2 (iii)–(v)].

Mỗi slot (chế độ every_slot) hoặc chỉ H slot đầu block (chế độ hold), xuất phát từ T^{t-1}:
    f(T) = sum_k log2(1 + gamma_hat_k(T, W(T))),  W = chi * MMSE(26) (mu_w = mu_ref)
    G bước gradient ascent (autograd), gradient chuẩn hóa từng anten, bước eta,
    sau mỗi bước chiếu về ||t - t^{t-1}|| <= Delta_max và vào vùng M; môi trường repair d_min.
- Không oracle: f, MMSE, chi dùng kênh ƯỚC LƯỢNG; môi trường tính MMSE + chi (rescale robust).
- Oracle: f, MMSE, chi dùng kênh THẬT (rho thật, g thật) cho tham chiếu perfect-CSI.
[CHƯA RÕ] G, eta, H, việc đưa chi vào hàm mục tiêu: theo đề xuất 06_baselines.md.
"""
from __future__ import annotations

import torch

from envs.beamforming import mmse_precoder, sinr, wmmse
from envs.covert import rescale_chi_exact
from envs.positions import clip_displacement, move_and_repair, project_box


def rate_and_W(env, T: torch.Tensor, oracle: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum rate (ước lượng hoặc thật) của MMSE + chi tại vị trí T — khả vi theo T.
    Kênh ước lượng dùng cận robust của env. Oracle dùng công suất rò rỉ thật."""
    est = env.est_model(T, oracle=oracle, normalize_users=True)
    a0 = torch.zeros(env.B, dtype=torch.float64, device=env.device)
    W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], env.mu_mmse(est, a0), env.p_max)
    p_th = torch.full_like(env.p_max, env.p_th)
    if oracle:
        W = rescale_chi_exact(W0, est["h0"], p_th)
    else:
        W, _ = env.chi_rescale(W0, est, p_th)
    rate = torch.log2(1.0 + sinr(est["Hc"], W)).sum(-1)
    return rate, W


def oracle_wmmse(env, T: torch.Tensor, a_mu_grid=(0.0,)) -> torch.Tensor:
    """WMMSE (cùng số vòng, mu_rel như env.step_controls) + chi trên kênh THẬT tại T.

    Kênh thật: Sigma_k = 0, eps_g = eps_rho = 0 -> chi đưa leakage thật về <= p_th (không lề thừa).
    a_mu_grid: thử từng a_mu (mu_w = mu_ref 10^{span a_mu}), mỗi instance giữ W có rate THẬT lớn nhất
    (genie chọn mu theo slot). Grid (0,) = bản mu cố định cũ (run 2026-12-01: 16.997 < gs_full -> mu cố định
    phạt leakage quá nặng, chi = 1, KHÔNG phải cận trên).
    """
    est = env.est_model(T, oracle=True, normalize_users=True)
    p_th = torch.full_like(env.p_max, env.p_th)
    best_W, best_r = None, None
    for a in a_mu_grid:
        am = torch.full((env.B,), float(a), dtype=torch.float64, device=env.device)
        W0 = wmmse(est["H"], est["Sigma_k"], est["G0"], env.mu_mmse(est, am), env.p_max,
                   env.wmmse_iters, env.bisection_steps, mu_rel=env.mu_rel(am))
        W = rescale_chi_exact(W0, est["h0"], p_th)
        r = torch.log2(1.0 + sinr(est["Hc"], W)).sum(-1)
        if best_W is None:
            best_W, best_r = W, r
        else:
            better = r > best_r
            best_W = torch.where(better[:, None, None], W, best_W)
            best_r = torch.where(better, r, best_r)
    return best_W


class PGAPolicy:
    needs_obs = False      # không đọc obs -> env bỏ qua đặc trưng gradient/đích PGA (v4)

    def __init__(self, cfg: dict, device, oracle: bool | None = None) -> None:
        c = cfg.get("pga", {})
        self.mode = c.get("mode", "every_slot")
        self.oracle = bool(c.get("oracle", False)) if oracle is None else oracle
        self.G = int(c.get("iters_per_slot", 10))
        self.step = float(c.get("step_lambda", 0.05))
        self.H = int(c.get("hold_move_slots_per_block", 5))
        # oracle_bf (2026-12-01): mmse = bản cũ (MMSE một lần); wmmse = tham chiếu,
        # cùng beamformer với gs_full/agent (WMMSE + mu_rel MONET) nhưng trên kênh THẬT.
        self.oracle_bf = str(c.get("oracle_bf", "mmse"))
        assert self.oracle_bf in ("mmse", "wmmse"), self.oracle_bf
        self.oracle_mu_grid = tuple(float(x) for x in c.get("oracle_a_mu_grid", [0.0]))

    def _ascent(self, env) -> torch.Tensor:
        T0 = env.T.detach()
        T = T0.clone()
        for _ in range(self.G):
            with torch.enable_grad():
                Tv = T.clone().requires_grad_(True)
                rate, _ = rate_and_W(env, Tv, self.oracle)
                (grad,) = torch.autograd.grad(rate.sum(), Tv)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            gn = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
            d = torch.where(gn > 1e-12, grad / gn.clamp_min(1e-12), torch.zeros_like(grad))
            T = project_box(T + self.step * d, env.A)
            T = project_box(clip_displacement(T, T0, env.dmax), env.A)
        return T.detach()

    def act(self, env, obs):
        move = self.mode == "every_slot" or (env.t % env.T_b) < self.H
        if env.antenna_mode == "fpa":
            move = False
        T_target = self._ascent(env) if move else None
        if self.oracle:
            # đoán trước vị trí sau repair (tất định) để tính W bằng kênh thật tại đúng vị trí đó
            T_new = env.T if T_target is None else move_and_repair(env.T, T_target, env.A, env.d_min,
                                                                   env.dmax, env.I_rep)[0]
            if self.oracle_bf == "wmmse":
                W = oracle_wmmse(env, T_new, self.oracle_mu_grid)
            else:
                _, W = rate_and_W(env, T_new, oracle=True)
            return {"T_raw": None if T_target is None else T_new, "W_fixed": W.detach(), "rescale": False}
        zeros = torch.zeros(env.B, dtype=torch.float64, device=env.device)
        return {"T_raw": T_target, "bf_mode": "mmse", "a_mu": zeros}
