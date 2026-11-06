"""B2/B3 — PGA, PGA-hold, PGA-oracle [Của tôi, Sec. 6.2 (iii)–(v)].

Mỗi slot (chế độ every_slot) hoặc chỉ H slot đầu block (chế độ hold), xuất phát từ T^{t-1}:
    f(T) = sum_k log2(1 + gamma_hat_k(T, W(T))),  W = chi * MMSE(26) (mu_w = mu_ref)
    G bước gradient ascent (autograd), gradient chuẩn hóa từng anten, bước eta,
    sau mỗi bước chiếu về ||t - t^{t-1}|| <= Delta_max và vào vùng M; môi trường repair d_min.
- Không oracle: f, MMSE, chi dùng kênh ƯỚC LƯỢNG; môi trường tính MMSE + chi (rescale robust).
- Oracle: f, MMSE, chi dùng kênh THẬT (rho thật, g thật, eps_g = 0) -> cận tham chiếu.
[CHƯA RÕ] G, eta, H, việc đưa chi vào hàm mục tiêu: theo đề xuất 06_baselines.md.
"""
from __future__ import annotations

import torch

from envs.beamforming import gamma0, mmse_precoder, mu_reference, sinr
from envs.channel import channels, error_covariance, field_response
from envs.covert import rescale_chi
from envs.positions import clip_displacement, move_and_repair, project_box


def rate_and_W(env, T: torch.Tensor, oracle: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum rate (ước lượng hoặc thật) của MMSE + chi tại vị trí T — khả vi theo T."""
    b = env.block_idx
    if oracle:
        rho, g = env.geo.rho, env.blocks.g_true[:, b]
        eps = torch.zeros(env.B, dtype=torch.float64, device=env.device)
    else:
        rho, g = env.geo.rho_hat, env.blocks.g_hat[:, b]
        eps = env.blocks.eps_g[:, b]
    F = field_response(T, rho, env.geo.path_mask)
    h = channels(F, g)
    Hc = h[:, 1:]
    H = Hc.transpose(1, 2)
    if oracle:
        Sig = torch.zeros(env.B, env.N, env.N, dtype=H.dtype, device=env.device)
    else:
        Sig = error_covariance(F[:, 1:], env.geo.omega[:, 1:], env.sampler.nu).sum(1)
    G0 = gamma0(h[:, 0], F[:, 0], eps)
    W0 = mmse_precoder(H, Sig, G0, mu_reference(H, G0), env.p_max)
    W, _ = rescale_chi(W0, h[:, 0], F[:, 0], eps, torch.full_like(env.p_max, env.p_th))
    rate = torch.log2(1.0 + sinr(Hc, W)).sum(-1)
    return rate, W


class PGAPolicy:
    needs_obs = False      # không đọc obs -> env bỏ qua đặc trưng gradient/đích PGA (v4)

    def __init__(self, cfg: dict, device, oracle: bool | None = None) -> None:
        c = cfg.get("pga", {})
        self.mode = c.get("mode", "every_slot")
        self.oracle = bool(c.get("oracle", False)) if oracle is None else oracle
        self.G = int(c.get("iters_per_slot", 10))
        self.step = float(c.get("step_lambda", 0.05))
        self.H = int(c.get("hold_move_slots_per_block", 5))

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
            _, W = rate_and_W(env, T_new, oracle=True)
            return {"T_raw": None if T_target is None else T_new, "W_fixed": W.detach(), "rescale": False}
        zeros = torch.zeros(env.B, dtype=torch.float64, device=env.device)
        return {"T_raw": T_target, "bf_mode": "mmse", "a_mu": zeros}
