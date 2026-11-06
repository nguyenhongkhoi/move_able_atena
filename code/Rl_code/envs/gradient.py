"""Gradient của sum rate ƯỚC LƯỢNG theo vị trí anten — đặc trưng thêm vào state (phương án A,
tác giả duyệt 2026-11-07; cần cập nhật Eq. (28) bài báo).

AP tính được hoàn toàn từ thông tin nó có (rho_hat, g_hat, Sigma_e, eps_g):
    R_hat(T) = sum_k log2(1 + gamma_hat_k(T, W(T))),  W = chi * MMSE(26) (mu_w = mu_ref)
    grad_T R_hat  bằng autograd (1 lần lan truyền ngược, batched).
Agent khi đó chỉ cần học KHI NÀO / ĐI BAO XA / KHI NÀO DỪNG, không phải tự khám phá hướng đi.
"""
from __future__ import annotations

import torch

from .beamforming import gamma0, mmse_precoder, mu_reference, sinr
from .channel import channels, error_covariance, field_response
from .covert import rescale_chi


def est_rate_and_grad(env, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(R_hat [B], dR_hat/dT [B,N,2]) tại vị trí T với kênh ước lượng của block hiện tại."""
    b = env.block_idx
    with torch.enable_grad():
        Tv = T.detach().clone().requires_grad_(True)
        F = field_response(Tv, env.geo.rho_hat, env.geo.path_mask)
        h = channels(F, env.blocks.g_hat[:, b])
        Hc = h[:, 1:]
        H = Hc.transpose(1, 2)
        Sig = error_covariance(F[:, 1:], env.geo.omega[:, 1:], env.sampler.nu).sum(1)
        eps = env.blocks.eps_g[:, b]
        G0 = gamma0(h[:, 0], F[:, 0], eps)
        W0 = mmse_precoder(H, Sig, G0, mu_reference(H, G0), env.p_max)
        W, _ = rescale_chi(W0, h[:, 0], F[:, 0], eps, torch.full_like(env.p_max, env.p_th))
        rate = torch.log2(1.0 + sinr(Hc, W)).sum(-1)
        (g,) = torch.autograd.grad(rate.sum(), Tv)
    return rate.detach(), torch.nan_to_num(g.detach(), nan=0.0, posinf=0.0, neginf=0.0)


def grad_unit_mag(env, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(hướng đơn vị [B,N,2], độ lớn [B,N,1]) của grad_T R_hat theo TỪNG anten.

    Dùng chung cho state (phương án A) và action vị trí dẫn hướng gradient (phương án E1, v3).
    """
    _, g = est_rate_and_grad(env, T)
    mag = torch.linalg.vector_norm(g, dim=-1, keepdim=True)            # [B,N,1]
    unit = torch.where(mag > 1e-12, g / mag.clamp_min(1e-12), torch.zeros_like(g))
    return unit, mag


def grad_features(env, T: torch.Tensor,
                  unit_mag: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """3N đặc trưng: hướng đơn vị (2N) + log(1 + độ lớn) (N) của gradient theo từng anten.

    unit_mag: kết quả grad_unit_mag đã tính sẵn (tránh tính gradient 2 lần mỗi slot).
    """
    B, N = T.shape[0], T.shape[1]
    if env.antenna_mode == "fpa":
        return torch.zeros(B, 3 * N, dtype=torch.float64, device=T.device)
    unit, mag = unit_mag if unit_mag is not None else grad_unit_mag(env, T)
    return torch.cat([unit.reshape(B, -1), torch.log1p(mag).reshape(B, -1)], dim=-1)


# ----------------------------------------------------------------------------- v4: đích PGA
def pga_target(env, T0: torch.Tensor, iters: int = 10, step: float = 0.05) -> dict:
    """Đích leo dốc nhiều bước nhỏ, GIỐNG HỆT PGAPolicy._ascent (base_line_code/pga/policy.py):
    G bước, mỗi bước t_n += step * ĝ_n (gradient chuẩn hóa từng anten), chiếu vào vùng M và
    ||t_n - t_n^{t-1}|| <= Δmax. Phương án E5 (v4, tác giả duyệt 2026-11-07).

    Trả về: T_target [B,N,2]; unit0/mag0 = gradient tại T0 (dùng lại cho state, phương án A);
            rate0 = R_hat(T0); rate_tgt = R_hat(T_target)  -> mức tăng dự đoán (phương án E7).
    """
    from .positions import clip_displacement, project_box
    T = T0.detach().clone()
    unit0 = mag0 = rate0 = None
    for it in range(max(1, int(iters))):
        rate, g = est_rate_and_grad(env, T)
        mag = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
        d = torch.where(mag > 1e-12, g / mag.clamp_min(1e-12), torch.zeros_like(g))
        if it == 0:
            unit0, mag0, rate0 = d, mag, rate
        T = project_box(T + step * d, env.A)
        T = project_box(clip_displacement(T, T0, env.dmax), env.A)
    rate_tgt, _ = est_rate_and_grad(env, T)
    return {"T_target": T.detach(), "unit0": unit0, "mag0": mag0, "rate0": rate0, "rate_tgt": rate_tgt}
