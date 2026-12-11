"""Cận leakage robust cho sai số gain VÀ AoD của warden — bài MONET, Sec. 2 (sec_model_covertness).

Ký hiệu (vị trí anten t_n theo đơn vị lambda, gốc tọa độ ở TÂM vùng di chuyển -> k0 = 2pi):
    c_n(T)   = min(2, k0 eps_rho ||t_n||)                                         Lemma 2.1, (14)
    kappa    = sqrt(L0 sum_n c_n^2)
    G~0 W    = [F0^ Dx W ; F0^ Dy W]
    theta3   = k0 eps_rho ||G~0 W||_F + sqrt(L0) (k0^2 eps_rho^2 / 2) sum_n ||t_n||^2 ||w_n||
    theta    = min(kappa ||W||_2, sqrt(L0) sum_n c_n ||w_n||, theta3)                (15)
    LHS(17)  = ||W^H h0^|| + eps_g ||F0^ W||_2 + (||g0^|| + eps_g) theta(W, T)     Prop. 2.2, (16)
    chi      = min(1, sqrt(p) / LHS(W0))                                          Cor. 2.3, (18)
    Gamma0   = h0^ h0^H + eps_g^2 F0^H F0^ + (||g0^|| + eps_g)^2 k0^2 eps_rho^2 G~0^H G~0   Remark 2.7, (22)
    G0       = [F0^ ; F0^ Dx ; F0^ Dy]  (3 L0 × N)                                Prop. 2.5, (19)
w_n = hàng n của W (trọng số anten n). F0^ [B, L, N] có thể có hàng path thừa = 0 (không ảnh hưởng).
Mọi hàm khả vi theo T và W (dùng trong PGA / gradient state).
"""
from __future__ import annotations

import math

import torch

K0 = 2.0 * math.pi


def spec_norm(M: torch.Tensor) -> torch.Tensor:
    """||M||_2 [..] không dùng SVD: 1 hàng/cột -> chuẩn vector; còn lại sqrt(lambda_max) của Gram nhỏ hơn
    (eigvalsh). Lý do (2026-11-30): torch.linalg.matrix_norm(ord=2) = SVD batch số phức trên CUDA báo
    'illegal memory access' với F0^W hạng thấp (hàng path thừa = 0), batch 50, RTX 3060."""
    m, n = M.shape[-2], M.shape[-1]
    if m == 1 or n == 1:
        return torch.linalg.vector_norm(M, dim=(-2, -1))
    G = M @ M.conj().transpose(-1, -2) if m <= n else M.conj().transpose(-1, -2) @ M
    G = 0.5 * (G + G.conj().transpose(-1, -2))
    return torch.sqrt(torch.linalg.eigvalsh(G)[..., -1].clamp_min(1e-300))


def _row_norms(W: torch.Tensor) -> torch.Tensor:
    """||w_n|| [B, N] (hàng n của W [B, N, K])."""
    return torch.linalg.vector_norm(W, dim=-1)


def c_coef(Tc: torch.Tensor, eps_rho: torch.Tensor) -> torch.Tensor:
    """c_n = min(2, k0 eps_rho ||t_n||)  -> [B, N]."""
    tn = torch.linalg.vector_norm(Tc, dim=-1)
    return torch.clamp(K0 * eps_rho[:, None] * tn, max=2.0)


def gtilde_W(F0: torch.Tensor, Tc: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(F0^ Dx W, F0^ Dy W), mỗi cái [B, L, K]."""
    Wx = Tc[..., 0:1].to(W.dtype) * W
    Wy = Tc[..., 1:2].to(W.dtype) * W
    return F0 @ Wx, F0 @ Wy


def theta_bound(W: torch.Tensor, F0: torch.Tensor, Tc: torch.Tensor, eps_rho: torch.Tensor,
                L0: int) -> torch.Tensor:
    """theta(W, T) của (15) -> [B]. eps_rho = 0 -> 0."""
    c = c_coef(Tc, eps_rho)                                              # [B,N]
    wn = _row_norms(W)                                                   # [B,N]
    sL = math.sqrt(L0)
    F0 = F0[:, :L0]                                                      # chỉ L0 path thật
    # vector_norm giữ gradient hữu hạn khi các hệ số bằng 0.
    t1 = sL * torch.linalg.vector_norm(c, dim=-1) * spec_norm(W)
    t2 = sL * (c * wn).sum(-1)
    Ax, Ay = gtilde_W(F0, Tc, W)
    fro = torch.linalg.vector_norm(torch.cat((Ax, Ay), dim=-1), dim=(-2, -1))
    tn2 = (Tc ** 2).sum(-1)                                              # ||t_n||^2
    t3 = K0 * eps_rho * fro + sL * 0.5 * (K0 * eps_rho) ** 2 * (tn2 * wn).sum(-1)
    return torch.minimum(torch.minimum(t1, t2), t3)


def robust_amp_aod(W: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor, g0_norm: torch.Tensor,
                   eps_g: torch.Tensor, Tc: torch.Tensor, eps_rho: torch.Tensor, L0: int) -> torch.Tensor:
    """Vế trái (17) -> [B]. Bình phương = cận trên P_w với mọi sai số (7)–(8)."""
    a = torch.linalg.vector_norm(torch.einsum("bnk,bn->bk", W.conj(), h0_hat), dim=-1)
    b = spec_norm(F0_hat[:, :L0] @ W)
    return a + eps_g * b + (g0_norm + eps_g) * theta_bound(W, F0_hat, Tc, eps_rho, L0)


def rescale_chi_aod(W0: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor, g0_norm: torch.Tensor,
                    eps_g: torch.Tensor, Tc: torch.Tensor, eps_rho: torch.Tensor, L0: int,
                    p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W = chi W0, chi = min(1, sqrt(p) / LHS(W0))   (Cor. 2.3, (18))."""
    s = robust_amp_aod(W0, h0_hat, F0_hat, g0_norm, eps_g, Tc, eps_rho, L0)
    chi = torch.clamp(torch.sqrt(p) / s.clamp_min(1e-300), max=1.0)
    return W0 * chi[:, None, None].to(W0.dtype), chi


def aod_grid_max(W: torch.Tensor, Tc: torch.Tensor, rho0: torch.Tensor, eps_rho: torch.Tensor,
                 grid: int = 41) -> torch.Tensor:
    """Cận trên ĐÃ CHỨNG MINH của max_{||δ|| <= eps_rho} ||W^H conj(a(ρ0 + δ))||  -> [B].

    a_n(ρ) = exp(j k0 t_n^T ρ) (L0 = 1). Lưới grid×grid trên hình vuông [-eps, eps]^2, giữ các điểm có
    ||δ|| <= eps + r (r = h/√2 là bán kính phủ, h = bước lưới) -> mọi điểm của đĩa cách một nút <= r.
    Hàm δ -> ||W^H conj(a)|| có hằng số Lipschitz L <= k0 Σ_n ||t_n|| ||w_n||, nên
        max_đĩa <= max_lưới + L r.
    Khả vi hầu khắp nơi theo W và T (amax) nên dùng được trong PGA / gradient state.
    """
    lin = torch.linspace(-1.0, 1.0, grid, dtype=Tc.dtype, device=Tc.device)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    unit = torch.stack((gx.flatten(), gy.flatten()), dim=-1)                       # [G2, 2]
    cover = (2.0 / (grid - 1)) / math.sqrt(2.0)                                       # r / eps
    keep = torch.linalg.vector_norm(unit, dim=-1) <= 1.0 + cover + 1e-12              # đĩa mở rộng
    unit = unit[keep]
    delta = eps_rho[:, None, None] * unit[None]                                       # [B, G, 2]
    phase = K0 * torch.einsum("bnd,bgd->bgn", Tc.to(delta.dtype), rho0[:, None].to(delta.dtype) + delta)
    h = torch.complex(torch.cos(phase), -torch.sin(phase)).to(W.dtype)               # conj(a)
    amp = torch.linalg.vector_norm(torch.einsum("bnk,bgn->bgk", W.conj(), h), dim=-1)  # [B, G]
    lip = K0 * (torch.linalg.vector_norm(Tc, dim=-1) * _row_norms(W)).sum(-1)
    return amp.amax(dim=-1) + lip * eps_rho * cover


def robust_amp_aod_grid(W: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor, g0_norm: torch.Tensor,
                        eps_g: torch.Tensor, Tc: torch.Tensor, eps_rho: torch.Tensor, L0: int,
                        rho0: torch.Tensor, grid: int = 41) -> torch.Tensor:
    """Vế trái (17) chặt hơn (L0 = 1): với h0 = g0 conj(a(ρ)), |g0| <= ||g0^|| + eps_g nên
        ||W^H h0|| <= (||g0^|| + eps_g) max_{||δ||<=eps_rho} ||W^H conj(a(ρ^+δ))||.
    Phần max được chặn bằng lưới + Lipschitz (aod_grid_max). Trả min với cận Taylor (17): min của hai
    cận hợp lệ vẫn hợp lệ. L0 > 1 -> giữ cận Taylor."""
    taylor = robust_amp_aod(W, h0_hat, F0_hat, g0_norm, eps_g, Tc, eps_rho, L0)
    if L0 != 1:
        return taylor
    grid_amp = (g0_norm + eps_g) * aod_grid_max(W, Tc, rho0, eps_rho, grid)
    return torch.minimum(taylor, grid_amp)


def rescale_chi_aod_grid(W0: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor, g0_norm: torch.Tensor,
                         eps_g: torch.Tensor, Tc: torch.Tensor, eps_rho: torch.Tensor, L0: int,
                         rho0: torch.Tensor, p: torch.Tensor, grid: int = 41) -> tuple[torch.Tensor, torch.Tensor]:
    """W = chi W0 với chi = min(1, sqrt(p) / LHS_grid(W0))."""
    s = robust_amp_aod_grid(W0, h0_hat, F0_hat, g0_norm, eps_g, Tc, eps_rho, L0, rho0, grid)
    chi = torch.clamp(torch.sqrt(p) / s.clamp_min(1e-300), max=1.0)
    return W0 * chi[:, None, None].to(W0.dtype), chi


def gamma0_aod(h0_hat: torch.Tensor, F0_hat: torch.Tensor, g0_norm: torch.Tensor, eps_g: torch.Tensor,
               Tc: torch.Tensor, eps_rho: torch.Tensor) -> torch.Tensor:
    """Gamma0 của (22) -> [B, N, N] Hermitian. Số hạng AoD có hạng <= 2 L0."""
    outer = h0_hat[:, :, None] * h0_hat[:, None, :].conj()
    FhF = F0_hat.conj().transpose(-1, -2) @ F0_hat
    dx = Tc[..., 0].to(FhF.dtype)
    dy = Tc[..., 1].to(FhF.dtype)
    GhG = dx[:, :, None] * FhF * dx[:, None, :] + dy[:, :, None] * FhF * dy[:, None, :]   # D F^H F D
    w3 = ((g0_norm + eps_g) * K0 * eps_rho) ** 2
    G = outer + (eps_g ** 2)[:, None, None] * FhF + w3[:, None, None].to(FhF.dtype) * GhG
    return 0.5 * (G + G.conj().transpose(-1, -2))


def g0_stack(F0_hat: torch.Tensor, Tc: torch.Tensor, L0: int) -> torch.Tensor:
    """G0 = [F0^; F0^ Dx; F0^ Dy] chỉ lấy L0 hàng path thật -> [B, 3 L0, N] (Prop. 2.5)."""
    F = F0_hat[:, :L0]
    dx = Tc[..., 0].to(F.dtype)[:, None, :]
    dy = Tc[..., 1].to(F.dtype)[:, None, :]
    return torch.cat([F, F * dx, F * dy], dim=1)


def rho_of_angles(ang: torch.Tensor) -> torch.Tensor:
    """Virtual direction theo quy ước code (channel.py): rho = [sin(th) cos(ph), cos(th)].
    ang [..., 2] = (th, ph). Jacobian có chuẩn phổ <= sqrt(2) -> L_rho = sqrt(2) (Eq. (2))."""
    th, ph = ang[..., 0], ang[..., 1]
    return torch.stack([torch.sin(th) * torch.cos(ph), torch.cos(th)], dim=-1)
