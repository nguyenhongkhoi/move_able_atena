"""Phân tích covert: ngưỡng leakage, DEP, leakage robust, rescaling chi.

Nguồn:
- DEP tối thiểu xi*(P_w) = 1 - ln(1 + tau P_w / sigma_w^2) / (2 ln tau)      [Của tôi, Lemma 1, Eq. (12)]
  hợp lệ khi P_w <= sigma_w^2 (tau^2 - 1) / tau
- p_th = sigma_w^2 (tau^{2 eps} - 1) / tau                                  [Của tôi, Eq. (13)] = [Gốc-Mao, Eq. (6)]
- Leakage robust Pbar_w = (||W^H h0_hat|| + eps_g ||F0 W||_2)^2               [Của tôi, Eq. (15)]
- chi = min(1, sqrt(p) / (||W0^H h0_hat|| + eps_g ||F0 W0||_2))              [Của tôi, Corollary 1, Eq. (17)]

Mọi công suất đã chuẩn hóa theo noise user sigma^2; `sw2` = sigma_w_hat^2 / sigma^2.
"""
from __future__ import annotations

import math

import torch


def p_threshold(tau: float, eps: float, sw2: float = 1.0) -> float:
    """p_th   [Eq. (13)]."""
    return sw2 * (tau ** (2.0 * eps) - 1.0) / tau


def lemma1_validity_bound(tau: float, sw2: float = 1.0) -> float:
    """P_w tối đa để Lemma 1 hợp lệ: sigma_w^2 (tau^2 - 1) / tau."""
    return sw2 * (tau ** 2 - 1.0) / tau


def dep_min(P_w: torch.Tensor, tau: float, sw2: float = 1.0) -> torch.Tensor:
    """xi*(P_w)   [Eq. (12)]. Không kẹp -> có thể âm khi P_w vượt miền hợp lệ."""
    return 1.0 - torch.log1p(tau * P_w / sw2) / (2.0 * math.log(tau))


def leakage_true(W: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """P_w = ||W^H h0||^2   [Eq. (11)].  W [B,N,K], h0 [B,N] -> [B]."""
    return (torch.einsum("bnk,bn->bk", W.conj(), h0).abs() ** 2).sum(-1)


def rescale_chi_exact(W0: torch.Tensor, h0: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Co beamformer theo công suất rò rỉ thật khi CSI hoàn hảo."""
    leakage = leakage_true(W0, h0)
    # Đặt sàn trước căn bậc hai để đạo hàm hữu hạn cả khi rò rỉ bằng 0.
    chi = torch.sqrt(p) / torch.sqrt(torch.maximum(leakage, p).clamp_min(1e-300))
    return W0 * chi[:, None, None].to(W0.dtype)


def spectral_norm(A: torch.Tensor) -> torch.Tensor:
    """||A||_2 (giá trị kỳ dị lớn nhất), batched. Không dùng SVD (lỗi CUDA với ma trận hạng thấp, 2026-11-30)."""
    from .robust_aod import spec_norm
    return spec_norm(A)


def robust_leakage_amp(W: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor,
                       eps_g: torch.Tensor) -> torch.Tensor:
    """||W^H h0_hat|| + eps_g ||F0 W||_2   (vế trái (C3), Eq. (16)) -> [B].

    F0_hat: [B, L, N] (hàng path thừa = 0 nên không ảnh hưởng chuẩn spectral).
    """
    a = torch.linalg.vector_norm(torch.einsum("bnk,bn->bk", W.conj(), h0_hat), dim=-1)
    b = spectral_norm(F0_hat @ W)
    return a + eps_g * b


def rescale_chi(W0: torch.Tensor, h0_hat: torch.Tensor, F0_hat: torch.Tensor,
                eps_g: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W = chi W0, chi = min(1, sqrt(p)/s)   [Corollary 1, Eq. (17)]."""
    s = robust_leakage_amp(W0, h0_hat, F0_hat, eps_g)
    chi = torch.clamp(torch.sqrt(p) / s.clamp_min(1e-300), max=1.0)
    return W0 * chi[:, None, None].to(W0.dtype), chi


def worst_case_dg0(W: torch.Tensor, g0_hat: torch.Tensor, F0: torch.Tensor, eps_g: torch.Tensor,
                   path_mask0: torch.Tensor, n_iter: int = 200, n_restarts: int = 4,
                   gen: torch.Generator | None = None) -> torch.Tensor:
    """Tìm Delta g0 trên mặt cầu ||Delta g0|| = eps_g làm P_w lớn nhất
    (gradient ascent có chiếu, nhiều điểm khởi tạo)   [Của tôi, Sec. 6.3].

    P_w(dg) = ||W^H F0^H (g0_hat + dg)||^2 = ||M^H (g0_hat + dg)||^2 với M = F0 W  [B,L,K].
    Gradient theo dg (liên hợp Wirtinger) = M M^H (g0_hat + dg).
    Vì P_w lồi theo dg, bước minorize-maximize  dg <- eps_g * grad/||grad||
    (cực đại hóa xấp xỉ tuyến tính trên mặt cầu) làm P_w tăng đơn điệu.
    Trả về dg [B, L].
    """
    M = F0 @ W                                                    # [B,L,K]
    MMh = M @ M.conj().transpose(-1, -2)                          # [B,L,L]
    B, L = g0_hat.shape
    mask = path_mask0[None].to(g0_hat.dtype)
    best, best_val = None, None
    # khởi tạo 1: hướng của MMh g0_hat (tối ưu bậc nhất), còn lại ngẫu nhiên
    for r in range(n_restarts):
        if r == 0:
            d = torch.einsum("bij,bj->bi", MMh, g0_hat)
        else:
            re = torch.randn(B, L, generator=gen, device=g0_hat.device, dtype=torch.float64)
            im = torch.randn(B, L, generator=gen, device=g0_hat.device, dtype=torch.float64)
            d = torch.complex(re, im)
        d = d * mask
        d = d / torch.linalg.vector_norm(d, dim=-1, keepdim=True).clamp_min(1e-300) * eps_g[:, None]
        for _ in range(n_iter):
            grad = torch.einsum("bij,bj->bi", MMh, g0_hat + d) * mask
            d = grad / torch.linalg.vector_norm(grad, dim=-1, keepdim=True).clamp_min(1e-300) * eps_g[:, None]
        val = (torch.einsum("blk,bl->bk", M.conj(), g0_hat + d).abs() ** 2).sum(-1)
        if best is None:
            best, best_val = d, val
        else:
            better = val > best_val
            best = torch.where(better[:, None], d, best)
            best_val = torch.where(better, val, best_val)
    return best
