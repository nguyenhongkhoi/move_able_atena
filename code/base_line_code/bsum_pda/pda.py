"""Beamforming của BSUM-PDA [Gốc-Mao, Sec. III-A, Alg. 1] (batched, PyTorch).

Bài toán WMMSE tương đương (8):  f = sum_k beta_k g_k(phi_k, W, T) - log beta_k,
    g_k = |phi_k|^2 (sum_i |h_k^H w_i|^2 + sigma^2) - 2 Re{phi_k^* h_k^H w_k} + 1
- phi_k = h_k^H w_k / (sum_i |h_k^H w_i|^2 + sigma^2)                         (10)
- beta_k = (1 - phi_k^* h_k^H w_k)^{-1}                                       (11)
- PDA cho (12): W_1 = Proj_C1(W) (15), W_2 = Proj_C3(W) (16),
  w_k = (A + 2 varrho I)^{-1} (b_k + varrho [W_1]_k + varrho [W_2]_k)       (18)
  với A = sum_k beta_k |phi_k|^2 h_k h_k^H, b_k = beta_k phi_k h_k; varrho <- kappa varrho.
- (16) cần varsigma sao cho sum_k |h0^H [W_2]_k|^2 = p_th. Với Sherman–Morrison,
  h0^H (I + s h0 h0^H)^{-1} w = h0^H w / (1 + s ||h0||^2) nên s có NGHIỆM ĐÓNG
  s = (sqrt(P/p_th) - 1) / ||h0||^2 — tương đương bisection của Mao, chính xác hơn.
- Khởi tạo: ZF, giảm công suất đến khi thỏa covert (Mao, Sec. III).
sigma^2 = 1 (đã chuẩn hóa).
"""
from __future__ import annotations

import torch

from envs.beamforming import project_power, scale_to_power
from envs.covert import leakage_true


def zf_covert_init(Hc: torch.Tensor, h0: torch.Tensor, p_max: torch.Tensor, p_th: float) -> torch.Tensor:
    """ZF W = H (H^H H)^{-1}, scale lên p_max rồi giảm đến khi leakage <= p_th. Hc [B,K,N]."""
    H = Hc.transpose(1, 2)                                               # [B,N,K]
    G = H.conj().transpose(1, 2) @ H
    K = G.shape[-1]
    eye = torch.eye(K, dtype=G.dtype, device=G.device)
    W = H @ torch.linalg.solve(G + 1e-9 * eye, eye.expand_as(G))
    W = scale_to_power(W, p_max)
    L = leakage_true(W, h0)
    s = torch.sqrt(torch.clamp(p_th / L.clamp_min(1e-300), max=1.0))
    return W * s[:, None, None].to(W.dtype)


def phi_beta(Hc: torch.Tensor, W: torch.Tensor, noise: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(10), (11). Hc [B,K,N], W [B,N,K] -> phi [B,K] complex, beta [B,K] real > 0."""
    X = torch.einsum("bkn,bni->bki", Hc.conj(), W)                       # h_k^H w_i
    denom = (X.abs() ** 2).sum(-1) + noise
    d = torch.diagonal(X, dim1=-2, dim2=-1)                              # h_k^H w_k
    phi = d / denom
    beta = 1.0 / (1.0 - (d.abs() ** 2) / denom).clamp_min(1e-12)
    return phi, beta


def proj_c3(W: torch.Tensor, h0: torch.Tensor, p_th: float) -> torch.Tensor:
    """(16): chiếu lên C3 = {W : sum_k |h0^H w_k|^2 <= p_th} (nghiệm đóng Sherman–Morrison).

    Chỉ co thành phần của W dọc h0 -> ||W||_F không tăng (giữ (C1) nếu W đã thỏa (C1)).
    """
    h2 = (h0.abs() ** 2).sum(-1)
    P = leakage_true(W, h0)
    s = torch.clamp((torch.sqrt(P / p_th) - 1.0) / h2.clamp_min(1e-300), min=0.0)
    proj = torch.einsum("bn,bnk->bk", h0.conj(), W)                      # h0^H w_k
    return W - (s / (1.0 + s * h2))[:, None, None].to(W.dtype) * h0[:, :, None] * proj[:, None, :]


def pda_beamformer(Hc: torch.Tensor, h0: torch.Tensor, W_init: torch.Tensor, phi: torch.Tensor,
                   beta: torch.Tensor, p_max: torch.Tensor, p_th: float, rho0: float = 0.05,
                   kappa: float = 1.1, S_max: int = 500, tol: float = 1e-3,
                   feas_tol: float = 1e-4) -> torch.Tensor:
    """Algorithm 1 [Gốc-Mao]. Trả về W [B,N,K] THỎA (C1) và (C3).

    Sửa 2026-11-07 (diag_bsum.py): bản cũ dừng khi objective đổi <= tol sau <= 50 vòng, lúc varrho mới
    ≈ 5.9 -> W chưa về C1 ∩ C3 (leakage ước lượng tới 814 p_th @30 dBm). Nay chỉ dừng khi ĐỒNG THỜI
    objective hội tụ VÀ khả thi: max(||W - W1||, ||W - W2||) <= feas_tol ||W|| (W1, W2 = chiếu của W
    lên C1, C3 — tiêu chí hội tụ của phương pháp phạt), rồi chiếu W = Proj_C3(Proj_C1(W)) để bảo đảm
    khả thi khi chạm S_max. varrho0, kappa giữ đúng [Gốc-Mao, Sec. IV].
    """
    B, K, N = Hc.shape
    H = Hc.transpose(1, 2)                                               # [B,N,K]
    c = (beta * phi.abs() ** 2).to(Hc.dtype)                             # beta_k |phi_k|^2
    A = torch.einsum("bk,bkn,bkm->bnm", c, Hc, Hc.conj())               # sum_k c_k h_k h_k^H
    bvec = H * (beta * phi)[:, None, :]                                  # b_k = beta_k phi_k h_k
    eye = torch.eye(N, dtype=Hc.dtype, device=Hc.device)
    W, rho = W_init, rho0
    prev, conv = None, False
    for _ in range(S_max):
        W1 = project_power(W, p_max)                                     # (15)
        W2 = proj_c3(W, h0, p_th)                                      # (16)
        nW = torch.linalg.vector_norm(W, dim=(-2, -1)).clamp_min(1e-300)
        res = torch.maximum(torch.linalg.vector_norm(W - W1, dim=(-2, -1)),
                            torch.linalg.vector_norm(W - W2, dim=(-2, -1))) / nW
        if prev is not None and bool(torch.all(res <= feas_tol)) and bool(conv):
            break
        M = A + 2.0 * rho * eye
        W = torch.linalg.solve(M, bvec + rho * W1 + rho * W2)            # (18)
        quad = torch.einsum("bnk,bnm,bmk->b", W.conj(), A, W).real
        lin = 2.0 * torch.einsum("bnk,bnk->b", bvec.conj(), W).real
        obj = quad - lin + rho * ((W - W1).abs() ** 2).sum((-1, -2)) + rho * ((W - W2).abs() ** 2).sum((-1, -2))
        rho = rho * kappa
        conv = prev is not None and torch.all((prev - obj).abs() <= tol * (1.0 + obj.abs()))
        prev = obj
    return proj_c3(project_power(W, p_max), h0, p_th)                    # bảo đảm (C1), (C3)
