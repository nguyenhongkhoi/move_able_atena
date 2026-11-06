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


def pda_beamformer(Hc: torch.Tensor, h0: torch.Tensor, W_init: torch.Tensor, phi: torch.Tensor,
                   beta: torch.Tensor, p_max: torch.Tensor, p_th: float, rho0: float = 0.05,
                   kappa: float = 1.1, S_max: int = 50, tol: float = 1e-3) -> torch.Tensor:
    """Algorithm 1 [Gốc-Mao]. Trả về W [B,N,K]."""
    B, K, N = Hc.shape
    H = Hc.transpose(1, 2)                                               # [B,N,K]
    c = (beta * phi.abs() ** 2).to(Hc.dtype)                             # beta_k |phi_k|^2
    A = torch.einsum("bk,bkn,bkm->bnm", c, Hc, Hc.conj())               # sum_k c_k h_k h_k^H
    bvec = H * (beta * phi)[:, None, :]                                  # b_k = beta_k phi_k h_k
    eye = torch.eye(N, dtype=Hc.dtype, device=Hc.device)
    h2 = (h0.abs() ** 2).sum(-1)
    W, rho = W_init, rho0
    prev = None
    for _ in range(S_max):
        W1 = project_power(W, p_max)                                     # (15)
        P = leakage_true(W, h0)
        s = torch.clamp((torch.sqrt(P / p_th) - 1.0) / h2.clamp_min(1e-300), min=0.0)
        proj = torch.einsum("bn,bnk->bk", h0.conj(), W)                  # h0^H w_k
        W2 = W - (s / (1.0 + s * h2))[:, None, None].to(W.dtype) * h0[:, :, None] * proj[:, None, :]   # (16)
        M = A + 2.0 * rho * eye
        W = torch.linalg.solve(M, bvec + rho * W1 + rho * W2)            # (18)
        quad = torch.einsum("bnk,bnm,bmk->b", W.conj(), A, W).real
        lin = 2.0 * torch.einsum("bnk,bnk->b", bvec.conj(), W).real
        obj = quad - lin + rho * ((W - W1).abs() ** 2).sum((-1, -2)) + rho * ((W - W2).abs() ** 2).sum((-1, -2))
        rho = rho * kappa
        if prev is not None and torch.all((prev - obj).abs() <= tol * (1.0 + obj.abs())):
            break
        prev = obj
    return W
