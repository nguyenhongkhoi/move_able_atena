"""Beamforming: MMSE khởi tạo + WMMSE kỳ vọng-MSE có phạt leakage (batched).

Nguồn [Của tôi, Sec. 5.1]:
- A_k = h_hat_k h_hat_k^H + Sigma_{e,k}  (= E[h_k h_k^H | g_hat_k])
- Gamma0 = h0_hat h0_hat^H + eps_g^2 F0^H F0
- u_k = h_hat_k^H w_k / (sum_i w_i^H A_k w_i + sigma^2),  e_k = 1 - u_k^* h_hat_k^H w_k,  q_k = 1/e_k   (24)
- w_k = (sum_j q_j |u_j|^2 A_j + mu_w Gamma0 + lam I)^{-1} q_k u_k h_hat_k, lam >= 0 nhỏ nhất
  để ||W||_F^2 <= p_max (bisection trên phân rã trị riêng)                                       (25)
- Khởi tạo MMSE: M = H H^H + Sigma_e + mu_w Gamma0 + xi_r I, xi_r = K sigma^2 / p_max,
  W_init ∝ M^{-1} H, scale lên p_max                                                              (26)
- mu_w = mu_ref 10^{3 a_mu},  mu_ref = tr(H H^H) / tr(Gamma0)                                    (27)

Quy ước: sigma^2 = 1 (đã chuẩn hóa). Tính trong complex128 để ổn định số.
"""
from __future__ import annotations

import torch

from .utils import herm, hermitize


def gamma0(h0_hat: torch.Tensor, F0_hat: torch.Tensor, eps_g: torch.Tensor) -> torch.Tensor:
    """Gamma0 = h0 h0^H + eps_g^2 F0^H F0   -> [B,N,N]."""
    outer = h0_hat[:, :, None] * h0_hat[:, None, :].conj()
    FhF = herm(F0_hat) @ F0_hat
    return hermitize(outer + (eps_g ** 2)[:, None, None] * FhF)


def mu_reference(H: torch.Tensor, G0: torch.Tensor) -> torch.Tensor:
    """mu_ref = tr(H H^H) / tr(Gamma0)   [Eq. (27)]."""
    num = (H.abs() ** 2).sum(dim=(-1, -2))
    den = torch.diagonal(G0, dim1=-2, dim2=-1).real.sum(-1)
    return num / den.clamp_min(1e-300)


def mu_from_action(a_mu: torch.Tensor, mu_ref: torch.Tensor, log_span: float = 3.0) -> torch.Tensor:
    """mu_w = mu_ref * 10^{log_span * a_mu}, a_mu ∈ [-1, 1]   [Eq. (27)]."""
    return mu_ref * (10.0 ** (log_span * a_mu))


def project_power(W: torch.Tensor, p_max: torch.Tensor) -> torch.Tensor:
    """Chiếu vào (C1): scale xuống nếu ||W||_F^2 > p_max."""
    pw = (W.abs() ** 2).sum(dim=(-1, -2))
    s = torch.sqrt(torch.clamp(p_max / pw.clamp_min(1e-300), max=1.0))
    return W * s[:, None, None].to(W.dtype)


def scale_to_power(W: torch.Tensor, p_max: torch.Tensor) -> torch.Tensor:
    pw = (W.abs() ** 2).sum(dim=(-1, -2))
    s = torch.sqrt(p_max / pw.clamp_min(1e-300))
    return W * s[:, None, None].to(W.dtype)


def mmse_precoder(H: torch.Tensor, Sigma_e: torch.Tensor, G0: torch.Tensor, mu_w: torch.Tensor,
                  p_max: torch.Tensor, noise: float = 1.0) -> torch.Tensor:
    """W ∝ M^{-1} H, scale lên p_max   [Eq. (26)].

    H [B,N,K] (cột = h_hat_k), Sigma_e [B,N,N] = sum_k Sigma_{e,k}.
    """
    B, N, K = H.shape
    xi_r = K * noise / p_max
    eye = torch.eye(N, dtype=H.dtype, device=H.device)
    M = H @ herm(H) + Sigma_e + mu_w[:, None, None] * G0 + xi_r[:, None, None] * eye
    W = torch.linalg.solve(hermitize(M), H)
    return scale_to_power(W, p_max)


def _bisect_lambda(D: torch.Tensor, Z2: torch.Tensor, p_max: torch.Tensor, n_steps: int) -> torch.Tensor:
    """lam >= 0 nhỏ nhất với P(lam) = sum_n Z2_n / (D_n + lam)^2 <= p_max.

    D [B,N] trị riêng (>= 0), Z2 [B,N] = sum_k |(U^H c_k)_n|^2.
    """
    D = D.clamp_min(0.0)

    def P(lam):
        # clamp 1e-150 để bình phương không underflow về 0 (tránh 0/0)
        return (Z2 / (D + lam[:, None]).clamp_min(1e-150) ** 2).sum(-1)

    zero = torch.zeros_like(p_max)
    ok0 = P(zero) <= p_max
    hi = torch.sqrt(Z2.sum(-1) / p_max).clamp_min(1e-300)     # P(hi) <= sum Z2 / hi^2 = p_max
    lo = torch.zeros_like(hi)
    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        too_big = P(mid) > p_max
        lo = torch.where(too_big, mid, lo)
        hi = torch.where(too_big, hi, mid)
    return torch.where(ok0, zero, hi)                           # hi luôn khả thi


def wmmse(H: torch.Tensor, Sigma_k: torch.Tensor, G0: torch.Tensor, mu_w: torch.Tensor,
          p_max: torch.Tensor, n_iter: int = 8, bisection_steps: int = 40,
          noise: float = 1.0, W_init: torch.Tensor | None = None,
          mu_rel: torch.Tensor | None = None) -> torch.Tensor:
    """WMMSE kỳ vọng-MSE có phạt leakage   [Eq. (24)–(26)].

    H [B,N,K]; Sigma_k [B,K,N,N] (hiệp phương sai sai số từng user); G0 [B,N,N];
    mu_w, p_max [B]. Trả về W0 [B,N,K] với ||W0||_F^2 <= p_max.
    mu_rel [B] (MONET, Remark 2.7): trọng số leakage chuẩn hóa MỖI vòng lặp
        mu_it = mu_rel * tr(sum_j q_j |u_j|^2 A_j) / tr(Gamma0)   (mu_w chỉ dùng cho khởi tạo MMSE).
    """
    B, N, K = H.shape
    hk = H.transpose(1, 2)                                                   # [B,K,N]
    A = hk[:, :, :, None] * hk[:, :, None, :].conj() + Sigma_k                # [B,K,N,N]
    W = mmse_precoder(H, Sigma_k.sum(1), G0, mu_w, p_max, noise) if W_init is None else W_init
    for _ in range(n_iter):
        # Q[b,k,i] = w_i^H A_k w_i
        Q = torch.einsum("bni,bknm,bmi->bki", W.conj(), A, W).real
        denom = Q.sum(-1) + noise                                            # [B,K]
        num = torch.einsum("bnk,bnk->bk", H.conj(), W)                       # h_k^H w_k
        u = num / denom
        e = (1.0 - (num.abs() ** 2) / denom).clamp_min(1e-12)                # e_k (thực, >= 0)
        q = 1.0 / e
        coef = (q * u.abs() ** 2).to(A.dtype)
        SA = torch.einsum("bk,bknm->bnm", coef, A)
        if mu_rel is None:
            mu_it = mu_w
        else:
            trA = torch.diagonal(SA, dim1=-2, dim2=-1).real.sum(-1)
            trG = torch.diagonal(G0, dim1=-2, dim2=-1).real.sum(-1).clamp_min(1e-300)
            mu_it = mu_rel * trA / trG
        Bm = hermitize(SA + mu_it[:, None, None].to(A.dtype) * G0)
        C = H * (q * u)[:, None, :]                                          # c_k = q_k u_k h_k
        D, U = torch.linalg.eigh(Bm)
        Z = herm(U) @ C                                                      # [B,N,K]
        Z2 = (Z.abs() ** 2).sum(-1)
        lam = _bisect_lambda(D, Z2, p_max, bisection_steps)
        inv = 1.0 / (D.clamp_min(0.0) + lam[:, None]).clamp_min(1e-300)
        W = U @ (inv[:, :, None].to(Z.dtype) * Z)
        W = project_power(W, p_max)          # an toàn số học (bisection đã đảm bảo)
    return W


def sinr(Hc: torch.Tensor, W: torch.Tensor, noise: float | torch.Tensor = 1.0) -> torch.Tensor:
    """SINR gamma_k = |h_k^H w_k|^2 / (sum_{i≠k} |h_k^H w_i|^2 + sigma^2)   [Eq. (9)].

    Hc [B,K,N] (hàng = h_k), W [B,N,K] -> [B,K]. noise: scalar hoặc [B,K].
    """
    G = (torch.einsum("bkn,bni->bki", Hc.conj(), W).abs() ** 2)               # |h_k^H w_i|^2
    sig = torch.diagonal(G, dim1=-2, dim2=-1)
    interf = G.sum(-1) - sig
    return sig / (interf + noise)
