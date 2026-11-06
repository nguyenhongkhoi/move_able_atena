"""Vị trí anten: lưới FPA, chiếu vào vùng, giới hạn dịch chuyển, repair khoảng cách.

Nguồn [Của tôi, Sec. 5.2]:
- t_n^t = Proj_M(t_n^{t-1} + d_n^t), ||d_n^t|| <= Delta_max
- Repair tối đa I_rep vòng: cặp gần hơn d_min được đẩy ra dọc đường nối, mỗi anten một nửa
  phần thiếu hụt; chiếu lại vào M; kiểm Delta_max. Còn vi phạm -> các anten liên quan trở về
  vị trí cũ, bị phạt rho_rep * (tỉ lệ anten bị trả về).
- [Đề xuất] Bước "kiểm Delta_max" được làm bằng cách CHIẾU dịch chuyển về quả cầu Delta_max
  (thay vì loại bỏ) để giảm số anten bị trả về; vẫn đảm bảo ||d|| <= Delta_max.

Mọi độ dài theo đơn vị bước sóng lambda. T: [B, N, 2].
"""
from __future__ import annotations

import math

import torch


def fpa_grid(N: int, A: float, spacing: float = 0.5, device=None, dtype=torch.float64) -> torch.Tensor:
    """Lưới chữ nhật r x c (r = floor(sqrt N)), bước `spacing`, đặt ở tâm vùng [0,A]^2.

    [CHƯA RÕ] bố trí FPA không được nêu ở bài nào -> đề xuất (06_baselines.md, B1).
    Trả về [N, 2].
    """
    r = max(1, int(math.floor(math.sqrt(N))))
    c = int(math.ceil(N / r))
    pts = [(j * spacing, i * spacing) for i in range(r) for j in range(c)][:N]
    P = torch.tensor(pts, dtype=dtype, device=device)
    P = P - P.mean(0, keepdim=True) + A / 2.0
    if (P < 0).any() or (P > A).any():
        raise ValueError(f"Lưới FPA N={N}, bước {spacing} không vừa vùng A={A}")
    return P


def project_box(T: torch.Tensor, A: float) -> torch.Tensor:
    return T.clamp(0.0, A)


def clip_displacement(T_new: torch.Tensor, T_prev: torch.Tensor, dmax: float) -> torch.Tensor:
    """Chiếu từng anten về quả cầu ||t - t_prev|| <= dmax."""
    d = T_new - T_prev
    n = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    scale = torch.clamp(dmax / n.clamp_min(1e-300), max=1.0)
    return T_prev + d * scale


def pairwise_violations(T: torch.Tensor, d_min: float, tol: float = 1e-9) -> torch.Tensor:
    """Ma trận bool [B,N,N]: cặp (n, n') (n ≠ n') có khoảng cách < d_min."""
    D = torch.cdist(T, T, compute_mode="donot_use_mm_for_euclid_dist")
    N = T.shape[1]
    eye = torch.eye(N, dtype=torch.bool, device=T.device)[None]
    return (D < d_min - tol) & ~eye


def min_pair_distance(T: torch.Tensor) -> torch.Tensor:
    D = torch.cdist(T, T, compute_mode="donot_use_mm_for_euclid_dist")
    N = T.shape[1]
    D = D + torch.eye(N, dtype=D.dtype, device=D.device)[None] * 1e9
    return D.amin(dim=(-1, -2))


def move_and_repair(T_prev: torch.Tensor, T_raw: torch.Tensor, A: float, d_min: float,
                    dmax: float, I_rep: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Áp dịch chuyển + repair. Trả về (T_new [B,N,2], rep_frac [B]).

    Đảm bảo đầu ra: T_new ∈ [0,A]^2, ||t_new - t_prev|| <= dmax, mọi cặp >= d_min
    (với điều kiện T_prev đã khả thi).
    """
    T = clip_displacement(project_box(T_raw, A), T_prev, dmax)
    T = project_box(T, A)
    B, N, _ = T.shape
    for _ in range(I_rep):
        viol = pairwise_violations(T, d_min)
        if not viol.any():
            break
        diff = T[:, :, None, :] - T[:, None, :, :]                      # t_n - t_n'
        dist = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
        # hướng đẩy; nếu trùng điểm -> hướng cố định theo chỉ số (tránh chia 0)
        fallback = torch.tensor([1.0, 0.0], dtype=T.dtype, device=T.device)
        sign = torch.sign(torch.arange(N, device=T.device)[:, None] - torch.arange(N, device=T.device)[None, :]).to(T.dtype)
        unit = torch.where(dist > 1e-12, diff / dist.clamp_min(1e-12), fallback * sign[None, :, :, None])
        deficit = (d_min - dist).clamp_min(0.0) * viol[..., None].to(T.dtype)
        push = (0.5 * deficit * unit).sum(dim=2)                        # mỗi anten dịch 1/2 thiếu hụt
        T = project_box(T + push, A)
        T = project_box(clip_displacement(T, T_prev, dmax), A)
    # còn vi phạm -> trả các anten liên quan về vị trí cũ (lặp đến khi khả thi, tối đa N lần)
    reverted = torch.zeros(B, N, dtype=torch.bool, device=T.device)
    for _ in range(N + 1):
        viol = pairwise_violations(T, d_min)
        bad = viol.any(-1)
        if not bad.any():
            break
        reverted = reverted | bad
        T = torch.where(bad[..., None], T_prev, T)
    rep_frac = reverted.to(T.dtype).mean(-1)
    return T, rep_frac
