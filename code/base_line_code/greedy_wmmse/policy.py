"""Greedy–WMMSE: tìm vị trí anten bằng tìm kiếm tham lam theo tọa độ, không học, không gradient.

Phỏng theo baseline greedy của bài QIMARL (mỗi UAV thử dịch 4 hướng ±step, giữ hướng tốt nhất, lặp lại).
Ở bài MONET, mỗi "tác tử" là một anten trong vùng di chuyển của AP:

- Mục tiêu chấm điểm: R_hat(T) giống hệt PGA–WMMSE (MMSE + co chi robust trên CSI ước lượng,
  `envs.gradient.est_rate_and_grad` nhưng không tính gradient). Không thêm chi phí di chuyển, như PGA.
- Mỗi slot xuất phát từ T0 = vị trí hiện tại. Mỗi vòng quét lần lượt từng anten n, thử 4 hướng
  (±s theo x, ±s theo y); ứng viên chiếu vào vùng [0, A]^2 và đĩa ||t_n - t_n^0|| <= Δmax; bỏ ứng
  viên vi phạm khoảng cách tối thiểu d_min. Nhận hướng có R_hat lớn nhất nếu lớn hơn hiện tại.
- Cỡ bước bắt đầu s = Δmax / 2 (QIMARL dùng nửa bước di chuyển), giảm một nửa sau vòng quét không
  cải thiện; tối đa `sweeps` vòng. Số lần chấm mỗi slot <= 1 + 4 N sweeps.
- Thực thi: deadzone 0,1 Δmax rồi môi trường chạy WMMSE + chi như PGA–WMMSE (greedy_wmmse),
  hoặc chỉ MMSE robust (phạt Gamma0) + chi, không WMMSE (greedy_mmse),
  hoặc MRT + chi, không thiết kế beam né warden (greedy_mrt); chấm điểm dùng cùng beam.
Chỉ khác PGA–WMMSE ở cách tìm đích vị trí (tìm kiếm theo tọa độ thay vì leo dốc gradient).
"""
from __future__ import annotations

import torch

from envs.beamforming import mmse_precoder, scale_to_power, sinr
from envs.positions import clip_displacement, pairwise_violations, project_box


@torch.no_grad()
def estimated_rate(env, T: torch.Tensor) -> torch.Tensor:
    """R_hat [B] tại vị trí T, cùng công thức với `est_rate_and_grad` (bỏ phần gradient)."""
    est = env.est_model(T, normalize_users=True)
    if env.itf["bf_mode"] == "mrt":
        # greedy_mrt: cham diem bang dung beam khi thuc thi (MRT + co chi)
        W0 = scale_to_power(est["H"].clone(), env.p_max)
    else:
        a0 = torch.zeros(env.B, dtype=torch.float64, device=env.device)
        W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], env.mu_mmse(est, a0), env.p_max)
    W, _ = env.chi_rescale(W0, est, torch.full_like(env.p_max, env.p_th))
    return torch.log2(1.0 + sinr(est["Hc"], W)).sum(-1)


class GreedyWMMSEPolicy:
    needs_obs = False
    starts = None
    seed_offset = None

    def __init__(self, sweeps: int = 5, step_frac: float = .5) -> None:
        if sweeps < 1 or not 0 < step_frac <= 1:
            raise ValueError("invalid greedy budget")
        self.sweeps, self.step_frac = sweeps, step_frac
        self.iters, self.step = sweeps, step_frac   # ghi vào config chẩn đoán
        self.evaluations = 0

    def reset_seed(self, episode_seed: int) -> None:
        pass

    @torch.no_grad()
    def act(self, env):
        """Trả về (T_raw, moved)."""
        T0 = env.T
        best = T0.clone()
        best_rate = estimated_rate(env, best)
        self.evaluations += 1
        step = torch.full((env.B,), self.step_frac * env.dmax, dtype=T0.dtype, device=T0.device)
        directions = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], dtype=T0.dtype, device=T0.device)
        for _ in range(self.sweeps):
            improved = torch.zeros(env.B, dtype=torch.bool, device=T0.device)
            for n in range(env.N):
                # 4 ứng viên của anten n, chấm từng cái (mỗi lần cả batch B)
                trial_best, trial_rate = best, best_rate
                for d in directions:
                    cand = best.clone()
                    cand[:, n] = cand[:, n] + step[:, None] * d
                    cand = project_box(clip_displacement(project_box(cand, env.A), T0, env.dmax), env.A)
                    ok = ~pairwise_violations(cand, env.d_min).flatten(1).any(-1)
                    rate = estimated_rate(env, cand)
                    self.evaluations += 1
                    better = ok & (rate > trial_rate)
                    trial_best = torch.where(better[:, None, None], cand, trial_best)
                    trial_rate = torch.where(better, rate, trial_rate)
                improved |= trial_rate > best_rate
                best, best_rate = trial_best, trial_rate
            # vòng quét không cải thiện: giảm nửa cỡ bước (tìm mịn hơn)
            step = torch.where(improved, step, .5 * step)
        moved = torch.linalg.vector_norm(best - T0, dim=-1).amax(-1) > 0
        return env.T + env._deadzone(best - env.T), moved
