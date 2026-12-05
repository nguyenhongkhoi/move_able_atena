"""Chẩn đoán: PGA–WMMSE có bị kẹt ở cực trị cục bộ theo vị trí anten không?

Hai chính sách vị trí chỉ dùng cho chẩn đoán (không phải baseline, không phải Proposed).
Cả hai giữ nguyên phần còn lại của PGA–WMMSE: chấm vị trí bằng R_hat (MMSE + chi trên CSI ước lượng,
`envs.gradient.est_rate_and_grad`), thực thi bằng WMMSE + chi do môi trường tính, deadzone 0.1 Δmax,
a_mu = 0 (mu_ref), margin 0.

- `PGAMultiStart(starts=S)`: mỗi slot leo dốc từ S điểm xuất phát trong đĩa bán kính Δmax quanh vị trí
  hiện tại. Điểm 0 là đúng đích PGA mà môi trường đã tính (`env._tpga`), nên S = 1 trùng PGA–WMMSE.
  Chọn đích có R_hat lớn nhất (cùng mục tiêu với PGA, không thêm chi phí di chuyển).
- `PGAGlobalPlanner`: đầu mỗi block (CSI mới), leo dốc từ `starts` bố trí ngẫu nhiên trên toàn vùng A
  cùng vị trí hiện tại, không giới hạn Δmax. Đích xa chỉ được nhận khi giá trị ước lượng của block
  sau khi trừ thời gian di chuyển cao hơn đích PGA cục bộ. Khi đang đi tới đích xa, mỗi slot tiến
  tối đa Δmax (môi trường chiếu); tới nơi thì quay về PGA cục bộ.

Số ngẫu nhiên dùng generator riêng (seed theo episode), không đụng generator kênh của môi trường,
nên mọi phương pháp vẫn gặp cùng kênh.
"""
from __future__ import annotations

import math

import torch

from envs.gradient import est_rate_and_grad, pga_target
from envs.positions import clip_displacement, pairwise_violations, project_box


def ascend(env, T: torch.Tensor, iters: int, step: float, anchor: torch.Tensor | None) -> torch.Tensor:
    """Leo dốc chuẩn hóa từng anten như `pga_target`; anchor = None thì không giới hạn Δmax."""
    for _ in range(iters):
        _, g = est_rate_and_grad(env, T)
        mag = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
        d = torch.where(mag > 1e-12, g / mag.clamp_min(1e-12), torch.zeros_like(g))
        T = project_box(T + step * d, env.A)
        if anchor is not None:
            T = project_box(clip_displacement(T, anchor, env.dmax), env.A)
    return T.detach()


class _SeededPolicy:
    needs_obs = True

    def __init__(self, seed_offset: int) -> None:
        self.seed_offset = seed_offset
        self.gen = torch.Generator()

    def reset_seed(self, episode_seed: int) -> None:
        self.gen.manual_seed(int(episode_seed) + self.seed_offset)

    def _rand(self, *shape, device) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, dtype=torch.float64).to(device)

    @staticmethod
    def _local_target(env) -> torch.Tensor:
        if env._tpga is None:
            raise RuntimeError("Môi trường chưa tính đích PGA (cần pos_action pga_guided)")
        return env._tpga


class PGAMultiStart(_SeededPolicy):
    def __init__(self, starts: int, seed_offset: int = 7_000_000) -> None:
        super().__init__(seed_offset)
        if starts < 1:
            raise ValueError("starts must be positive")
        self.starts = starts

    @torch.no_grad()
    def act(self, env):
        """Trả về (T_raw, switched): switched = đích được chọn khác đích PGA gốc."""
        T0 = env.T
        best = self._local_target(env)
        best_rate, _ = est_rate_and_grad(env, best)
        switched = torch.zeros(env.B, dtype=torch.bool, device=env.device)
        B, N = T0.shape[:2]
        for _ in range(1, self.starts):
            # điểm đều trong đĩa bán kính Δmax quanh từng anten
            radius = env.dmax * self._rand(B, N, 1, device=T0.device).sqrt()
            angle = 2. * math.pi * self._rand(B, N, 1, device=T0.device)
            start = project_box(T0 + radius * torch.cat([angle.cos(), angle.sin()], -1), env.A)
            cand = ascend(env, start, env.pga_iters, env.pga_step, T0)
            rate, _ = est_rate_and_grad(env, cand)
            better = rate > best_rate
            best = torch.where(better[:, None, None], cand, best)
            best_rate = torch.where(better, rate, best_rate)
            switched |= better
        return env.T + env._deadzone(best - env.T), switched


class PGABudget:
    """PGA–WMMSE với ngân sách tính toán giảm (đường Pareto rate–độ trễ, plan A).

    iters/step: số bước và cỡ bước leo dốc vị trí; hold_slots = k thì chỉ chạy PGA ở k slot đầu
    mỗi block, các slot còn lại giữ vị trí (không tính gradient). Số vòng WMMSE đặt qua
    `beamforming.wmmse_iters` của môi trường. Môi trường phải bật `skip_obs_features` để quan sát
    không tự tính đích PGA, nhờ vậy thời gian đo chỉ gồm phần policy thật sự chạy.
    iters = 10, step = 0.05, hold_slots = None, wmmse_iters = 8 trùng PGA–WMMSE đầy đủ.
    """
    needs_obs = False
    starts = None
    seed_offset = None

    def __init__(self, iters: int, step: float, hold_slots: int | None) -> None:
        if iters < 1 or step <= 0 or (hold_slots is not None and hold_slots < 1):
            raise ValueError("invalid PGA budget")
        self.iters, self.step, self.hold_slots = iters, step, hold_slots

    def reset_seed(self, episode_seed: int) -> None:
        pass

    @torch.no_grad()
    def act(self, env):
        """Trả về (T_raw hoặc None, moved)."""
        move = self.hold_slots is None or (env.t % env.T_b) < self.hold_slots
        moved = torch.full((env.B,), move, dtype=torch.bool, device=env.device)
        if not move:
            return None, moved
        target = pga_target(env, env.T, self.iters, self.step)["T_target"]
        return env.T + env._deadzone(target - env.T), moved


class PGAGlobalPlanner(_SeededPolicy):
    def __init__(self, starts: int = 32, iters: int = 40, seed_offset: int = 9_000_000) -> None:
        super().__init__(seed_offset)
        self.starts, self.iters = starts, iters
        self.goal: torch.Tensor | None = None
        self.active: torch.Tensor | None = None
        self.adopted = 0
        self.decisions = 0

    def reset_seed(self, episode_seed: int) -> None:
        super().reset_seed(episode_seed)
        self.goal = self.active = None

    def _random_layouts(self, env) -> torch.Tensor:
        """Bố trí đều trên [0, A]^2, lấy mẫu lại các bố trí vi phạm d_min (tối đa 50 lần)."""
        B, N = env.B, env.N
        T = env.A * self._rand(B, N, 2, device=env.device)
        for _ in range(50):
            bad = pairwise_violations(T, env.d_min).flatten(1).any(-1)
            if not bad.any():
                break
            fresh = env.A * self._rand(B, N, 2, device=env.device)
            T = torch.where(bad[:, None, None], fresh, T)
        return T

    @torch.no_grad()
    def act(self, env):
        """Trả về (T_raw, traveling): traveling = slot đang đi tới đích xa."""
        local = self._local_target(env)
        if self.goal is None:
            self.goal = env.T.clone()
            self.active = torch.zeros(env.B, dtype=torch.bool, device=env.device)
        if env.t % env.T_b == 0:
            # CSI mới đầu block: tìm đích toàn vùng
            best = ascend(env, env.T, self.iters, env.pga_step, None)
            best_rate, _ = est_rate_and_grad(env, best)
            for _ in range(self.starts):
                cand = ascend(env, self._random_layouts(env), self.iters, env.pga_step, None)
                rate, _ = est_rate_and_grad(env, cand)
                better = rate > best_rate
                best = torch.where(better[:, None, None], cand, best)
                best_rate = torch.where(better, rate, best_rate)
            local_rate, _ = est_rate_and_grad(env, local)
            here_rate, _ = est_rate_and_grad(env, env.T)
            # số slot di chuyển (mỗi slot tối đa Δmax), các slot này mất varsigma_m thời gian
            dist = torch.linalg.vector_norm(best - env.T, dim=-1).amax(-1)
            travel = torch.ceil(dist / env.dmax).clamp(max=env.T_b)
            plan = (env.T_b - travel) * best_rate + travel * (1. - env.varsigma_m) * here_rate
            stay = env.T_b * local_rate
            self.active = plan > stay
            self.goal = torch.where(self.active[:, None, None], best, env.T)
            self.adopted += int(self.active.sum())
            self.decisions += env.B
        target = torch.where(self.active[:, None, None], self.goal, local)
        traveling = self.active.clone()
        # tới nơi (còn trong Δmax) thì slot sau quay về PGA cục bộ
        arrived = torch.linalg.vector_norm(self.goal - env.T, dim=-1).amax(-1) <= env.dmax
        self.active = self.active & ~arrived
        return env.T + env._deadzone(target - env.T), traveling
