"""Chuẩn hóa observation bằng running mean/std (cập nhật song song kiểu Welford/Chan). [Đề xuất]"""
from __future__ import annotations

import torch


class RunningMeanStd:
    def __init__(self, shape: int, device, clip: float = 10.0, eps: float = 1e-8) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = eps
        self.clip = clip
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).to(torch.float64)
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        # cột hằng số (std ~ 0, ví dụ mu_a = 0) -> chuẩn hóa về 0, không phóng đại nhiễu số
        y = torch.where(std > 1e-6, (x.to(torch.float64) - self.mean) / std, torch.zeros_like(self.mean))
        return y.clamp(-self.clip, self.clip).to(torch.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "var": self.var.cpu(), "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean = d["mean"].to(self.mean.device)
        self.var = d["var"].to(self.var.device)
        self.count = d["count"]
