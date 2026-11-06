"""Kiến trúc mạng — 03_model_architecture.md.

[CHƯA RÕ] Không bài nào nêu kiến trúc -> đề xuất: MLP 2 lớp ẩn 256, tanh (PPO) / ReLU (TD3),
khởi tạo orthogonal (gain sqrt(2) lớp ẩn, 0.01 đầu ra actor, 1.0 đầu ra critic).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

_ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


def mlp(in_dim: int, hidden: list[int], out_dim: int, act: str = "tanh",
        out_gain: float = 1.0, ortho: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        if ortho:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
        layers += [lin, _ACT[act]()]
        d = h
    out = nn.Linear(d, out_dim)
    if ortho:
        nn.init.orthogonal_(out.weight, gain=out_gain)
        nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """Actor Gaussian, log-std độc lập state; action = tanh(u), log-prob tính trên u
    (TRƯỚC tanh) [Của tôi, Sec. 5.3]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], act: str = "tanh",
                 log_std_init: float = -0.5, ortho: bool = True) -> None:
        super().__init__()
        self.mean = mlp(obs_dim, hidden, act_dim, act, out_gain=0.01, ortho=ortho)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.mean(obs)
        std = torch.exp(self.log_std.clamp(-5.0, 2.0)).expand_as(mu)
        return torch.distributions.Normal(mu, std)

    @torch.no_grad()
    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean(obs))


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: list[int], act: str = "tanh", ortho: bool = True) -> None:
        super().__init__()
        self.v = mlp(obs_dim, hidden, 1, act, out_gain=1.0, ortho=ortho)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)


class DeterministicActor(nn.Module):
    """Actor tất định cho TD3, đầu ra tanh ∈ [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], act: str = "relu") -> None:
        super().__init__()
        self.net = mlp(obs_dim, hidden, act_dim, act, out_gain=0.01, ortho=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], act: str = "relu") -> None:
        super().__init__()
        self.q = mlp(obs_dim + act_dim, hidden, 1, act, out_gain=1.0, ortho=True)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q(torch.cat([obs, act], dim=-1)).squeeze(-1)
