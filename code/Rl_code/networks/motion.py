"""Shared two-dimensional motion head with local channel and array context."""
from __future__ import annotations

import torch
from torch import nn

from .mlp import mlp


class AntennaMotionMean(nn.Module):
    def __init__(self, obs_dim: int, n: int, k: int, paths: int, width: int) -> None:
        super().__init__()
        self.n = n
        self.links = k + 1
        self.channel_start = 2 * n + 4 * self.links * paths
        self.channel_size = n * self.links
        self.channel_end = self.channel_start + 2 * self.channel_size
        global_dim = obs_dim - 2 * n - 2 * self.channel_size
        if global_dim <= 0 or self.channel_end > obs_dim:
            raise ValueError("Unexpected observation layout for the antenna motion actor")
        self.local = mlp(2 + 2 * self.links, [width], width, out_gain=1.0)
        self.context = mlp(global_dim + width, [width], width, out_gain=1.0)
        self.head = mlp(2 * width, [width], 2, out_gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        prefix = obs.shape[:-1]
        pos = obs[..., :2 * self.n].reshape(*prefix, self.n, 2)
        end_real = self.channel_start + self.channel_size
        real = obs[..., self.channel_start:end_real].reshape(*prefix, self.links, self.n).transpose(-1, -2)
        imag = obs[..., end_real:self.channel_end].reshape(*prefix, self.links, self.n).transpose(-1, -2)
        local = self.local(torch.cat((pos, real, imag), dim=-1))
        global_obs = torch.cat((obs[..., 2 * self.n:self.channel_start], obs[..., self.channel_end:],
                                local.mean(dim=-2)), dim=-1)
        context = self.context(global_obs).unsqueeze(-2).expand_as(local)
        return self.head(torch.cat((local, context), dim=-1)).flatten(start_dim=-2)
