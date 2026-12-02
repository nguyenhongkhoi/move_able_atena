"""Classical trigonometric features inspired by the angle encoding and Z/ZZ readout of the VQC."""
from __future__ import annotations

import math

import torch
from torch import nn


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, cfg: dict) -> None:
        super().__init__()
        self.n = int(cfg["n_qubits"])
        self.layers = int(cfg["n_layers"])
        if self.n < 1 or self.layers < 1:
            raise ValueError("Fourier features require positive width and encoding depth")
        self.out_dim = 2 * self.n - 1
        self.enc = nn.Linear(in_dim, 2 * self.n * self.layers)
        nn.init.normal_(self.enc.weight, std=float(cfg["enc_init_scale"]) / math.sqrt(in_dim))
        nn.init.zeros_(self.enc.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Encode two angles per mode at each layer, then add the angles across layers.
        angles = math.pi * self.enc(obs.float()).tanh().unflatten(-1, (self.layers, self.n, 2))
        y, z = angles.sum(dim=-3).unbind(dim=-1)
        local = y.cos() * z.cos()
        pair = (y[..., 1:] - y[..., :-1]).cos() * (z[..., 1:] - z[..., :-1]).cos()
        return torch.cat([local, pair], dim=-1)


class FourierValueNet(nn.Module):
    """Use the same scalar readout as the MONET critics, over local real features."""

    def __init__(self, obs_dim: int, cfg: dict) -> None:
        super().__init__()
        self.features = FourierFeatures(obs_dim, cfg)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.scale * self.features(obs)[..., :self.features.n].mean(-1) + self.bias
