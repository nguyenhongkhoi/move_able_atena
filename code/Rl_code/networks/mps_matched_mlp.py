"""Classical mask head matched to the conditional MPS parameter budget."""

import torch
from torch import nn


class MPSMatchedMLP(nn.Module):
    def __init__(self, input_dim: int, antennas: int, bond: int = 4):
        super().__init__()
        self.antennas, self.bond = antennas, bond
        angles, context, mps_hidden = 24, 48, 64
        masks, cores = 1 << antennas, 2 * antennas * bond**2
        head_budget = (context + 1) * mps_hidden + (mps_hidden + 2) * cores + 2 * bond
        width = round((head_budget - masks) / (context + 1 + masks))
        self.encoder = nn.Linear(input_dim, angles)
        self.head = nn.Sequential(nn.Linear(context, width), nn.SiLU(), nn.Linear(width, masks))
        self.reference_parameters = (input_dim + 1) * angles + head_budget
        if abs(sum(p.numel() for p in self.parameters()) / self.reference_parameters - 1) >= .02:
            raise ValueError("MLP and MPS parameter counts differ by at least 2%")

    def context_features(self, inputs):
        angles = torch.pi * self.encoder(inputs).tanh()
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def forward(self, inputs):
        return self.head(self.context_features(inputs))
