"""Classical mask head matched to the conditional MPS parameter budget."""

import torch
from torch import nn


def mps_parameter_count(input_dim: int, antennas: int, bond: int) -> int:
    cores = 2 * antennas * bond**2
    return (input_dim + 1) * 24 + 49 * 64 + 66 * cores + 2 * bond


def check_parameter_budget(model, reference_parameters):
    if abs(sum(p.numel() for p in model.parameters()) / reference_parameters - 1) >= .02:
        raise ValueError("MLP and MPS parameter counts differ by at least 2%")


class MPSMatchedMLP(nn.Module):
    def __init__(self, input_dim: int, antennas: int, bond: int = 4):
        super().__init__()
        self.antennas, self.bond = antennas, bond
        angles, context, masks = 24, 48, 1 << antennas
        self.reference_parameters = mps_parameter_count(input_dim, antennas, bond)
        head_budget = self.reference_parameters - (input_dim + 1) * angles
        width = round((head_budget - masks) / (context + 1 + masks))
        self.encoder = nn.Linear(input_dim, angles)
        self.head = nn.Sequential(nn.Linear(context, width), nn.SiLU(), nn.Linear(width, masks))
        check_parameter_budget(self, self.reference_parameters)

    def context_features(self, inputs):
        angles = torch.pi * self.encoder(inputs).tanh()
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def forward(self, inputs):
        return self.head(self.context_features(inputs))


class DirectMatchedMLP(nn.Module):
    """Score masks from normalized observations and gradient directions."""

    def __init__(self, input_dim: int, antennas: int, bond: int = 4):
        super().__init__()
        self.antennas, self.bond = antennas, bond
        context, masks = 48, 1 << antennas
        self.reference_parameters = mps_parameter_count(input_dim, antennas, bond)
        fixed = context + (context + 1) * masks
        width = round((self.reference_parameters - fixed) / (input_dim + context + 1))
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(),
                                     nn.Linear(width, context), nn.SiLU())
        self.head = nn.Linear(context, masks)
        check_parameter_budget(self, self.reference_parameters)

    def context_features(self, inputs):
        return self.encoder(inputs)

    def forward(self, inputs):
        return self.head(self.context_features(inputs))


MATCHED_MLP_CLASSES = {
    "mlp_matched_mps": MPSMatchedMLP,
    "mlp_direct_matched": DirectMatchedMLP,
}
