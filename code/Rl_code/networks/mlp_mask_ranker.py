"""Classical encoder with the same output width and head as the Fourier proposer."""

import torch
from torch import nn


class MLPMaskRanker(nn.Module):
    def __init__(self, input_dim, antennas=6):
        super().__init__()
        width = max(1, round((24 * (input_dim + 1) - 72) / (input_dim + 73)))
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, 72))
        self.head = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 1 << antennas))

    def context_features(self, inputs):
        return self.encoder(inputs)

    def forward(self, inputs):
        return self.head(self.context_features(inputs))


def load_mlp_proposer(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = MLPMaskRanker(saved["input_dim"], saved.get("antennas", 6))
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False)
