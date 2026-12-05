"""Score the 64 six-antenna masks by measuring a trainable six-qubit circuit."""

import torch
from torch import nn

from networks.vqc import VQCircuit, VQC_DEFAULTS


class VQCMaskRanker(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.circuit = VQCircuit(input_dim, {**VQC_DEFAULTS, "n_qubits": 6, "n_layers": 2})
        self.readout_y = nn.Parameter(torch.linspace(-.15, .15, self.circuit.n))

    def forward(self, inputs):
        # Basis index m and the antenna mask with integer ID m share the same label.
        return (self.circuit.basis_probabilities(inputs, readout_y=self.readout_y) + 1e-8).log()


class VQCFourierContextProposer(nn.Module):
    """Use VQC for the shortlist and the reference Fourier features for the frozen critic."""

    def __init__(self, mask_ranker, fourier_reference):
        super().__init__()
        self.mask_ranker = mask_ranker
        self.fourier_reference = fourier_reference

    def forward(self, inputs):
        return self.mask_ranker(inputs)

    def context_features(self, inputs):
        return self.fourier_reference.context_features(inputs)
