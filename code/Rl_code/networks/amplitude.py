"""Mã hóa biên độ, mạch biến phân và phép đo ZZ theo vòng cho actor hybrid."""
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn

from .vqc import VQCircuit, _bits, _ring_pairs


def _encode(encoder: nn.Linear, obs: torch.Tensor) -> torch.Tensor:
    amplitudes = torch.tanh(encoder(obs))
    norm = torch.linalg.vector_norm(amplitudes, dim=-1, keepdim=True)
    eps = torch.finfo(amplitudes.dtype).eps
    basis_zero = torch.zeros_like(amplitudes)
    basis_zero[..., 0] = 1
    return torch.where(norm > eps, amplitudes / norm.clamp_min(eps), basis_zero)


class FrozenAmplitudeFeatures(nn.Module):
    """Cùng đặc trưng ZZ, tính bằng dạng toàn phương thực khi mạch đã cố định."""

    def __init__(self, encoder: nn.Linear, observables: torch.Tensor) -> None:
        super().__init__()
        self.enc = deepcopy(encoder).requires_grad_(False)
        self.register_buffer("observables", observables)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        amplitudes = _encode(self.enc, obs)
        return torch.einsum("...i,kij,...j->...k", amplitudes, self.observables, amplitudes)


class AmplitudeFeatures(nn.Module):
    """Mạch biên độ thực kiểu QIMARL, với gradient qua PyTorch."""

    def __init__(self, obs_dim: int, n_qubits: int, n_layers: int) -> None:
        super().__init__()
        if n_qubits < 2 or n_layers < 1:
            raise ValueError("amplitude: n_qubits >= 2 và n_layers >= 1")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dimension = 2 ** n_qubits
        self.pairs = _ring_pairs(n_qubits)
        self.out_dim = len(self.pairs)
        self.enc = nn.Linear(obs_dim, self.dimension)
        nn.init.zeros_(self.enc.bias)
        self.local_angles = nn.Parameter(0.01 * torch.randn(15))
        self.strong_angles = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits, 3))

        bits = _bits(n_qubits)
        signs = 1.0 - 2.0 * bits
        zz = torch.stack([signs[:, first] * signs[:, second] for first, second in self.pairs], dim=1)
        indices = torch.arange(self.dimension)
        shifts = torch.arange(n_qubits - 1, -1, -1)
        cnot = indices ^ (bits.T[:, None, :] << shifts[None, :, None])
        self.register_buffer("zz", zz, persistent=False)
        self.register_buffer("cnot", cnot, persistent=False)

    @staticmethod
    def _rotation(angles: torch.Tensor) -> torch.Tensor:
        first, middle, last = angles.unbind(dim=-1)
        return VQCircuit._rz(last) @ VQCircuit._ry(middle) @ VQCircuit._rz(first)

    def _rotate(self, rows: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
        # Qubit 0 là bit cao nhất. Mỗi hàng biểu diễn một ket chuyển vị.
        view = rows.reshape(-1, 2 ** qubit, 2, 2 ** (self.n_qubits - 1 - qubit))
        rotated = view.transpose(-2, -1) @ gate.transpose(-2, -1)
        return rotated.transpose(-2, -1).reshape(rows.shape)

    def unitary(self) -> torch.Tensor:
        rows = torch.eye(self.dimension, dtype=torch.complex64, device=self.local_angles.device)
        # Eq. (46): bốn cổng U3, hai CNOT và ba góc xoay trung gian.
        angles = self.local_angles
        local = self._rotation(angles[:12].reshape(4, 3).flip(-1))
        ry_first = VQCircuit._ry(angles[12])
        rz_middle = VQCircuit._rz(angles[13])
        ry_last = VQCircuit._ry(angles[14])
        for first, second in self.pairs:
            rows = self._rotate(rows, local[3], second)
            rows = self._rotate(rows, local[2], first)
            rows = self._rotate(rows, ry_last, first)
            rows = rows.index_select(1, self.cnot[second, first])
            rows = self._rotate(rows, rz_middle, second)
            rows = self._rotate(rows, ry_first, first)
            rows = rows.index_select(1, self.cnot[first, second])
            rows = self._rotate(rows, local[1], second)
            rows = self._rotate(rows, local[0], first)

        rotations = self._rotation(self.strong_angles)
        for layer in range(self.n_layers):
            step = layer % (self.n_qubits - 1) + 1
            for qubit in range(self.n_qubits):
                rows = self._rotate(rows, rotations[layer, qubit], qubit)
            for qubit in range(self.n_qubits):
                target = (qubit + step) % self.n_qubits
                rows = rows.index_select(1, self.cnot[qubit, target])
        return rows.transpose(-2, -1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        unitary = self.unitary()
        amplitudes = _encode(self.enc, obs)
        state = amplitudes.to(unitary.dtype) @ unitary.transpose(-2, -1)
        probabilities = state.real.square() + state.imag.square()
        return probabilities @ self.zz

    @torch.no_grad()
    def freeze(self) -> FrozenAmplitudeFeatures:
        unitary = self.unitary()
        observables = unitary.mH @ (self.zz.T.unsqueeze(-1) * unitary)
        return FrozenAmplitudeFeatures(self.enc, observables.real.contiguous())
