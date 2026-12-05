"""Mạch lượng tử biến phân (VQC) cho actor / critic PPO — kế hoạch MONET mục 3 (2026-11-30).

Bộ mô phỏng statevector theo batch viết bằng PyTorch (n = 8 qubit -> vector 256 phần tử), autograd
trực tiếp, chạy được trên GPU. Không cần PennyLane (kế hoạch mục 3: "tự viết bộ mô phỏng statevector
theo batch bằng PyTorch"). Kết quả trùng với mô phỏng ma trận đầy đủ (tests/test_vqc.py).

Mạch (qubit i = 1..n, lớp l = 1..L):
    phi_l = pi * tanh(A_l s + c_l) ∈ R^{2n}                                   (mã hóa, data re-uploading)
    U_l   = (prod_i CZ_{i,i+1}) ⊗_i R_Z(theta^z_{l,i}) R_Y(theta^y_{l,i}) R_Z(phi_{l,2i}) R_Y(phi_{l,2i-1})
    |psi(s)> = U_L ... U_1 H^{⊗n} |0>^{⊗n}
Đầu ra: z(s) = [<Z_i>]_{i=1..n} ++ [<Z_i Z_{i+1}>]_{i=1..n-1}  (2n - 1 giá trị trong [-1, 1]).
CZ nối vòng (i, i+1 mod n); với n = 2 chỉ một cặp.

Tùy chọn (network.vqc):
    n_qubits, n_layers          : n, L
    reupload (true)             : false -> chỉ lớp 1 nhận góc mã hóa, các lớp sau chỉ có rotation học được
    shared_encoding (false)     : true -> nén một lần xuống 2n góc rồi dùng lại cho mọi lớp (~3.2k tham số)
    enc_init_scale (0.5)        : độ lệch chuẩn của A_l s lúc khởi tạo (obs đã chuẩn hóa ~N(0,1)),
                                  nhỏ để góc không bão hòa ở ±pi
    theta_init_std (0.01)       : khởi tạo theta gần 0 (chống barren plateau)
    critic_readout ("mean")     : mean -> V = w·mean_i<Z_i> + v (kế hoạch) | linear -> V = u^T z + v
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

VQC_DEFAULTS = {
    "n_qubits": 8,
    "n_layers": 4,
    "reupload": True,
    "shared_encoding": False,
    "enc_init_scale": 0.5,
    "theta_init_std": 0.01,
    "critic_readout": "mean",
}


def vqc_cfg(n_cfg: dict) -> dict:
    out = dict(VQC_DEFAULTS)
    out.update(n_cfg.get("vqc") or {})
    return out


def _bits(n: int) -> torch.Tensor:
    """[2^n, n] bit của từng trạng thái cơ sở; qubit 0 là bit cao nhất (trục 1 của tensor trạng thái)."""
    idx = torch.arange(2 ** n)
    return torch.stack([(idx >> (n - 1 - i)) & 1 for i in range(n)], dim=1)


def _ring_pairs(n: int) -> list[tuple[int, int]]:
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    return [(i, (i + 1) % n) for i in range(n)]


class VQCircuit(nn.Module):
    """s [.., d] -> z [.., 2n-1]. Tham số: lớp mã hóa (A, c) + theta [L, n, 2] (RY, RZ)."""

    def __init__(self, in_dim: int, cfg: dict) -> None:
        super().__init__()
        n, L = int(cfg["n_qubits"]), int(cfg["n_layers"])
        if n < 1 or L < 1:
            raise ValueError("vqc: n_qubits, n_layers phải >= 1")
        self.n, self.L = n, L
        self.reupload = bool(cfg["reupload"])
        self.shared = bool(cfg["shared_encoding"])
        n_enc = 1 if (self.shared or not self.reupload) else L
        self.n_enc = n_enc
        self.enc = nn.Linear(in_dim, 2 * n * n_enc)
        nn.init.normal_(self.enc.weight, std=float(cfg["enc_init_scale"]) / math.sqrt(max(in_dim, 1)))
        nn.init.zeros_(self.enc.bias)
        self.theta = nn.Parameter(float(cfg["theta_init_std"]) * torch.randn(L, n, 2))
        bits = _bits(n).float()                                         # [2^n, n]
        z = 1.0 - 2.0 * bits                                            # giá trị riêng của Z_i
        zz = z[:, :-1] * z[:, 1:] if n > 1 else z[:, :0]                # Z_i Z_{i+1}, i = 0..n-2
        self.register_buffer("obs_sign", torch.cat([z, zz], dim=1))     # [2^n, 2n-1]
        phase = torch.ones(2 ** n)
        for a, b in _ring_pairs(n):
            phase = phase * (1.0 - 2.0 * (bits[:, a] * bits[:, b]))     # CZ: -1 khi cả hai bit = 1
        self.register_buffer("cz_phase", phase)                         # [2^n]

    @property
    def out_dim(self) -> int:
        return 2 * self.n - 1

    @staticmethod
    def _ry(a: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)

    @staticmethod
    def _rz(a: torch.Tensor) -> torch.Tensor:
        e = torch.exp(-0.5j * a.to(torch.complex64))
        zero = torch.zeros_like(e)
        return torch.stack([torch.stack([e, zero], -1), torch.stack([zero, e.conj()], -1)], -2)

    def angles(self, s: torch.Tensor) -> torch.Tensor:
        """Góc mã hóa phi [B, L, n, 2] (…, 0) = RY, (…, 1) = RZ; lớp không mã hóa -> 0."""
        B = s.shape[0]
        phi = math.pi * torch.tanh(self.enc(s)).view(B, self.n_enc, self.n, 2)
        if self.n_enc == self.L:
            return phi
        if self.reupload:                                               # shared: dùng lại cho mọi lớp
            return phi.expand(B, self.L, self.n, 2)
        rest = torch.zeros(B, self.L - 1, self.n, 2, dtype=phi.dtype, device=phi.device)
        return torch.cat([phi, rest], dim=1)

    def _apply_gate(self, psi: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
        batch = psi.shape[0]
        left, right = 2 ** qubit, 2 ** (self.n - 1 - qubit)
        state = psi.view(batch, left, 2, right).transpose(2, 3).reshape(batch, -1, 2)
        state = torch.bmm(state, gate.transpose(-1, -2))
        return state.view(batch, left, right, 2).transpose(2, 3).reshape(batch, 2 ** self.n)

    def basis_probabilities(self, s: torch.Tensor, *, readout_y: torch.Tensor | None = None) -> torch.Tensor:
        """Born probabilities in computational-basis order, preserving batch dimensions."""
        lead = s.shape[:-1]
        s = s.reshape(-1, s.shape[-1]).float()
        B, n = s.shape[0], self.n
        phi = self.angles(s)                                            # [B, L, n, 2]
        th = self.theta.unsqueeze(0).expand(B, -1, -1, -1)              # [B, L, n, 2]
        # cổng một qubit gộp: M = RZ(th_z) RY(th_y) RZ(phi_z) RY(phi_y)   [B, L, n, 2, 2]
        M = self._rz(th[..., 1]) @ self._ry(th[..., 0]) @ self._rz(phi[..., 1]) @ self._ry(phi[..., 0])
        dim = 2 ** n
        psi = torch.full((B, dim), 1.0 / math.sqrt(dim), dtype=torch.complex64, device=s.device)  # H^n|0>
        cz = self.cz_phase.to(torch.complex64)
        for l in range(self.L):
            for q in range(n):
                psi = self._apply_gate(psi, M[:, l, q], q)
            psi = psi * cz
        if readout_y is not None:
            readout_gates = self._ry(readout_y)
            for q in range(n):
                psi = self._apply_gate(psi, readout_gates[q].expand(B, -1, -1), q)
        probs = psi.real ** 2 + psi.imag ** 2                            # [B, 2^n]
        return probs.view(*lead, dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.basis_probabilities(s) @ self.obs_sign


class QuantumGaussianActor(nn.Module):
    """Actor Gaussian: mu(s) = B z(s) + b, log-std độc lập state, a = tanh(u) — cùng giao diện
    GaussianActor (mean_fn, dist, deterministic, set_bias, log_std)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, log_std_init: float = -0.5) -> None:
        super().__init__()
        self.use_mhead = False
        self.circuit = VQCircuit(obs_dim, cfg)
        self.out = nn.Linear(self.circuit.out_dim, act_dim)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def mean_fn(self, obs: torch.Tensor) -> torch.Tensor:
        return self.out(self.circuit(obs))

    def set_bias(self, idx: int, value: float) -> None:
        with torch.no_grad():
            self.out.bias[idx] = float(value)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.mean_fn(obs)
        std = torch.exp(self.log_std.clamp(-5.0, 2.0)).expand_as(mu)
        return torch.distributions.Normal(mu, std)

    @torch.no_grad()
    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_fn(obs))


class QuantumValueNet(nn.Module):
    """Critic VQC. readout mean: V = w · (1/n) sum_i <Z_i> + v (kế hoạch); linear: V = u^T z + v.
    Return đã chuẩn hóa (ppo.value_norm) nên thang [-1, 1] · w đủ dùng."""

    def __init__(self, obs_dim: int, cfg: dict) -> None:
        super().__init__()
        self.circuit = VQCircuit(obs_dim, cfg)
        self.readout = str(cfg["critic_readout"])
        if self.readout == "mean":
            self.w = nn.Parameter(torch.tensor(1.0))
            self.v = nn.Parameter(torch.tensor(0.0))
        elif self.readout == "linear":
            self.lin = nn.Linear(self.circuit.out_dim, 1)
            nn.init.orthogonal_(self.lin.weight, gain=1.0)
            nn.init.zeros_(self.lin.bias)
        else:
            raise ValueError(f"vqc.critic_readout không hợp lệ: {self.readout}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.circuit(obs)
        if self.readout == "mean":
            return self.w * z[..., : self.circuit.n].mean(-1) + self.v
        return self.lin(z).squeeze(-1)
