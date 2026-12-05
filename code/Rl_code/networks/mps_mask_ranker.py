"""Bộ đề xuất mask dạng MPS / Born machine có điều kiện (quantum-inspired tensor network).

Mỗi anten n là một vị trí của chuỗi MPS với bit b_n ∈ {0, 1} (giữ / đi). Biên độ thực
    psi(b_0..b_{N-1} | x) = l^T A_0[b_0](x) A_1[b_1](x) ... A_{N-1}[b_{N-1}](x) r,
xác suất Born p(b | x) = psi^2 / Z với Z = sum_b psi^2 tính chính xác. Điểm của mask m là log p,
trong đó bit n của m (m >> n & 1) là bit của anten n, cùng quy ước với bộ đề xuất Fourier.

Bond dimension D đo mức tương quan giữa các anten: D = 1 là phân bố tích (anten độc lập),
D = 2^{floor(N/2)} biểu diễn được mọi phân bố trên 2^N mask.

Đặc trưng đầu vào: theta = pi tanh(W x + c), f = [sin theta, cos theta] — kỳ vọng <X>, <Z> của
R_Y(theta)|0> trên từng qubit (mã hóa góc, trạng thái tích). Tensor A_n[b](x) = A_n^0[b] + G(f)
sinh từ f qua một lớp ẩn SiLU. Khởi tạo A_n^0[0] = A_n^0[1] = Q_n/sqrt(2) (Q_n trực giao ngẫu nhiên)
và l^T Q_0..Q_{N-1} r = 1 nên p ban đầu đều.
"""

import math

import torch
from torch import nn


class MPSMaskRanker(nn.Module):
    def __init__(self, input_dim: int, antennas: int = 6, bond: int = 4, angles: int = 24, hidden: int = 64):
        super().__init__()
        if bond < 1 or antennas < 1:
            raise ValueError("bond and antennas must be positive")
        self.antennas, self.bond = antennas, bond
        self.encoder = nn.Linear(input_dim, angles)
        self.generator = nn.Sequential(nn.Linear(2 * angles, hidden), nn.SiLU(),
                                       nn.Linear(hidden, antennas * 2 * bond * bond))
        nn.init.normal_(self.generator[-1].weight, std=1e-2 / math.sqrt(hidden))
        nn.init.zeros_(self.generator[-1].bias)
        # A_n[0] = A_n[1] = Q_n / sqrt(2), Q_n trực giao ngẫu nhiên: biên độ không phụ thuộc mask (p đều)
        # nhưng gradient tới mọi phần tử của tensor khác 0 (với biên e_0 chỉ phần tử (0, 0) có gradient).
        Q = torch.linalg.qr(torch.randn(antennas, bond, bond)).Q
        self.base = nn.Parameter((Q / math.sqrt(2.))[:, None].expand(antennas, 2, bond, bond).clone())
        left = torch.randn(bond)
        left = left / left.norm()
        chain = torch.eye(bond)
        for n in range(antennas):
            chain = chain @ Q[n]
        self.left = nn.Parameter(left)
        self.right = nn.Parameter(chain.T @ left)                      # l^T Q_0..Q_{N-1} r = 1

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * self.encoder(inputs).tanh()
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def context_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Ngữ cảnh cho critic riêng của MPS: chính các kỳ vọng <X>, <Z> (48 chiều)."""
        return self.features(inputs)

    def tensors(self, inputs: torch.Tensor) -> torch.Tensor:
        """A_n[b](x): [B, N, 2, D, D]."""
        B, N, D = inputs.shape[0], self.antennas, self.bond
        return self.base + self.generator(self.features(inputs)).view(B, N, 2, D, D)

    def amplitudes(self, inputs: torch.Tensor) -> torch.Tensor:
        """psi cho mọi mask theo thứ tự ID: [B, 2^N]."""
        A = self.tensors(inputs)
        B = A.shape[0]
        v = self.left.expand(B, 1, self.bond)                              # [B, 2^n, D], n vị trí đã co
        for n in range(self.antennas):
            # mask mới m' = m + b 2^n: nối b = 0 rồi b = 1 theo trục mask
            v = torch.cat((v @ A[:, n, 0], v @ A[:, n, 1]), dim=1)
        return v @ self.right                                               # [B, 2^N]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        psi = self.amplitudes(inputs)
        prob = psi.square()
        # log p chuẩn hóa chính xác; eps tương đối tránh log 0 ở biên độ bằng không
        return (prob + 1e-12 * prob.sum(-1, keepdim=True)).log() - prob.sum(-1, keepdim=True).log()
