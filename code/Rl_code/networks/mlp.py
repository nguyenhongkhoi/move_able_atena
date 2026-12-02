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
    (TRƯỚC tanh) [Của tôi, Sec. 5.3].

    F4 (v8, 2026-11-07): `margin_head` (dict) + `cond_idx` = (i_p, i_mu) -> chiều action CUỐI (margin a_m)
    không lấy từ MLP chung mà từ nhánh riêng chỉ nhận (p_n, mu_n):
        u_m = b_m + w_m · mu_n + f_m(p_n, mu_n)
    b_m (= network.margin_bias_init), w_m (= margin_head.mu_slope_init) học được; f_m là MLP nhỏ, đầu ra khởi
    tạo ~0 (gain 0.01). Lý do: run F3 (mạng chung 195 chiều) cho margin ~20 dB cả khi mu_a = 0 — áp lực an toàn
    của các ô mu_a lớn kéo margin mọi mu_a lên. Margin chỉ phụ thuộc mức sai số CSI (mu_a) và công suất.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], act: str = "tanh",
                 log_std_init: float = -0.5, ortho: bool = True,
                 margin_head: dict | None = None, cond_idx: tuple[int, int] | None = None,
                 *, mean_network: nn.Sequential | None = None) -> None:
        super().__init__()
        self.use_mhead = bool(margin_head) and cond_idx is not None
        n_main = act_dim - 1 if self.use_mhead else act_dim
        self.mean = mean_network if mean_network is not None else mlp(
            obs_dim, hidden, n_main, act, out_gain=0.01, ortho=ortho)
        if self.use_mhead:
            self.register_buffer("cond_idx", torch.tensor(list(cond_idx), dtype=torch.long))
            self.m_head = mlp(len(cond_idx), list(margin_head.get("hidden", [32])), 1, act,
                              out_gain=0.01, ortho=ortho)
            self.m_bias = nn.Parameter(torch.tensor(0.0))
            self.m_slope = nn.Parameter(torch.tensor(float(margin_head.get("mu_slope_init", 0.0))))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def mean_fn(self, obs: torch.Tensor) -> torch.Tensor:
        mu = self.mean(obs)
        if not self.use_mhead:
            return mu
        c = obs.index_select(-1, self.cond_idx)                          # [.., 2] = (p_n, mu_n) thô
        u_m = self.m_bias + self.m_slope * c[..., 1:2] + self.m_head(c)
        return torch.cat([mu, u_m], dim=-1)

    def set_bias(self, idx: int, value: float) -> None:
        """Đặt bias đầu ra cho chiều action idx (chiều margin -> b_m của nhánh riêng nếu có)."""
        with torch.no_grad():
            if self.use_mhead and idx == self.log_std.numel() - 1:
                self.m_bias.fill_(float(value))
            else:
                self.mean[-1].bias[idx] = float(value)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.mean_fn(obs)
        std = torch.exp(self.log_std.clamp(-5.0, 2.0)).expand_as(mu)
        return torch.distributions.Normal(mu, std)

    @torch.no_grad()
    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_fn(obs))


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
