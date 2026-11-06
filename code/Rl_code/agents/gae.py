"""Generalized Advantage Estimation   [Của tôi, Eq. (32)] = [Gốc-Hung, Eq. (20)]."""
from __future__ import annotations

import torch


@torch.no_grad()
def compute_gae(rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor,
                dones: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """rewards, values, dones: [T, B]; last_value: [B] = V(s_T) (bị bỏ nếu dones[T-1]).

    dones[t] = 1 nếu episode kết thúc SAU bước t (terminal thật -> không bootstrap).
    Trả về (advantages [T,B], returns [T,B]).
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterm - values[t]           # delta_t
        last = delta + gamma * lam * nonterm * last                          # sum (gamma*omega)^i delta
        adv[t] = last
    return adv, adv + values
