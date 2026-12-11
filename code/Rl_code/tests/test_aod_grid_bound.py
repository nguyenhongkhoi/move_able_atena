"""Cận lưới AoD (robust_aod.aod_grid_max / robust_amp_aod_grid) phải là cận trên hợp lệ và không lỏng hơn Taylor."""
import math

import torch

from envs.robust_aod import K0, aod_grid_max, robust_amp_aod, robust_amp_aod_grid


def _setup(B=16, N=7, K=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    Tc = (torch.rand(B, N, 2, generator=g, dtype=torch.float64) - 0.5) * 4.0
    rho0 = (torch.rand(B, 2, generator=g, dtype=torch.float64) - 0.5) * 1.6
    W = torch.complex(torch.randn(B, N, K, generator=g, dtype=torch.float64),
                      torch.randn(B, N, K, generator=g, dtype=torch.float64))
    eps = torch.full((B,), math.sqrt(2.0) * 0.05, dtype=torch.float64)
    return Tc, rho0, W, eps, g


def _brute_max(W, Tc, rho0, eps, g, samples=20000):
    """Max trên rất nhiều điểm ngẫu nhiên của đĩa (kể cả biên) -> xấp xỉ dưới của max thật."""
    B = W.shape[0]
    r = torch.rand(B, samples, generator=g, dtype=torch.float64).sqrt()
    r[:, : samples // 4] = 1.0
    ang = 2 * math.pi * torch.rand(B, samples, generator=g, dtype=torch.float64)
    delta = eps[:, None, None] * torch.stack((r * ang.cos(), r * ang.sin()), dim=-1)
    phase = K0 * torch.einsum("bnd,bgd->bgn", Tc, rho0[:, None] + delta)
    h = torch.complex(phase.cos(), -phase.sin())
    return torch.linalg.vector_norm(torch.einsum("bnk,bgn->bgk", W.conj(), h), dim=-1).amax(-1)


def test_grid_bound_dominates_true_max():
    Tc, rho0, W, eps, g = _setup()
    for grid in (5, 11, 41):
        bound = aod_grid_max(W, Tc, rho0, eps, grid)
        assert (bound >= _brute_max(W, Tc, rho0, eps, g) - 1e-12).all()


def test_combined_bound_not_looser_than_taylor_and_valid():
    Tc, rho0, W, eps, g = _setup(seed=1)
    B = W.shape[0]
    g0 = torch.complex(torch.randn(B, generator=g, dtype=torch.float64),
                       torch.randn(B, generator=g, dtype=torch.float64))
    phase0 = K0 * torch.einsum("bnd,bd->bn", Tc, rho0)
    a0 = torch.complex(phase0.cos(), phase0.sin())
    F0 = a0[:, None, :]                                     # [B, 1, N]
    h0 = a0.conj() * g0[:, None]                            # h0 = F0^H g0
    g0n = g0.abs()
    eps_g = 0.1 * g0n
    taylor = robust_amp_aod(W, h0, F0, g0n, eps_g, Tc, eps, 1)
    grid = robust_amp_aod_grid(W, h0, F0, g0n, eps_g, Tc, eps, 1, rho0, 41)
    assert (grid <= taylor + 1e-12).all()
    assert (grid >= (g0n + eps_g) * _brute_max(W, Tc, rho0, eps, g) - 1e-12).all()


def test_grid_bound_is_differentiable():
    Tc, rho0, W, eps, _ = _setup(B=4)
    Tc = Tc.clone().requires_grad_(True)
    aod_grid_max(W, Tc, rho0, eps, 11).sum().backward()
    assert torch.isfinite(Tc.grad).all()
