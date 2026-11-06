"""Hàm tiện ích số học cho môi trường (đơn vị, phân bố phức)."""
from __future__ import annotations

import math

import torch


def dbm_to_w(dbm):
    """dBm -> W. Nhận float hoặc tensor."""
    if isinstance(dbm, torch.Tensor):
        return 10.0 ** ((dbm - 30.0) / 10.0)
    return 10.0 ** ((float(dbm) - 30.0) / 10.0)


def db_to_lin(db):
    if isinstance(db, torch.Tensor):
        return 10.0 ** (db / 10.0)
    return 10.0 ** (float(db) / 10.0)


def lin_to_db(x, floor: float = 1e-30):
    if isinstance(x, torch.Tensor):
        return 10.0 * torch.log10(torch.clamp(x, min=floor))
    return 10.0 * math.log10(max(float(x), floor))


def crandn(shape, gen: torch.Generator, device, dtype=torch.complex128) -> torch.Tensor:
    """CN(0, 1): phần thực/ảo ~ N(0, 1/2)."""
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    re = torch.randn(shape, generator=gen, device=device, dtype=real_dtype)
    im = torch.randn(shape, generator=gen, device=device, dtype=real_dtype)
    return torch.complex(re, im) / math.sqrt(2.0)


def rand(shape, gen: torch.Generator, device, dtype=torch.float64) -> torch.Tensor:
    return torch.rand(shape, generator=gen, device=device, dtype=dtype)


def uniform(shape, lo, hi, gen, device, dtype=torch.float64) -> torch.Tensor:
    return lo + (hi - lo) * rand(shape, gen, device, dtype)


def herm(x: torch.Tensor) -> torch.Tensor:
    """Chuyển vị liên hợp 2 chiều cuối."""
    return x.transpose(-1, -2).conj()


def hermitize(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + herm(A))
