"""Cố định seed cho random, numpy, torch (và CUDA nếu có) — CLAUDE.md mục 6."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Cố định mọi nguồn ngẫu nhiên toàn cục.

    Lưu ý: môi trường dùng `torch.Generator` riêng (xem envs/covert_env.py) để
    realization kênh KHÔNG phụ thuộc vào thuật toán (common random numbers).
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # phiên bản torch cũ
            pass


def resolve_device(device: str = "auto") -> torch.device:
    """'auto' -> cuda nếu có, ngược lại cpu (máy chạy có thể khác máy viết code)."""
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
