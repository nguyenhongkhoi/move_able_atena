"""CSV logger ghi NỐI TIẾP từng dòng, mã hóa utf-8-sig — CLAUDE.md mục 5.4.

- Mỗi dòng được flush ngay -> không mất dữ liệu nếu dừng giữa chừng.
- Nếu file đã tồn tại (khi --resume) thì đọc lại header và ghi tiếp.
- Khóa mới xuất hiện sau dòng đầu sẽ bị bỏ qua (kèm cảnh báo 1 lần), để giữ
  cột cố định -> mở bằng Excel không lệch cột.
"""
from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path
from typing import Any, Iterable

ENCODING = "utf-8-sig"


def _to_scalar(v: Any) -> Any:
    """Chuyển tensor/numpy về số Python để ghi CSV."""
    try:
        import torch
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu()
            return v.item() if v.numel() == 1 else v.float().mean().item()
    except ImportError:  # pragma: no cover
        pass
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.item() if v.size == 1 else float(v.mean())
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return v
    return v


class CSVLogger:
    """Ghi CSV từng dòng.

    >>> log = CSVLogger(run_dir / "train_log.csv")
    >>> log.write({"episode": 1, "reward": 3.2})
    """

    def __init__(self, path: str | Path, fieldnames: Iterable[str] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames: list[str] | None = list(fieldnames) if fieldnames else None
        self._warned = False
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "r", encoding=ENCODING, newline="") as f:
                header = next(csv.reader(f), None)
            if header:
                self.fieldnames = header

    def write(self, row: dict) -> None:
        row = {k: _to_scalar(v) for k, v in row.items()}
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
        extra = set(row) - set(self.fieldnames)
        if extra and not self._warned:
            warnings.warn(f"{self.path.name}: bỏ qua cột mới {sorted(extra)}")
            self._warned = True
        with open(self.path, "a", encoding=ENCODING, newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)
            f.flush()

    def write_many(self, rows: Iterable[dict]) -> None:
        for r in rows:
            self.write(r)


def read_csv(path: str | Path) -> list[dict]:
    """Đọc CSV (utf-8-sig) thành list dict, tự ép số khi được."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding=ENCODING, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        rr = {}
        for k, v in r.items():
            rr[k] = _maybe_number(v)
        out.append(rr)
    return out


def _maybe_number(v: Any) -> Any:
    if v is None or v == "":
        return v
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except (TypeError, ValueError):
        return v


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    """Ghi đè toàn bộ file CSV (dùng cho bảng tổng hợp: leaderboard, comparison)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", encoding=ENCODING, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _to_scalar(v) for k, v in r.items()})
