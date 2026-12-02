"""Tạo thư mục run, lưu config.yaml + meta.json — CLAUDE.md mục 5.1.

    run_id = <YYYYmmdd_HHMMSS>_<algo>_seed<k>                (kịch bản default)
    run_id = <YYYYmmdd_HHMMSS>_<algo>_<experiment>_seed<k>   (kịch bản khác, sửa 2026-11-07)
    results/<algo>/<run_id>/{config.yaml, meta.json, train_log.csv, ...}

Sửa 2026-11-07 (v7): code_v6 chạy `run_experiments --parallel 2` khởi động lagppo N4 và N8 trong CÙNG
một giây -> trùng run_id -> hai run ghi chung một thư mục (best_model.pt của N8 bị N4 nạp -> lỗi size
mismatch). Nay run_id có tên kịch bản, và thư mục được tạo ĐỘC QUYỀN (đã tồn tại -> thêm hậu tố _1, _2, ...).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config_manager import save_yaml
from .paths import DEFAULT_RESULTS_DIR, PROJECT_ROOT, resolve_path


def results_root(cfg: dict) -> Path:
    root = (cfg.get("runtime") or {}).get("results_root")
    return resolve_path(root) if root else DEFAULT_RESULTS_DIR


def algo_tag(cfg: dict) -> str:
    """Tên thư mục thuật toán, gồm cả bản MA/FPA, ví dụ 'lagppo_ma', 'hung_td3_fpa'."""
    algo = cfg.get("algo", "algo")
    mode = (cfg.get("env") or {}).get("antenna_mode", "ma")
    tag = cfg.get("algo_tag") or f"{algo}_{mode}"
    return tag


def make_run_id(cfg: dict, now: datetime | None = None) -> str:
    now = now or datetime.now()
    exp = str(cfg.get("experiment") or "default")
    mid = "" if exp == "default" else f"_{exp}"
    if exp.startswith("monet") and "N" in cfg.get("system", {}):
        mid += f"_N{cfg['system']['N']}"
    return f"{now:%Y%m%d_%H%M%S}_{algo_tag(cfg)}{mid}_seed{int(cfg.get('seed', 0))}"


def _make_unique_dir(parent: Path, run_id: str) -> Path:
    """Tạo thư mục run độc quyền: nếu đã có (job song song cùng giây) -> thêm hậu tố _1, _2, ..."""
    parent.mkdir(parents=True, exist_ok=True)
    for k in range(1000):
        path = parent / (run_id if k == 0 else f"{run_id}_{k}")
        try:
            path.mkdir(exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Không tạo được thư mục run duy nhất cho {run_id}")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def collect_meta(cfg: dict, device: str) -> dict:
    import numpy as np
    import torch
    meta = {
        "seed": int(cfg.get("seed", 0)),
        "algo": cfg.get("algo"),
        "algo_tag": algo_tag(cfg),
        "start_time": datetime.now().isoformat(timespec="seconds"),
        "end_time": None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": device,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git_commit(),
        "smoke_test": bool((cfg.get("runtime") or {}).get("is_smoke_test", False)),
    }
    return meta


class RunDir:
    """Quản lý một thư mục run."""

    def __init__(self, cfg: dict, device: str, resume_dir: str | Path | None = None) -> None:
        if resume_dir:
            self.path = resolve_path(resume_dir)
            if self.path.is_file():
                self.path = self.path.parent
            self.run_id = self.path.name
            self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8")) \
                if (self.path / "meta.json").exists() else collect_meta(cfg, device)
            self.meta["resumed_at"] = datetime.now().isoformat(timespec="seconds")
        else:
            self.path = _make_unique_dir(results_root(cfg) / algo_tag(cfg), make_run_id(cfg))
            self.run_id = self.path.name
            self.meta = collect_meta(cfg, device)
        self.cfg = cfg
        save_yaml(cfg, self.path / "config.yaml")
        self.save_meta()

    def save_meta(self) -> None:
        (self.path / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")

    def finish(self, **extra) -> None:
        self.meta["end_time"] = datetime.now().isoformat(timespec="seconds")
        self.meta.update(extra)
        self.save_meta()

    def __truediv__(self, other: str) -> Path:
        return self.path / other
