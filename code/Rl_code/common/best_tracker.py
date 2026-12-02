"""Theo dõi cấu hình / checkpoint tốt nhất — CLAUDE.md mục 5.2.

- `BestTracker`: trong lúc train, báo khi metric đánh giá cải thiện -> lưu best_model.pt.
- `update_leaderboard`: sau mỗi run, thêm 1 dòng vào results/leaderboard.csv,
  đánh dấu `is_best` cho run tốt nhất CỦA TỪNG thuật toán (algo_tag), chép
  config tốt nhất ra results/<algo_tag>/BEST_config.yaml và in dòng ★.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from .console import safe_print
from .logger import read_csv, write_csv


class BestTracker:
    def __init__(self, metric: str, mode: str = "max", constraint_key: str | None = None,
                 constraint_max: float | None = None) -> None:
        assert mode in ("max", "min"), mode
        self.metric = metric
        self.mode = mode
        self.constraint_key = constraint_key
        self.constraint_max = constraint_max
        self.best: float | None = None
        self.best_step: int | None = None

    def is_better(self, value: float) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if self.best is None:
            return True
        return value > self.best if self.mode == "max" else value < self.best

    def update(self, metrics: dict, step: int) -> bool:
        """Trả về True nếu metrics mới là tốt nhất (và thỏa ràng buộc nếu có)."""
        if self.constraint_key is not None and self.constraint_max is not None:
            c = metrics.get(self.constraint_key)
            if c is not None and c > self.constraint_max:
                return False
        v = metrics.get(self.metric)
        if self.is_better(v):
            self.best, self.best_step = float(v), int(step)
            return True
        return False

    def state_dict(self) -> dict:
        return {"best": self.best, "best_step": self.best_step}

    def load_state_dict(self, d: dict) -> None:
        self.best, self.best_step = d.get("best"), d.get("best_step")


def update_leaderboard(results_root: Path, row: dict, metric: str, mode: str = "max",
                       run_dir: Path | None = None) -> dict | None:
    """Thêm `row` vào leaderboard, tính lại `is_best` theo từng `algo_tag`.

    `row` phải có: run_id, algo_tag, <metric>. Trả về dòng tốt nhất của algo_tag đó.
    """
    results_root = Path(results_root)
    lb_path = results_root / "leaderboard.csv"
    rows = [r for r in read_csv(lb_path) if r.get("run_id") != row.get("run_id")]
    rows.append(dict(row))

    sign = 1.0 if mode == "max" else -1.0

    def key(r: dict) -> tuple:
        return (r.get("algo_tag"), r.get("experiment") or "default", r.get("N") or None)

    best_by_algo: dict[tuple, dict] = {}
    for r in rows:
        if r.get("is_smoke_test") in (True, "True"):
            continue  # smoke test không bao giờ là best
        v = r.get(metric)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(v):
            continue
        a = key(r)
        if a not in best_by_algo or sign * v > sign * float(best_by_algo[a][metric]):
            best_by_algo[a] = r
    for r in rows:
        r["is_best"] = r is best_by_algo.get(key(r))

    fields = list(dict.fromkeys(["run_id", "algo_tag", "algo", "experiment", "seed", metric, "is_best"]
                                + [k for r in rows for k in r]))
    write_csv(lb_path, rows, fields)

    best = best_by_algo.get(key(row))
    if best is not None:
        algo_dir = results_root / str(best["algo_tag"])
        _, exp, n = key(best)
        src = algo_dir / str(best["run_id"]) / "config.yaml"
        if src.exists():
            suffix = "" if exp == "default" else f"_{exp}"
            if n is not None and (exp.startswith("monet") or n != {"N4": 4, "N8": 8}.get(exp, 6)):
                suffix += f"_N{n}"
            name = f"BEST_config{suffix}.yaml"
            shutil.copyfile(src, algo_dir / name)
        context = exp if n is None else f"{exp}|N={n}"
        safe_print(f"★ BEST CONFIG [{best['algo_tag']}|{context}]: {best['run_id']} | "
                   f"{metric} = {float(best[metric]):.4f}")
    return best
