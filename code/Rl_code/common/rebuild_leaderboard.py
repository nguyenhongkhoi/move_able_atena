"""Dựng lại results/leaderboard.csv (+ BEST_config*.yaml) từ mọi results/<algo>/<run>/summary.csv.

Dùng sau khi gộp/loại bớt thư mục run (vd chép run từ thư mục code cũ sang, bỏ run lỗi):
    python code/Rl_code/common/rebuild_leaderboard.py [--results results]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.best_tracker import update_leaderboard  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import read_csv  # noqa: E402
from common.paths import resolve_path  # noqa: E402


def main() -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--metric", default="R_bar")
    ap.add_argument("--mode", default="max")
    args = ap.parse_args()
    root = resolve_path(args.results)
    lb = root / "leaderboard.csv"
    if lb.exists():
        lb.replace(root / "leaderboard_old.csv")              # giữ bản cũ để đối chiếu
    n = 0
    for f in sorted(root.glob("*/*/summary.csv")):
        for r in read_csv(f):
            update_leaderboard(root, r, args.metric, args.mode)
            n += 1
    safe_print(f"-> {lb}: {n} run")


if __name__ == "__main__":
    main()
