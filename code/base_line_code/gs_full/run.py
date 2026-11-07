"""Chạy B7 gs_full — ablation KHÔNG RL (PGA + WMMSE + chi, beta = 1, margin 0, mu_w = mu_ref).

    python code/base_line_code/gs_full/run.py --seed 0
    python code/base_line_code/gs_full/run.py --seed 0 --experiment mu_robust
    python code/base_line_code/gs_full/run.py --seed 0 --smoke_test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

from evaluation import run_nonlearning_cli  # noqa: E402
from gs_full.policy import GSFullPolicy  # noqa: E402

if __name__ == "__main__":
    run_nonlearning_cli(lambda cfg, dev: GSFullPolicy(cfg, dev), __doc__,
                        _paths.with_default_config(sys.argv[1:], "gs_full"))
