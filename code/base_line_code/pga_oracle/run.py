"""Chạy B3 PGA-oracle (CSI hoàn hảo, cận tham chiếu; không học).

    python code/base_line_code/pga_oracle/run.py --seed 0 [--set pga.mode=hold]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

from evaluation import run_nonlearning_cli  # noqa: E402
from pga.policy import PGAPolicy  # noqa: E402

if __name__ == "__main__":
    run_nonlearning_cli(lambda cfg, dev: PGAPolicy(cfg, dev, oracle=True), __doc__,
                        _paths.with_default_config(sys.argv[1:], "pga_oracle"))
