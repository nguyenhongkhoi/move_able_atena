"""Chạy B1 FPA-WMMSE (không học, chỉ đánh giá).

    python code/base_line_code/fpa_wmmse/run.py --seed 0 [--experiment N8] [--smoke_test]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

from evaluation import run_nonlearning_cli  # noqa: E402
from fpa_wmmse.policy import FPAWMMSEPolicy  # noqa: E402

if __name__ == "__main__":
    run_nonlearning_cli(lambda cfg, dev: FPAWMMSEPolicy(cfg, dev), __doc__,
                        _paths.with_default_config(sys.argv[1:], "fpa_wmmse"))
