"""Chạy B4 BSUM-PDA [Gốc-Mao] (không học, chỉ đánh giá).

    python code/base_line_code/bsum_pda/run.py --seed 0                          # MA (BSUM-PDA)
    python code/base_line_code/bsum_pda/run.py --seed 0 --antenna_mode fpa       # FPA-PDA
    python code/base_line_code/bsum_pda/run.py --experiment mao_repro           # sanity check tái tạo Mao
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

from bsum_pda.policy import BSUMPDAPolicy  # noqa: E402
from evaluation import run_nonlearning_cli  # noqa: E402

if __name__ == "__main__":
    run_nonlearning_cli(lambda cfg, dev: BSUMPDAPolicy(cfg, dev), __doc__,
                        _paths.with_default_config(sys.argv[1:], "bsum_pda"))
