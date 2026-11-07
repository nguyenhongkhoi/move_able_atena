"""Chạy toàn bộ baseline (gọi lại code/Rl_code/run_experiments.py với --only baseline).

    python code/base_line_code/run_all_baselines.py [--smoke_test] [--parallel 3] [--dry_run] [--seeds 0 1 2]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINES = "fpa_wmmse,pga,pga_hold,pga_oracle,gs_full,bsum_pda,hung_ppo,hung_td3"

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--only" not in argv:
        argv = ["--only", BASELINES, *argv]
    sys.exit(subprocess.call([sys.executable, str(ROOT / "code" / "Rl_code" / "run_experiments.py"), *argv],
                             cwd=ROOT))
