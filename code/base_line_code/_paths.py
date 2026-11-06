"""Thêm code/Rl_code (môi trường + common dùng chung) và code/base_line_code vào sys.path.

Baseline IMPORT môi trường và common từ code/Rl_code — không copy (CLAUDE.md mục 4).
"""
import sys
from pathlib import Path

BL_DIR = Path(__file__).resolve().parent
ROOT = BL_DIR.parents[1]
RL_DIR = ROOT / "code" / "Rl_code"
CONFIG_DIR = BL_DIR / "configs"
for _p in (str(BL_DIR), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def with_default_config(argv: list[str], name: str) -> list[str]:
    """Nếu người dùng không truyền --config/--resume thì dùng configs/<name>.yaml."""
    if "--config" in argv or any(a.startswith("--config=") for a in argv) or "--resume" in argv:
        return argv
    return ["--config", str(CONFIG_DIR / f"{name}.yaml"), *argv]
