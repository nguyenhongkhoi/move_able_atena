"""Cho phép pytest import `envs`, `common`, `agents` (code/Rl_code) và baseline (code/base_line_code)."""
import sys
from pathlib import Path

_RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_RL.parent / "base_line_code"))
sys.path.insert(0, str(_RL))
