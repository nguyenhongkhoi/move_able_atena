"""Đường dẫn chuẩn của dự án (dùng pathlib, không hard-code đường dẫn tuyệt đối).

Cấu trúc:  <root>/code/Rl_code/common/paths.py  ->  parents[3] = <root>
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
RL_CODE_DIR: Path = PROJECT_ROOT / "code" / "Rl_code"
BASELINE_DIR: Path = PROJECT_ROOT / "code" / "base_line_code"
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "results"
DEFAULT_CONFIG: Path = RL_CODE_DIR / "configs" / "default.yaml"


def ensure_rl_code_on_path() -> None:
    """Thêm code/Rl_code vào sys.path để `import envs`, `import common` chạy được
    từ bất kỳ script nào (kể cả baseline trong code/base_line_code/)."""
    p = str(RL_CODE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def resolve_path(p: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Đường dẫn tương đối được hiểu theo thư mục gốc dự án."""
    p = Path(p)
    return p if p.is_absolute() else (base / p)
