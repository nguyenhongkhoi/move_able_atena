"""In ra console an toàn trên Windows (ký tự ★ và tiếng Việt khi chuyển hướng ra file)."""
from __future__ import annotations

import sys


def setup_utf8_stdout() -> None:
    """Ép stdout/stderr dùng UTF-8; ký tự không mã hóa được sẽ bị thay thế thay vì gây lỗi."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def safe_print(*args, **kwargs) -> None:
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        text = " ".join(str(a) for a in args)
        print(text.encode("ascii", "replace").decode("ascii"), **kwargs)
