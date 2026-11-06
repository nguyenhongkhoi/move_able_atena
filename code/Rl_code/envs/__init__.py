"""Môi trường DUY NHẤT của bài toán MA covert multiuser (dùng chung cho model đề xuất
và mọi baseline — CLAUDE.md mục 3)."""
from .covert_env import CovertMAEnv  # noqa: F401
from .interfaces import INTERFACE_PRESETS, resolve_interface  # noqa: F401
