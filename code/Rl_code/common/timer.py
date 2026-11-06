"""Đo thời gian chạy — CLAUDE.md mục 5.3."""
from __future__ import annotations

import time


def fmt_hms(seconds: float) -> str:
    """Định dạng hh:mm:ss."""
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class Timer:
    """Đồng hồ bấm giờ đơn giản, dùng được như context manager.

    >>> t = Timer().start(); ...; t.elapsed
    """

    def __init__(self) -> None:
        self._t0: float | None = None
        self._acc: float = 0.0

    def start(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def stop(self) -> float:
        if self._t0 is not None:
            self._acc += time.perf_counter() - self._t0
            self._t0 = None
        return self._acc

    @property
    def elapsed(self) -> float:
        extra = (time.perf_counter() - self._t0) if self._t0 is not None else 0.0
        return self._acc + extra

    def __enter__(self) -> "Timer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


class InferenceTimer:
    """Cộng dồn thời gian ra quyết định (ms / bước) để báo `inference_time_ms`."""

    def __init__(self) -> None:
        self.total_s = 0.0
        self.n_steps = 0

    def add(self, seconds: float, n_steps: int = 1) -> None:
        self.total_s += seconds
        self.n_steps += n_steps

    @property
    def ms_per_step(self) -> float:
        return 1000.0 * self.total_s / max(1, self.n_steps)
