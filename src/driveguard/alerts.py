"""Audible driver alerts, escalating with the alert level and never blocking the video loop."""

from __future__ import annotations

import sys
import threading

from driveguard.config import AlertConfig
from driveguard.monitoring.fatigue import AlertLevel

# (frequency Hz, duration ms) beeps per level
_PATTERNS: dict[AlertLevel, list[tuple[int, int]]] = {
    AlertLevel.WARNING: [(880, 150)],
    AlertLevel.DROWSY: [(1000, 200), (1000, 200)],
    AlertLevel.CRITICAL: [(1400, 250), (1400, 250), (1400, 250)],
}


def _play(pattern: list[tuple[int, int]]) -> None:
    try:
        import winsound

        for freq, ms in pattern:
            winsound.Beep(freq, ms)
    except (ImportError, RuntimeError):
        sys.stdout.write("\a" * len(pattern))
        sys.stdout.flush()


class AlertManager:
    def __init__(self, config: AlertConfig) -> None:
        self._cfg = config
        self._last_level = AlertLevel.NORMAL
        self._last_beep = float("-inf")
        self._busy = threading.Event()

    def update(self, level: AlertLevel, t: float) -> None:
        escalated = level > self._last_level
        self._last_level = level
        if not self._cfg.audio or level == AlertLevel.NORMAL:
            return
        repeat = self._cfg.repeat_s.get(level.name, 2.0)
        if not escalated and t - self._last_beep < repeat:
            return
        if self._busy.is_set():
            return
        self._last_beep = t
        self._busy.set()

        def worker() -> None:
            try:
                _play(_PATTERNS[level])
            finally:
                self._busy.clear()

        threading.Thread(target=worker, daemon=True).start()
