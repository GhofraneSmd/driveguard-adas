from __future__ import annotations

from collections.abc import Callable

import pytest

from driveguard.config import AppConfig
from driveguard.monitoring.fatigue import DriverState, FatigueMonitor
from driveguard.perception.metrics import FrameFeatures

FPS = 30.0


def open_eyes(ear: float = 0.30) -> FrameFeatures:
    return FrameFeatures(face_present=True, ear=ear, mar=0.05)


def closed_eyes() -> FrameFeatures:
    return FrameFeatures(face_present=True, ear=0.05, mar=0.05)


class Driver:
    """Feeds a FatigueMonitor with features at a fixed frame rate."""

    def __init__(self, monitor: FatigueMonitor) -> None:
        self.monitor = monitor
        self.t = 0.0
        self.history: list[DriverState] = []

    def feed(self, seconds: float, features: FrameFeatures | Callable[[float], FrameFeatures]) -> DriverState:
        n = int(round(seconds * FPS))
        state = None
        for _ in range(n):
            f = features(self.t) if callable(features) else features
            state = self.monitor.update(f, self.t)
            self.history.append(state)
            self.t += 1.0 / FPS
        assert state is not None
        return state

    def events(self) -> list[str]:
        return [e for s in self.history for e in s.events]


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


@pytest.fixture
def driver(config: AppConfig) -> Driver:
    d = Driver(FatigueMonitor(config.fatigue, config.calibration))
    d.feed(6.0, open_eyes())  # complete calibration
    return d
