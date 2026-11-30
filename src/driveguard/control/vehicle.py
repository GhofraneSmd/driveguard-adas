"""Simple longitudinal models used to close the loop in simulation and on the HUD."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

KMH = 1.0 / 3.6


@dataclass(frozen=True)
class RadarTrack:
    """What a forward radar would report about the vehicle ahead."""

    distance_m: float
    lead_speed_mps: float


class LongitudinalVehicle:
    """Point-mass vehicle with a first-order actuator lag."""

    def __init__(self, speed_kmh: float = 0.0, actuator_tau_s: float = 0.3) -> None:
        self.speed = speed_kmh * KMH
        self.position = 0.0
        self.accel = 0.0
        self._tau = actuator_tau_s

    @property
    def speed_kmh(self) -> float:
        return self.speed / KMH

    def step(self, accel_cmd: float, dt: float) -> None:
        if dt <= 0:
            return
        alpha = dt / (self._tau + dt)
        self.accel += alpha * (accel_cmd - self.accel)
        new_speed = max(0.0, self.speed + self.accel * dt)
        self.position += 0.5 * (self.speed + new_speed) * dt
        self.speed = new_speed
        if self.speed == 0.0 and self.accel < 0:
            self.accel = 0.0


class LeadVehicle:
    """Vehicle ahead following a scripted speed profile ``speed_kmh(t)``."""

    def __init__(self, gap_m: float, ego: LongitudinalVehicle, profile: Callable[[float], float]) -> None:
        self.position = ego.position + gap_m
        self._ego = ego
        self._profile = profile
        self.speed = profile(0.0) * KMH

    def step(self, t: float, dt: float) -> None:
        self.speed = max(0.0, self._profile(t) * KMH)
        self.position += self.speed * dt

    def track(self, max_range_m: float = 150.0) -> RadarTrack | None:
        gap = self.position - self._ego.position
        if gap > max_range_m:
            return None
        return RadarTrack(distance_m=gap, lead_speed_mps=self.speed)
