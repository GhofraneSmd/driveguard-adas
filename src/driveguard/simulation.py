"""Closed-loop, camera-free simulation of a drive that ends in a micro-sleep.

A synthetic driver produces the same per-frame features the camera pipeline
would (EAR, MAR, head pitch). They flow through the real fatigue monitor, ACC
and vehicle model, so the whole stack can be demonstrated, plotted and tested
deterministically on any machine.

Scenario (default 150 s)
------------------------
* 0-20 s    alert driver, normal short blinks
* 20-50 s   early fatigue: longer, more frequent blinks, two yawns
* 50-70 s   drowsy: slow eye closures, head nods, another yawn
* 70-76 s   6 s micro-sleep -> CRITICAL -> Minimal Risk Maneuver (controlled stop)
* 76 s +    driver is awake again; acknowledges at 140 s once recovered
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from driveguard.config import AppConfig
from driveguard.control.acc import AdaptiveCruiseController
from driveguard.control.vehicle import LeadVehicle, LongitudinalVehicle
from driveguard.monitoring.fatigue import FatigueMonitor
from driveguard.perception.metrics import FrameFeatures


@dataclass(frozen=True)
class _Episode:
    start: float
    duration: float
    kind: str  # "eyes" | "yawn" | "nod"

    def active(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration


class SyntheticDriver:
    OPEN_EAR = 0.30
    CLOSED_EAR = 0.08

    def __init__(self, seed: int = 7, duration_s: float = 150.0) -> None:
        rng = random.Random(seed)
        self._rng = random.Random(seed + 1)
        eps: list[_Episode] = []

        def blinks(start: float, end: float, gap: tuple[float, float], dur: tuple[float, float]) -> None:
            t = start + rng.uniform(*gap)
            while t < end:
                eps.append(_Episode(t, rng.uniform(*dur), "eyes"))
                t += rng.uniform(*gap)

        blinks(0, 20, (3.0, 5.0), (0.12, 0.18))
        blinks(20, 50, (2.0, 3.5), (0.25, 0.40))
        blinks(50, 70, (1.5, 2.5), (0.45, 0.90))  # slow, heavy-lidded blinks
        eps.append(_Episode(70.0, 6.0, "eyes"))  # micro-sleep
        blinks(77, duration_s, (3.0, 5.0), (0.12, 0.18))
        eps += [_Episode(s, 3.0, "yawn") for s in (26.0, 41.0, 58.0)]
        eps.append(_Episode(62.0, 1.6, "nod"))
        eps.append(_Episode(71.0, 5.0, "nod"))
        self._episodes = eps
        self.ack_times = (140.0,)

    def features(self, t: float) -> FrameFeatures:
        active = {e.kind for e in self._episodes if e.active(t)}
        noise = self._rng.gauss
        ear = (self.CLOSED_EAR if "eyes" in active else self.OPEN_EAR) + noise(0, 0.008)
        mar = (0.85 if "yawn" in active else 0.05) + noise(0, 0.01)
        pitch = (28.0 if "nod" in active else 0.0) + noise(0, 1.0)
        yaw = noise(0, 2.0)
        return FrameFeatures(face_present=True, ear=ear, mar=mar, pitch_deg=pitch, yaw_deg=yaw)


@dataclass(frozen=True)
class SimRecord:
    t: float
    level: str
    score: float
    ear: float
    ear_threshold: float
    perclos: float
    closure_s: float
    speed_kmh: float
    target_kmh: float
    accel: float
    gap_m: float | None
    mode: str
    hazard: bool
    events: str

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def _lead_profile(t: float) -> float:
    if t < 30:
        return 100.0
    if t < 40:
        return 100.0 - 2.0 * (t - 30)  # slows to 80 km/h
    if t < 90:
        return 80.0
    return 90.0


def run_simulation(config: AppConfig, duration_s: float = 150.0, fps: float = 30.0, seed: int = 7) -> list[SimRecord]:
    driver = SyntheticDriver(seed=seed, duration_s=duration_s)
    monitor = FatigueMonitor(config.fatigue, config.calibration)
    acc = AdaptiveCruiseController(config.acc)
    ego = LongitudinalVehicle(speed_kmh=100.0)
    lead = LeadVehicle(gap_m=70.0, ego=ego, profile=_lead_profile)

    dt = 1.0 / fps
    pending_acks = sorted(driver.ack_times)
    records: list[SimRecord] = []
    for i in range(int(duration_s * fps) + 1):
        t = i * dt
        state = monitor.update(driver.features(t), t)
        ack = bool(pending_acks) and t >= pending_acks[0]
        if ack:
            pending_acks.pop(0)
        track = lead.track()
        out = acc.step(ego.speed, track, state.level, dt, driver_ack=ack)
        events = list(state.events) + (["driver_ack"] if ack else [])
        records.append(
            SimRecord(
                t=round(t, 3),
                level=state.level.name,
                score=round(state.score, 1),
                ear=round(state.ear, 3),
                ear_threshold=round(state.ear_threshold, 3),
                perclos=round(state.perclos, 3),
                closure_s=round(state.closure_s, 2),
                speed_kmh=round(ego.speed_kmh, 1),
                target_kmh=round(out.target_speed_kmh, 1),
                accel=round(out.accel_cmd, 2),
                gap_m=round(track.distance_m, 1) if track else None,
                mode=out.mode.value,
                hazard=out.hazard_lights,
                events=";".join(events),
            )
        )
        ego.step(out.accel_cmd, dt)
        lead.step(t + dt, dt)
    return records


def plot_simulation(records: list[SimRecord], path: str) -> None:
    """Save a 3-panel figure (driver signals, fatigue score, vehicle speed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r.t for r in records]
    level_colors = {"NORMAL": "#2e7d32", "WARNING": "#f9a825", "DROWSY": "#ef6c00", "CRITICAL": "#c62828"}

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.plot(t, [r.ear for r in records], lw=0.8, color="#1565c0", label="EAR")
    ax.plot(t, [r.ear_threshold for r in records], "--", lw=1, color="#555", label="closed-eye threshold")
    ax.plot(t, [r.perclos for r in records], lw=1.6, color="#6a1b9a", label="PERCLOS (60 s)")
    ax.set_ylabel("ratio")
    ax.set_title("Driver signals")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ax.plot(t, [r.score for r in records], color="#212121", lw=1.2)
    start = 0
    for i in range(1, len(records) + 1):
        if i == len(records) or records[i].level != records[start].level:
            end = t[i] if i < len(records) else t[-1]
            ax.axvspan(t[start], end, color=level_colors[records[start].level], alpha=0.18, lw=0)
            start = i
    ax.set_ylabel("fatigue score")
    ax.set_ylim(0, 105)
    ax.set_title("Fatigue score and alert level (green / yellow / orange / red)")

    ax = axes[2]
    ax.plot(t, [r.speed_kmh for r in records], color="#1565c0", lw=1.6, label="ego speed")
    ax.plot(t, [r.target_kmh for r in records], "--", color="#555", lw=1, label="ACC target")
    ax.set_ylabel("km/h")
    ax.set_xlabel("time [s]")
    ax.set_title("Adaptive cruise control response")
    ax.legend(loc="upper right", fontsize=8)

    fig.savefig(path, dpi=130)
    plt.close(fig)
