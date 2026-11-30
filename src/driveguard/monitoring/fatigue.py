"""Fatigue monitor: turns per-frame features into a driver state and alert level.

Indicators
----------
* **Eye closure duration** - continuous closure; >= ``microsleep_s`` is a micro-sleep.
* **PERCLOS** - percentage of time the eyes were closed over a sliding window
  (the most validated single drowsiness metric in the literature).
* **Blink rate** - blinks per minute (reported, informative).
* **Yawning** - mouth aspect ratio above threshold for a sustained period.
* **Head nodding** - head pitch deviating from the calibrated neutral pose.
* **Distraction** - head turned away, or face not visible.

The indicators are fused into a 0-100 fatigue score. The score is mapped to an
:class:`AlertLevel` with hysteresis so the level does not flicker: escalation is
immediate, recovery requires the score to stay below a lower threshold for a
hold time and happens one level at a time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

from driveguard.config import CalibrationConfig, FatigueConfig
from driveguard.monitoring.calibration import DriverCalibrator
from driveguard.perception.metrics import FrameFeatures


class AlertLevel(IntEnum):
    NORMAL = 0
    WARNING = 1
    DROWSY = 2
    CRITICAL = 3


@dataclass(frozen=True)
class DriverState:
    level: AlertLevel
    score: float
    face_present: bool
    ear: float
    ear_threshold: float
    eyes_closed: bool
    closure_s: float
    perclos: float
    blink_rate_per_min: float
    yawns_recent: int
    microsleeps_recent: int
    nodding: bool
    distracted: bool
    calibrating: bool
    calibration_progress: float
    events: tuple[str, ...] = field(default_factory=tuple)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


class FatigueMonitor:
    MAX_DT = 0.5  # ignore huge gaps (e.g. a paused process)

    def __init__(self, fatigue: FatigueConfig, calibration: CalibrationConfig) -> None:
        self.cfg = fatigue
        self.calibrator = DriverCalibrator(calibration)
        self.reset()

    def reset(self) -> None:
        self.calibrator.reset()
        self._last_t: float | None = None
        self._level = AlertLevel.NORMAL
        self._recovery_timer = 0.0
        self._closure_s = 0.0
        self._yawn_s = 0.0
        self._yawn_counted = False
        self._nod_s = 0.0
        self._nod_counted = False
        self._away_s = 0.0
        self._no_face_s = 0.0
        # (timestamp, dt, eyes_closed) samples for time-weighted PERCLOS
        self._perclos_samples: deque[tuple[float, float, bool]] = deque()
        self._perclos_closed = 0.0
        self._perclos_total = 0.0
        self._blinks: deque[float] = deque()
        self._microsleeps: deque[float] = deque()
        self._yawns: deque[float] = deque()
        self._nods: deque[float] = deque()

    @property
    def level(self) -> AlertLevel:
        return self._level

    # ------------------------------------------------------------------ update
    def update(self, f: FrameFeatures, t: float) -> DriverState:
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), self.MAX_DT)
        self._last_t = t
        events: list[str] = []

        was_calibrating = not self.calibrator.done
        self.calibrator.update(f, dt)
        if was_calibrating and self.calibrator.done:
            events.append("calibration_complete")
        threshold = self.calibrator.ear_threshold

        eyes_closed = f.face_present and f.ear < threshold
        self._update_eyes(eyes_closed, t, dt, events)
        if f.face_present:
            self._update_perclos(t, dt, eyes_closed)
        self._update_yawn(f, t, dt, events)
        self._update_head(f, t, dt, events)
        self._prune(t)

        score = self._score()
        self._update_level(score, dt, events)

        return DriverState(
            level=self._level,
            score=score,
            face_present=f.face_present,
            ear=f.ear,
            ear_threshold=threshold,
            eyes_closed=eyes_closed,
            closure_s=self._closure_s,
            perclos=self.perclos,
            blink_rate_per_min=self._blink_rate(),
            yawns_recent=len(self._yawns),
            microsleeps_recent=len(self._microsleeps),
            nodding=self._nodding,
            distracted=self._distracted,
            calibrating=not self.calibrator.done,
            calibration_progress=self.calibrator.progress,
            events=tuple(events),
        )

    # ------------------------------------------------------------- indicators
    def _update_eyes(self, closed: bool, t: float, dt: float, events: list[str]) -> None:
        if closed:
            self._closure_s += dt
            return
        if self._closure_s > 0.0:
            if self._closure_s >= self.cfg.microsleep_s:
                self._microsleeps.append(t)
                events.append("microsleep")
            elif self._closure_s <= self.cfg.blink_max_s:
                self._blinks.append(t)
        self._closure_s = 0.0

    def _update_perclos(self, t: float, dt: float, closed: bool) -> None:
        if dt <= 0:
            return
        self._perclos_samples.append((t, dt, closed))
        self._perclos_total += dt
        if closed:
            self._perclos_closed += dt

    def _update_yawn(self, f: FrameFeatures, t: float, dt: float, events: list[str]) -> None:
        if f.face_present and f.mar > self.cfg.yawn_mar_threshold:
            self._yawn_s += dt
            if self._yawn_s >= self.cfg.yawn_min_s and not self._yawn_counted:
                self._yawns.append(t)
                self._yawn_counted = True
                events.append("yawn")
        else:
            self._yawn_s = 0.0
            self._yawn_counted = False

    def _update_head(self, f: FrameFeatures, t: float, dt: float, events: list[str]) -> None:
        if f.face_present:
            self._no_face_s = 0.0
            pitch_dev = abs(f.pitch_deg - self.calibrator.pitch_baseline)
            if self.calibrator.done and pitch_dev > self.cfg.nod_pitch_deg:
                self._nod_s += dt
                if self._nod_s >= self.cfg.nod_min_s and not self._nod_counted:
                    self._nods.append(t)
                    self._nod_counted = True
                    events.append("head_nod")
            else:
                self._nod_s = 0.0
                self._nod_counted = False
            self._away_s = self._away_s + dt if abs(f.yaw_deg) > self.cfg.distraction_yaw_deg else 0.0
        else:
            self._no_face_s += dt
            self._nod_s = 0.0
            self._nod_counted = False
            self._away_s = 0.0

    def _prune(self, t: float) -> None:
        w = self.cfg.perclos_window_s
        while self._perclos_samples and self._perclos_samples[0][0] < t - w:
            _, dt, closed = self._perclos_samples.popleft()
            self._perclos_total -= dt
            if closed:
                self._perclos_closed -= dt
        for q, window in (
            (self._blinks, 60.0),
            (self._microsleeps, w),
            (self._nods, w),
            (self._yawns, self.cfg.yawn_window_s),
        ):
            while q and q[0] < t - window:
                q.popleft()

    # ----------------------------------------------------------------- derived
    @property
    def perclos(self) -> float:
        if self._perclos_total <= 1e-9:
            return 0.0
        return _clamp01(self._perclos_closed / self._perclos_total)

    @property
    def _nodding(self) -> bool:
        return self._nod_s >= self.cfg.nod_min_s

    @property
    def _distracted(self) -> bool:
        return self._away_s >= self.cfg.distraction_min_s or self._no_face_s >= self.cfg.face_lost_s

    def _blink_rate(self) -> float:
        observed = min(60.0, self._perclos_total) if self._perclos_total > 0 else 0.0
        if observed < 10.0:
            return 0.0
        return len(self._blinks) * 60.0 / observed

    def _score(self) -> float:
        c = self.cfg
        # Ongoing eye closure dominates: a 2 s closure alone is critical.
        if self._closure_s >= c.critical_closure_s:
            closure = 100.0
        elif self._closure_s >= c.microsleep_s:
            span = c.critical_closure_s - c.microsleep_s
            closure = 60.0 + 20.0 * (self._closure_s - c.microsleep_s) / span
        else:
            closure = 30.0 * self._closure_s / c.microsleep_s
        perclos = 50.0 * _clamp01((self.perclos - 0.05) / 0.25)
        microsleeps = min(30.0, 15.0 * len(self._microsleeps))
        yawns = min(24.0, 8.0 * len(self._yawns))
        nods = (15.0 if self._nodding else 0.0) + min(20.0, 10.0 * len(self._nods))
        distraction = 0.0
        if self._no_face_s >= c.face_lost_s:
            distraction = 40.0
        elif self._away_s >= c.distraction_min_s:
            distraction = 35.0
        return min(100.0, closure + perclos + microsleeps + yawns + nods + distraction)

    def _enter(self, level: AlertLevel) -> float:
        return getattr(self.cfg, f"{level.name.lower()}_enter")

    def _exit(self, level: AlertLevel) -> float:
        return getattr(self.cfg, f"{level.name.lower()}_exit")

    def _update_level(self, score: float, dt: float, events: list[str]) -> None:
        target = AlertLevel.NORMAL
        for level in (AlertLevel.WARNING, AlertLevel.DROWSY, AlertLevel.CRITICAL):
            if score >= self._enter(level):
                target = level
        if target > self._level:
            self._level = target
            self._recovery_timer = 0.0
            events.append(f"level_{target.name.lower()}")
            return
        if self._level == AlertLevel.NORMAL or score >= self._exit(self._level):
            self._recovery_timer = 0.0
            return
        self._recovery_timer += dt
        if self._recovery_timer >= self.cfg.recovery_hold_s:
            self._level = AlertLevel(self._level - 1)
            self._recovery_timer = 0.0
            events.append(f"level_{self._level.name.lower()}")
