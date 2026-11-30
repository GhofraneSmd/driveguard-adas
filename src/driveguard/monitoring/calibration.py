"""Per-driver calibration.

Eye shape varies a lot between people, so a fixed EAR threshold produces false
alarms for some drivers and misses for others. During the first seconds of a
session we learn the driver's open-eye EAR and neutral head pitch, and derive a
personal eye-closed threshold from them.
"""

from __future__ import annotations

import statistics

from driveguard.config import CalibrationConfig
from driveguard.perception.metrics import FrameFeatures


class DriverCalibrator:
    def __init__(self, config: CalibrationConfig) -> None:
        self._cfg = config
        self.reset()

    def reset(self) -> None:
        self._ears: list[float] = []
        self._pitches: list[float] = []
        self._collected_s = 0.0
        self._done = False
        self.baseline_ear: float | None = None
        self.ear_threshold = self._cfg.default_ear_threshold
        self.pitch_baseline = 0.0

    @property
    def done(self) -> bool:
        return self._done

    @property
    def progress(self) -> float:
        if self._done:
            return 1.0
        return min(1.0, self._collected_s / self._cfg.duration_s)

    def update(self, features: FrameFeatures, dt: float) -> None:
        # Only learn from frames where the eyes are clearly open.
        if self._done or not features.face_present:
            return
        if features.ear < self._cfg.default_ear_threshold:
            return
        self._ears.append(features.ear)
        self._pitches.append(features.pitch_deg)
        self._collected_s += dt
        if self._collected_s >= self._cfg.duration_s:
            self._finish()

    def _finish(self) -> None:
        self._done = True
        self.pitch_baseline = statistics.median(self._pitches)
        baseline = statistics.median(self._ears)
        if baseline >= self._cfg.min_valid_baseline:
            self.baseline_ear = baseline
            self.ear_threshold = baseline * self._cfg.eye_closed_ratio
