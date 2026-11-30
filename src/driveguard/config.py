"""Typed configuration loaded from YAML, with safe defaults for every field."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CameraConfig:
    source: int | str = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True


@dataclass(frozen=True)
class PerceptionConfig:
    model_path: str = "models/face_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class CalibrationConfig:
    duration_s: float = 5.0
    """Seconds of open-eye driving used to learn the driver's baseline EAR."""
    eye_closed_ratio: float = 0.70
    """Eyes count as closed when EAR drops below baseline * ratio."""
    default_ear_threshold: float = 0.21
    """Used until calibration finishes (or if it never gets a face)."""
    min_valid_baseline: float = 0.18


@dataclass(frozen=True)
class FatigueConfig:
    perclos_window_s: float = 60.0
    microsleep_s: float = 1.0
    """Continuous eye closure considered a micro-sleep."""
    critical_closure_s: float = 2.0
    """Continuous eye closure that immediately triggers CRITICAL."""
    blink_max_s: float = 0.4
    yawn_mar_threshold: float = 0.60
    yawn_min_s: float = 1.2
    yawn_window_s: float = 300.0
    nod_pitch_deg: float = 20.0
    """Head pitched down by more than this (vs. calibration) counts as nodding."""
    nod_min_s: float = 1.0
    distraction_yaw_deg: float = 35.0
    distraction_min_s: float = 2.5
    face_lost_s: float = 3.0
    # Score -> level thresholds (score 0..100). Escalation uses `enter`,
    # de-escalation requires dropping below `exit` for `recovery_hold_s`.
    warning_enter: float = 30.0
    warning_exit: float = 20.0
    drowsy_enter: float = 55.0
    drowsy_exit: float = 45.0
    critical_enter: float = 80.0
    critical_exit: float = 65.0
    recovery_hold_s: float = 4.0


@dataclass(frozen=True)
class AccConfig:
    set_speed_kmh: float = 110.0
    min_set_speed_kmh: float = 30.0
    max_set_speed_kmh: float = 130.0
    time_gap_s: float = 1.8
    standstill_gap_m: float = 5.0
    max_accel: float = 1.5
    max_decel: float = 3.5
    comfort_decel: float = 2.0
    kp_speed: float = 0.45
    kp_gap: float = 0.25
    kd_gap: float = 0.6
    warning_speed_factor: float = 0.90
    drowsy_speed_cap_kmh: float = 80.0
    drowsy_time_gap_s: float = 2.5
    mrm_grace_s: float = 3.0
    """Seconds in CRITICAL without driver response before the stop maneuver starts."""


@dataclass(frozen=True)
class AlertConfig:
    audio: bool = True
    repeat_s: dict[str, float] = field(
        default_factory=lambda: {"WARNING": 6.0, "DROWSY": 2.5, "CRITICAL": 0.8}
    )


@dataclass(frozen=True)
class TelemetryConfig:
    enabled: bool = False
    directory: str = "logs"


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    acc: AccConfig = field(default_factory=AccConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


class ConfigError(ValueError):
    """Raised when a configuration file contains unknown keys or bad values."""


def _merge(instance: Any, overrides: dict[str, Any], path: str = "") -> Any:
    known = {f.name: f for f in fields(instance)}
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        where = f"{path}{key}"
        if key not in known:
            raise ConfigError(f"Unknown config key '{where}'")
        current = getattr(instance, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ConfigError(f"'{where}' must be a mapping")
            changes[key] = _merge(current, value, f"{where}.")
        else:
            changes[key] = value
    return replace(instance, **changes)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration, overlaying YAML values onto the defaults."""
    config = AppConfig()
    if path is None:
        return config
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError("Top level of the config file must be a mapping")
    config = _merge(config, data)
    _validate(config)
    return config


def _validate(config: AppConfig) -> None:
    f = config.fatigue
    for name in ("warning", "drowsy", "critical"):
        enter, exit_ = getattr(f, f"{name}_enter"), getattr(f, f"{name}_exit")
        if exit_ >= enter:
            raise ConfigError(f"fatigue.{name}_exit must be lower than {name}_enter")
    if not f.warning_enter < f.drowsy_enter < f.critical_enter:
        raise ConfigError("fatigue thresholds must increase: warning < drowsy < critical")
    a = config.acc
    if not a.min_set_speed_kmh <= a.set_speed_kmh <= a.max_set_speed_kmh:
        raise ConfigError("acc.set_speed_kmh must lie between min and max set speed")
    if not 0 < config.calibration.eye_closed_ratio < 1:
        raise ConfigError("calibration.eye_closed_ratio must be between 0 and 1")
