import pytest

from conftest import Driver, closed_eyes, open_eyes
from driveguard.config import AppConfig, CalibrationConfig
from driveguard.monitoring.calibration import DriverCalibrator
from driveguard.monitoring.fatigue import AlertLevel, FatigueMonitor
from driveguard.perception.metrics import FrameFeatures


def blinking(period: float, closed_for: float, open_ear: float = 0.30):
    def features(t: float) -> FrameFeatures:
        return closed_eyes() if (t % period) < closed_for else open_eyes(open_ear)

    return features


# ------------------------------------------------------------- calibration
def test_calibration_personalises_threshold(config: AppConfig):
    d = Driver(FatigueMonitor(config.fatigue, config.calibration))
    state = d.feed(2.0, open_eyes(0.34))
    assert state.calibrating
    state = d.feed(4.0, open_eyes(0.34))
    assert not state.calibrating
    assert state.ear_threshold == pytest.approx(0.34 * 0.70)
    assert "calibration_complete" in d.events()


def test_calibration_rejects_implausible_baseline():
    cfg = CalibrationConfig(duration_s=1.0, default_ear_threshold=0.15, min_valid_baseline=0.18)
    cal = DriverCalibrator(cfg)
    for _ in range(40):
        cal.update(open_eyes(0.17), 1 / 30)
    assert cal.done
    assert cal.baseline_ear is None
    assert cal.ear_threshold == 0.15


def test_calibration_ignores_closed_eye_frames(config: AppConfig):
    cal = DriverCalibrator(config.calibration)
    for _ in range(300):
        cal.update(closed_eyes(), 1 / 30)
    assert not cal.done


# -------------------------------------------------------------- indicators
def test_alert_driver_stays_normal(driver: Driver):
    state = driver.feed(90.0, blinking(period=4.0, closed_for=0.15))
    assert all(s.level == AlertLevel.NORMAL for s in driver.history)
    assert state.blink_rate_per_min == pytest.approx(15, abs=2)
    assert state.perclos < 0.05


def test_long_eye_closure_is_critical_and_counts_microsleep(driver: Driver):
    state = driver.feed(2.2, closed_eyes())
    assert state.level == AlertLevel.CRITICAL
    assert state.closure_s >= 2.0
    driver.feed(0.2, open_eyes())
    assert "microsleep" in driver.events()
    assert driver.history[-1].microsleeps_recent == 1


def test_perclos_tracks_fraction_of_closed_time(driver: Driver):
    state = driver.feed(60.0, blinking(period=2.0, closed_for=0.6))
    assert state.perclos == pytest.approx(0.30, abs=0.02)
    assert state.level >= AlertLevel.DROWSY


def test_yawn_counted_once_per_episode(driver: Driver):
    yawning = FrameFeatures(face_present=True, ear=0.30, mar=0.9)
    driver.feed(4.0, yawning)
    driver.feed(1.0, open_eyes())
    driver.feed(4.0, yawning)
    assert driver.events().count("yawn") == 2
    assert driver.history[-1].yawns_recent == 2


def test_short_mouth_opening_is_not_a_yawn(driver: Driver):
    driver.feed(0.5, FrameFeatures(face_present=True, ear=0.30, mar=0.9))
    assert "yawn" not in driver.events()


def test_head_nod_detected_relative_to_calibration(driver: Driver):
    state = driver.feed(1.5, FrameFeatures(face_present=True, ear=0.30, mar=0.05, pitch_deg=30.0))
    assert state.nodding
    assert "head_nod" in driver.events()


def test_face_lost_flags_distraction(driver: Driver):
    state = driver.feed(3.5, FrameFeatures.no_face())
    assert state.distracted
    assert state.level >= AlertLevel.WARNING


def test_looking_away_flags_distraction(driver: Driver):
    state = driver.feed(3.0, FrameFeatures(face_present=True, ear=0.30, mar=0.05, yaw_deg=50.0))
    assert state.distracted


# -------------------------------------------------------------- hysteresis
def test_recovery_is_gradual_with_hysteresis(driver: Driver):
    driver.feed(2.5, closed_eyes())
    assert driver.history[-1].level == AlertLevel.CRITICAL
    # Eyes open again: the level must not drop instantly...
    state = driver.feed(1.0, open_eyes())
    assert state.level == AlertLevel.CRITICAL
    # ...and must step down one level at a time, never skipping.
    driver.feed(120.0, open_eyes())
    levels = [s.level for s in driver.history]
    drops = [(a, b) for a, b in zip(levels, levels[1:], strict=False) if b < a]
    assert drops, "level never recovered"
    assert all(a - b == 1 for a, b in drops)
    assert levels[-1] == AlertLevel.NORMAL


def test_reset_clears_state(driver: Driver):
    driver.feed(2.5, closed_eyes())
    driver.monitor.reset()
    state = driver.monitor.update(open_eyes(), driver.t)
    assert state.level == AlertLevel.NORMAL
    assert state.calibrating
