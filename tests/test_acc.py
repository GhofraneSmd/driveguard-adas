import pytest

from driveguard.config import AccConfig
from driveguard.control.acc import AccMode, AdaptiveCruiseController
from driveguard.control.vehicle import LeadVehicle, LongitudinalVehicle, RadarTrack
from driveguard.monitoring.fatigue import AlertLevel

DT = 1 / 30


def drive(acc, ego, seconds, level=AlertLevel.NORMAL, lead=None, ack_at=None, t0=0.0):
    out = None
    min_gap = float("inf")
    for i in range(int(seconds / DT)):
        t = t0 + i * DT
        track = lead.track() if lead else None
        if track:
            min_gap = min(min_gap, track.distance_m)
        ack = ack_at is not None and abs(t - ack_at) < DT / 2
        out = acc.step(ego.speed, track, level, DT, driver_ack=ack)
        ego.step(out.accel_cmd, DT)
        if lead:
            lead.step(t + DT, DT)
    return out, min_gap


def test_cruise_reaches_set_speed():
    acc = AdaptiveCruiseController(AccConfig(set_speed_kmh=100))
    ego = LongitudinalVehicle(speed_kmh=60)
    out, _ = drive(acc, ego, 40)
    assert ego.speed_kmh == pytest.approx(100, abs=1.0)
    assert out.mode == AccMode.CRUISE


def test_acceleration_is_limited():
    cfg = AccConfig()
    acc = AdaptiveCruiseController(cfg)
    out = acc.step(0.0, None, AlertLevel.NORMAL, DT)
    assert out.accel_cmd == cfg.max_accel
    # 20 m/s towards a stopped car 10 m ahead: braking must saturate at max_decel.
    out = acc.step(20.0, RadarTrack(distance_m=10.0, lead_speed_mps=0.0), AlertLevel.NORMAL, DT)
    assert out.accel_cmd == -cfg.max_decel


def test_follows_slower_lead_at_time_gap():
    cfg = AccConfig(set_speed_kmh=120, time_gap_s=1.8)
    acc = AdaptiveCruiseController(cfg)
    ego = LongitudinalVehicle(speed_kmh=110)
    lead = LeadVehicle(gap_m=80, ego=ego, profile=lambda t: 80.0)
    out, min_gap = drive(acc, ego, 90, lead=lead)
    assert ego.speed_kmh == pytest.approx(80, abs=1.5)
    expected_gap = cfg.standstill_gap_m + cfg.time_gap_s * ego.speed
    assert lead.track().distance_m == pytest.approx(expected_gap, rel=0.1)
    assert out.mode == AccMode.FOLLOW
    assert min_gap > 20


def test_warning_reduces_speed():
    acc = AdaptiveCruiseController(AccConfig(set_speed_kmh=100, warning_speed_factor=0.9))
    out = acc.step(100 / 3.6, None, AlertLevel.WARNING, DT)
    assert out.target_speed_kmh == pytest.approx(90)
    assert out.mode == AccMode.LIMITED


def test_drowsy_caps_speed_and_extends_gap():
    cfg = AccConfig(set_speed_kmh=120, drowsy_speed_cap_kmh=80, drowsy_time_gap_s=2.5)
    acc = AdaptiveCruiseController(cfg)
    ego = LongitudinalVehicle(speed_kmh=120)
    out, _ = drive(acc, ego, 40, level=AlertLevel.DROWSY)
    assert out.target_speed_kmh == 80
    assert out.time_gap_s == 2.5
    assert ego.speed_kmh == pytest.approx(80, abs=1.0)


def test_critical_without_response_triggers_controlled_stop():
    cfg = AccConfig(mrm_grace_s=3.0, comfort_decel=2.0)
    acc = AdaptiveCruiseController(cfg)
    ego = LongitudinalVehicle(speed_kmh=90)
    out, _ = drive(acc, ego, 2.0, level=AlertLevel.CRITICAL)
    assert out.mode == AccMode.MRM_PENDING
    assert out.mrm_countdown_s == pytest.approx(1.0, abs=0.1)
    assert not acc.mrm_active
    out, _ = drive(acc, ego, 1.5, level=AlertLevel.CRITICAL)
    assert acc.mrm_active
    assert out.hazard_lights
    out, _ = drive(acc, ego, 20, level=AlertLevel.CRITICAL)
    assert ego.speed == 0.0
    assert out.mode == AccMode.STOPPED


def test_acknowledgement_resets_countdown():
    acc = AdaptiveCruiseController(AccConfig(mrm_grace_s=3.0))
    ego = LongitudinalVehicle(speed_kmh=90)
    drive(acc, ego, 2.5, level=AlertLevel.CRITICAL, ack_at=2.0)
    assert not acc.mrm_active
    out = acc.step(ego.speed, None, AlertLevel.CRITICAL, DT)
    assert out.mrm_countdown_s > 2.0


def test_mrm_stays_latched_until_driver_recovers_and_acknowledges():
    acc = AdaptiveCruiseController(AccConfig(mrm_grace_s=1.0))
    ego = LongitudinalVehicle(speed_kmh=50)
    drive(acc, ego, 2.0, level=AlertLevel.CRITICAL)
    assert acc.mrm_active
    # Level improved but no acknowledgement: still latched.
    drive(acc, ego, 1.0, level=AlertLevel.WARNING)
    assert acc.mrm_active
    # Acknowledging while still CRITICAL does not release it either.
    acc.step(ego.speed, None, AlertLevel.CRITICAL, DT, driver_ack=True)
    assert acc.mrm_active
    out = acc.step(ego.speed, None, AlertLevel.WARNING, DT, driver_ack=True)
    assert not acc.mrm_active
    assert out.mode == AccMode.LIMITED


def test_set_speed_bounds():
    cfg = AccConfig(set_speed_kmh=125, max_set_speed_kmh=130, min_set_speed_kmh=30)
    acc = AdaptiveCruiseController(cfg)
    for _ in range(5):
        acc.increase_set_speed()
    assert acc.set_speed_kmh == 130
    for _ in range(50):
        acc.decrease_set_speed()
    assert acc.set_speed_kmh == 30
