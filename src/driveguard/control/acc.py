"""Drowsiness-aware Adaptive Cruise Control.

The controller has two layers:

1. **Supervisor** - chooses the speed limit, time gap and mode from the driver
   alert level. A tired driver gets a lower speed and a longer gap; a driver
   who stays CRITICAL without responding triggers a *Minimal Risk Maneuver*
   (MRM): a controlled stop with hazard lights, latched until the driver
   acknowledges.
2. **Longitudinal law** - constant time-gap policy. The commanded acceleration
   is the minimum of a speed-tracking term and a gap-keeping term, so the
   vehicle always obeys the more conservative of the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from driveguard.config import AccConfig
from driveguard.control.vehicle import KMH, RadarTrack
from driveguard.monitoring.fatigue import AlertLevel


class AccMode(str, Enum):
    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    LIMITED = "LIMITED"
    MRM_PENDING = "MRM PENDING"
    MRM = "MRM"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class AccOutput:
    accel_cmd: float
    target_speed_kmh: float
    time_gap_s: float
    desired_gap_m: float | None
    mode: AccMode
    hazard_lights: bool
    mrm_countdown_s: float | None


class AdaptiveCruiseController:
    SET_SPEED_STEP_KMH = 5.0

    def __init__(self, config: AccConfig) -> None:
        self.cfg = config
        self.set_speed_kmh = config.set_speed_kmh
        self._critical_s = 0.0
        self._mrm_latched = False

    # ----------------------------------------------------------- driver input
    def increase_set_speed(self) -> None:
        self.set_speed_kmh = min(self.cfg.max_set_speed_kmh, self.set_speed_kmh + self.SET_SPEED_STEP_KMH)

    def decrease_set_speed(self) -> None:
        self.set_speed_kmh = max(self.cfg.min_set_speed_kmh, self.set_speed_kmh - self.SET_SPEED_STEP_KMH)

    @property
    def mrm_active(self) -> bool:
        return self._mrm_latched

    # ---------------------------------------------------------------- control
    def step(
        self,
        ego_speed_mps: float,
        lead: RadarTrack | None,
        driver_level: AlertLevel,
        dt: float,
        driver_ack: bool = False,
    ) -> AccOutput:
        c = self.cfg
        target_kmh = self.set_speed_kmh
        time_gap = c.time_gap_s
        countdown: float | None = None

        # --- supervisor -------------------------------------------------
        if driver_level == AlertLevel.CRITICAL:
            self._critical_s = 0.0 if driver_ack else self._critical_s + dt
            if self._critical_s >= c.mrm_grace_s:
                self._mrm_latched = True
        else:
            self._critical_s = 0.0
        if self._mrm_latched and driver_ack and driver_level < AlertLevel.CRITICAL:
            self._mrm_latched = False

        if driver_level == AlertLevel.WARNING:
            target_kmh *= c.warning_speed_factor
        elif driver_level >= AlertLevel.DROWSY:
            target_kmh = min(target_kmh, c.drowsy_speed_cap_kmh)
            time_gap = max(time_gap, c.drowsy_time_gap_s)

        # --- longitudinal law ------------------------------------------
        accel_speed = c.kp_speed * (target_kmh * KMH - ego_speed_mps)
        accel_gap = float("inf")
        desired_gap = None
        if lead is not None:
            desired_gap = c.standstill_gap_m + time_gap * ego_speed_mps
            accel_gap = c.kp_gap * (lead.distance_m - desired_gap) + c.kd_gap * (
                lead.lead_speed_mps - ego_speed_mps
            )

        if self._mrm_latched:
            target_kmh = 0.0
            # Keep braking at standstill too: this is the hold-brake, the vehicle cannot reverse.
            accel = min(-c.comfort_decel, accel_gap)
            mode = AccMode.MRM if ego_speed_mps > 0.05 else AccMode.STOPPED
        else:
            accel = min(accel_speed, accel_gap)
            if driver_level == AlertLevel.CRITICAL:
                mode = AccMode.MRM_PENDING
                countdown = max(0.0, c.mrm_grace_s - self._critical_s)
            elif driver_level > AlertLevel.NORMAL:
                mode = AccMode.LIMITED
            elif accel_gap < accel_speed:
                mode = AccMode.FOLLOW
            else:
                mode = AccMode.CRUISE

        accel = max(-c.max_decel, min(c.max_accel, accel))
        return AccOutput(
            accel_cmd=accel,
            target_speed_kmh=target_kmh,
            time_gap_s=time_gap,
            desired_gap_m=desired_gap,
            mode=mode,
            hazard_lights=self._mrm_latched,
            mrm_countdown_s=countdown,
        )
