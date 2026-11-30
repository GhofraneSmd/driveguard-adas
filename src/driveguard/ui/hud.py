"""Heads-up display drawn on top of the camera frame."""

from __future__ import annotations

import cv2
import numpy as np

from driveguard.control.acc import AccOutput
from driveguard.control.vehicle import RadarTrack
from driveguard.monitoring.fatigue import AlertLevel, DriverState
from driveguard.perception.metrics import LEFT_EYE, MOUTH_CORNERS, MOUTH_VERTICAL, RIGHT_EYE
from driveguard.perception.types import FaceObservation

# BGR colours
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
LEVEL_COLORS = {
    AlertLevel.NORMAL: (80, 175, 76),
    AlertLevel.WARNING: (37, 168, 249),
    AlertLevel.DROWSY: (0, 108, 239),
    AlertLevel.CRITICAL: (40, 40, 198),
}
LEVEL_TEXT = {
    AlertLevel.NORMAL: "ATTENTIVE",
    AlertLevel.WARNING: "SIGNS OF FATIGUE",
    AlertLevel.DROWSY: "DROWSY - TAKE A BREAK",
    AlertLevel.CRITICAL: "WAKE UP!",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_W = 330


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.5, color=WHITE, thick: int = 1) -> None:
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _bar(
    img: np.ndarray, x: int, y: int, w: int, value: float, vmax: float, color, marker: float | None = None
) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + 8), (70, 70, 70), -1)
    fill = int(w * max(0.0, min(1.0, value / vmax)))
    cv2.rectangle(img, (x, y), (x + fill, y + 8), color, -1)
    if marker is not None:
        mx = x + int(w * max(0.0, min(1.0, marker / vmax)))
        cv2.line(img, (mx, y - 3), (mx, y + 11), WHITE, 1)


def draw_face(img: np.ndarray, face: FaceObservation | None, eyes_closed: bool) -> None:
    if face is None:
        return
    pts = face.landmarks.astype(np.int32)
    color = (60, 60, 230) if eyes_closed else (90, 220, 90)
    for eye in (LEFT_EYE, RIGHT_EYE):
        cv2.polylines(img, [pts[list(eye)].reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
    mouth = [MOUTH_CORNERS[0], MOUTH_VERTICAL[0][0], MOUTH_VERTICAL[1][0], MOUTH_VERTICAL[2][0],
             MOUTH_CORNERS[1], MOUTH_VERTICAL[2][1], MOUTH_VERTICAL[1][1], MOUTH_VERTICAL[0][1]]
    cv2.polylines(img, [pts[mouth].reshape(-1, 1, 2)], True, (230, 180, 60), 1, cv2.LINE_AA)


def draw_hud(
    img: np.ndarray,
    state: DriverState,
    acc: AccOutput,
    speed_kmh: float,
    set_speed_kmh: float,
    lead: RadarTrack | None,
    fps: float,
    t: float,
) -> np.ndarray:
    h, w = img.shape[:2]
    color = LEVEL_COLORS[state.level]

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (PANEL_W, h), (25, 25, 25), -1)
    img = cv2.addWeighted(overlay, 0.72, img, 0.28, 0)

    x, y = 16, 32
    _text(img, "DRIVEGUARD", (x, y), 0.75, WHITE, 2)
    _text(img, f"{fps:4.1f} fps", (PANEL_W - 90, y), 0.45, GREY)

    # Status banner
    y += 18
    cv2.rectangle(img, (x, y), (PANEL_W - 16, y + 44), color, -1)
    _text(img, LEVEL_TEXT[state.level], (x + 10, y + 29), 0.6, WHITE, 2)
    y += 68

    if state.calibrating:
        _text(img, "Calibrating - look at the road", (x, y), 0.48, (37, 168, 249))
        _bar(img, x, y + 8, PANEL_W - 32, state.calibration_progress, 1.0, (37, 168, 249))
        y += 34

    # Driver metrics
    _text(img, "DRIVER", (x, y), 0.5, GREY)
    y += 22
    _text(img, f"Fatigue score  {state.score:5.1f}", (x, y))
    _bar(img, x + 170, y - 8, 128, state.score, 100, color)
    y += 22
    _text(img, f"Eye openness   {state.ear:5.3f}", (x, y))
    _bar(img, x + 170, y - 8, 128, state.ear, 0.4, (90, 220, 90) if not state.eyes_closed else (60, 60, 230),
         marker=state.ear_threshold)
    y += 22
    _text(img, f"PERCLOS        {state.perclos * 100:5.1f}%", (x, y))
    _bar(img, x + 170, y - 8, 128, state.perclos, 0.5, (180, 80, 160))
    y += 22
    _text(img, f"Eyes closed    {state.closure_s:4.1f} s", (x, y))
    y += 22
    _text(img, f"Blinks/min {state.blink_rate_per_min:4.0f}   Yawns {state.yawns_recent}", (x, y))
    y += 22
    _text(img, f"Micro-sleeps {state.microsleeps_recent}", (x, y))
    flags = []
    if state.nodding:
        flags.append("NODDING")
    if state.distracted:
        flags.append("EYES OFF ROAD" if state.face_present else "NO FACE")
    if flags:
        _text(img, "  ".join(flags), (x + 150, y), 0.5, (40, 40, 220), 2)
    y += 34

    # ACC panel
    _text(img, "ADAPTIVE CRUISE (simulated vehicle)", (x, y), 0.45, GREY)
    y += 44
    _text(img, f"{speed_kmh:3.0f}", (x, y), 1.4, WHITE, 3)
    _text(img, "km/h", (x + 92, y), 0.5, GREY)
    _text(img, f"set {set_speed_kmh:3.0f}  target {acc.target_speed_kmh:3.0f}", (x + 150, y - 18), 0.45)
    mode_color = (40, 40, 220) if acc.hazard_lights or acc.mrm_countdown_s is not None else WHITE
    _text(img, f"mode {acc.mode.value}", (x + 150, y + 2), 0.5, mode_color, 2)
    y += 26
    if lead is not None:
        desired = f" / {acc.desired_gap_m:4.0f} m" if acc.desired_gap_m is not None else ""
        _text(img, f"Lead {lead.lead_speed_mps * 3.6:3.0f} km/h  gap {lead.distance_m:4.0f} m{desired}", (x, y), 0.45)
        y += 20
    _text(img, f"Time gap {acc.time_gap_s:.1f} s", (x, y), 0.45)
    if acc.mrm_countdown_s is not None:
        _text(img, f"Auto-stop in {acc.mrm_countdown_s:3.1f} s - press SPACE", (x, y + 22), 0.5, (40, 40, 220), 2)
    if acc.hazard_lights and int(t * 2) % 2 == 0:
        _text(img, "HAZARD LIGHTS - CONTROLLED STOP", (x, y + 44), 0.5, (0, 165, 255), 2)

    _text(img, "q quit  space acknowledge  +/- set speed  c recalibrate", (x, h - 14), 0.4, GREY)

    if state.level == AlertLevel.CRITICAL and int(t * 4) % 2 == 0:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 14)
    return img
