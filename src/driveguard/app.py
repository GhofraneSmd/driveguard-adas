"""Live camera application: real driver, simulated vehicle and lead car."""

from __future__ import annotations

import logging
import time

from driveguard.alerts import AlertManager
from driveguard.config import AppConfig
from driveguard.control.acc import AdaptiveCruiseController
from driveguard.control.vehicle import LeadVehicle, LongitudinalVehicle
from driveguard.monitoring.fatigue import FatigueMonitor
from driveguard.perception.metrics import compute_features
from driveguard.telemetry import TelemetryLogger

log = logging.getLogger(__name__)
WINDOW = "DriveGuard"


def _lead_profile(t: float) -> float:
    # Gentle traffic: the car ahead cycles between 70 and 100 km/h.
    cycle = t % 120.0
    if cycle < 40:
        return 100.0
    if cycle < 60:
        return 100.0 - 1.5 * (cycle - 40)
    if cycle < 100:
        return 70.0
    return 70.0 + 1.5 * (cycle - 100)


def run_camera(config: AppConfig, show: bool = True) -> int:
    import cv2

    from driveguard.perception.detector import FaceLandmarkDetector
    from driveguard.ui.hud import draw_face, draw_hud

    cam_cfg = config.camera
    source = int(cam_cfg.source) if str(cam_cfg.source).isdigit() else cam_cfg.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.error("Could not open video source %r", cam_cfg.source)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)

    monitor = FatigueMonitor(config.fatigue, config.calibration)
    acc = AdaptiveCruiseController(config.acc)
    ego = LongitudinalVehicle(speed_kmh=90.0)
    lead = LeadVehicle(gap_m=60.0, ego=ego, profile=_lead_profile)
    alerts = AlertManager(config.alerts)
    telemetry = TelemetryLogger(config.telemetry.directory) if config.telemetry.enabled else None
    if telemetry:
        log.info("Logging telemetry to %s", telemetry.path)

    t0 = time.perf_counter()
    last_t = 0.0
    fps = 0.0
    try:
        with FaceLandmarkDetector(config.perception) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    log.info("Video source ended")
                    break
                if cam_cfg.mirror:
                    frame = cv2.flip(frame, 1)
                t = time.perf_counter() - t0
                dt = t - last_t
                last_t = t
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

                face = detector.detect(frame, t)
                state = monitor.update(compute_features(face), t)
                for event in state.events:
                    log.info("t=%6.1fs  %s  (score %.0f)", t, event, state.score)

                key = cv2.waitKey(1) & 0xFF if show else 255
                ack = key == ord(" ")
                if key in (ord("q"), 27):
                    break
                if key in (ord("+"), ord("=")):
                    acc.increase_set_speed()
                elif key in (ord("-"), ord("_")):
                    acc.decrease_set_speed()
                elif key == ord("c"):
                    monitor.reset()
                    log.info("Recalibrating")

                track = lead.track()
                out = acc.step(ego.speed, track, state.level, dt, driver_ack=ack)
                ego.step(out.accel_cmd, dt)
                lead.step(t, dt)
                alerts.update(state.level, t)

                if telemetry:
                    telemetry.log({
                        "t": round(t, 3), "level": state.level.name, "score": round(state.score, 1),
                        "ear": round(state.ear, 4), "perclos": round(state.perclos, 4),
                        "closure_s": round(state.closure_s, 2), "yawns": state.yawns_recent,
                        "speed_kmh": round(ego.speed_kmh, 1), "mode": out.mode.value,
                        "events": ";".join(state.events),
                    })

                if show:
                    draw_face(frame, face, state.eyes_closed)
                    frame = draw_hud(frame, state, out, ego.speed_kmh, acc.set_speed_kmh, track, fps, t)
                    cv2.imshow(WINDOW, frame)
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        if telemetry:
            telemetry.close()
    return 0
