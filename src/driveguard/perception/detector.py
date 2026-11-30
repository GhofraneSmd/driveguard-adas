"""MediaPipe Face Landmarker wrapper (Tasks API).

Heavy imports (mediapipe) are done lazily so the rest of the package - and the
test-suite - work without a camera stack installed.
"""

from __future__ import annotations

import logging
import math
import urllib.request
from pathlib import Path

import numpy as np

from driveguard.config import PerceptionConfig
from driveguard.perception.types import FaceObservation

log = logging.getLogger(__name__)


def ensure_model(path: str | Path, url: str) -> Path:
    """Return the local model path, downloading it once if missing."""
    path = Path(path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading face landmarker model to %s", path)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL from config
    tmp.replace(path)
    return path


def rotation_to_euler_deg(matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert a rotation (3x3 or 4x4 transform) to (pitch, yaw, roll) in degrees."""
    r = np.asarray(matrix, dtype=float)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


class FaceLandmarkDetector:
    """Detects a single driver face per frame and returns pixel landmarks + head pose."""

    def __init__(self, config: PerceptionConfig) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._mp = mp
        model = ensure_model(config.model_path, config.model_url)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=config.min_detection_confidence,
            min_face_presence_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> FaceObservation | None:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing timestamps.
        ts_ms = max(int(timestamp_s * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(image, ts_ms)
        if not result.face_landmarks:
            return None
        landmarks = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=float)
        pitch = yaw = roll = 0.0
        if result.facial_transformation_matrixes:
            pitch, yaw, roll = rotation_to_euler_deg(result.facial_transformation_matrixes[0])
        return FaceObservation(landmarks=landmarks, pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceLandmarkDetector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
