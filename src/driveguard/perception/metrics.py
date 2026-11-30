"""Geometric features computed from face landmarks.

* EAR - Eye Aspect Ratio (Soukupova & Cech, 2016). Drops towards 0 when the eye closes.
* MAR - Mouth Aspect Ratio. Rises when the mouth opens wide (yawning).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from driveguard.perception.types import FaceObservation

# MediaPipe face-mesh indices, ordered p1..p6 as in the EAR paper:
# p1/p4 are the eye corners, (p2, p6) and (p3, p5) are vertical lid pairs.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
# Mouth corners and three vertical inner-lip pairs.
MOUTH_CORNERS = (61, 291)
MOUTH_VERTICAL = ((81, 178), (13, 14), (311, 402))


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """EAR for six eye points ``p1..p6`` given as an array of shape (6, 2)."""
    eye = np.asarray(eye, dtype=float)
    vertical = np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


def mouth_aspect_ratio(corners: np.ndarray, vertical_pairs: np.ndarray) -> float:
    """MAR = mean inner-lip opening / mouth width.

    ``corners`` has shape (2, 2); ``vertical_pairs`` has shape (k, 2, 2).
    """
    corners = np.asarray(corners, dtype=float)
    pairs = np.asarray(vertical_pairs, dtype=float)
    width = np.linalg.norm(corners[0] - corners[1])
    if width < 1e-6:
        return 0.0
    openings = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    return float(openings.mean() / width)


@dataclass(frozen=True)
class FrameFeatures:
    """Per-frame signals consumed by the fatigue monitor."""

    face_present: bool
    ear: float = 0.0
    mar: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    @classmethod
    def no_face(cls) -> FrameFeatures:
        return cls(face_present=False)


def compute_features(face: FaceObservation | None) -> FrameFeatures:
    if face is None:
        return FrameFeatures.no_face()
    pts = face.landmarks
    ear = 0.5 * (eye_aspect_ratio(pts[list(LEFT_EYE)]) + eye_aspect_ratio(pts[list(RIGHT_EYE)]))
    mar = mouth_aspect_ratio(
        pts[list(MOUTH_CORNERS)],
        np.stack([pts[list(pair)] for pair in MOUTH_VERTICAL]),
    )
    return FrameFeatures(
        face_present=True,
        ear=ear,
        mar=mar,
        pitch_deg=face.pitch_deg,
        yaw_deg=face.yaw_deg,
    )
