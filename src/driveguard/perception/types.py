from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceObservation:
    """One detected face in one frame.

    ``landmarks`` holds the 478 MediaPipe face-mesh points in *pixel* units
    (shape ``(N, 2)``) so that distance ratios are not distorted by the image
    aspect ratio. Head angles are in degrees.
    """

    landmarks: np.ndarray
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
