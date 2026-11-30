import math

import numpy as np
import pytest

from driveguard.perception.detector import rotation_to_euler_deg
from driveguard.perception.metrics import (
    LEFT_EYE,
    MOUTH_CORNERS,
    MOUTH_VERTICAL,
    RIGHT_EYE,
    compute_features,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)
from driveguard.perception.types import FaceObservation


def make_eye(width: float, height: float) -> np.ndarray:
    # p1..p6: corners at x=0 and x=width, lids at +-height/2
    return np.array(
        [
            [0, 0],
            [width / 3, -height / 2],
            [2 * width / 3, -height / 2],
            [width, 0],
            [2 * width / 3, height / 2],
            [width / 3, height / 2],
        ]
    )


def test_ear_matches_height_over_width():
    assert eye_aspect_ratio(make_eye(30, 9)) == pytest.approx(0.3)


def test_ear_closed_eye_is_zero():
    assert eye_aspect_ratio(make_eye(30, 0)) == pytest.approx(0.0)


def test_ear_degenerate_width_is_safe():
    assert eye_aspect_ratio(np.zeros((6, 2))) == 0.0


def test_mar_open_vs_closed():
    corners = np.array([[0, 0], [50, 0]])
    closed = np.array([[[10, 0], [10, 1]], [[25, 0], [25, 1]], [[40, 0], [40, 1]]])
    yawn = np.array([[[10, -20], [10, 20]], [[25, -25], [25, 25]], [[40, -20], [40, 20]]])
    assert mouth_aspect_ratio(corners, closed) == pytest.approx(0.02)
    assert mouth_aspect_ratio(corners, yawn) > 0.8


def test_compute_features_from_landmarks():
    pts = np.zeros((478, 2))
    for idx, offset in ((LEFT_EYE, 300.0), (RIGHT_EYE, 100.0)):
        pts[list(idx)] = make_eye(30, 9) + [offset, 100]
    pts[list(MOUTH_CORNERS)] = [[175, 250], [225, 250]]
    for x, (a, b) in zip((185, 200, 215), MOUTH_VERTICAL, strict=True):
        pts[a] = [x, 245]
        pts[b] = [x, 255]
    f = compute_features(FaceObservation(landmarks=pts, pitch_deg=5.0, yaw_deg=-3.0))
    assert f.face_present
    assert f.ear == pytest.approx(0.3)
    assert f.mar == pytest.approx(0.2)
    assert (f.pitch_deg, f.yaw_deg) == (5.0, -3.0)


def test_compute_features_without_face():
    assert compute_features(None).face_present is False


@pytest.mark.parametrize("axis,expected_index", [("x", 0), ("y", 1), ("z", 2)])
def test_rotation_to_euler(axis, expected_index):
    a = math.radians(25)
    c, s = math.cos(a), math.sin(a)
    rot = {
        "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }[axis]
    angles = rotation_to_euler_deg(np.array(rot))
    for i, value in enumerate(angles):
        assert value == pytest.approx(25.0 if i == expected_index else 0.0, abs=1e-6)
