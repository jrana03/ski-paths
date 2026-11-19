"""Tests for step 1.6: combining lens estimates, smoothing gravity, drawing the horizon."""

import numpy as np

from ski_paths.perception.calibration import combine_intrinsics, smooth_gravity
from ski_paths.rendering.debug import draw_gravity
from ski_paths.schemas import CameraIntrinsics, GravityEstimate


def test_combine_intrinsics_ignores_low_confidence_frames():
    good = [CameraIntrinsics(fx=500, fy=500, cx=320, cy=240, confidence=0.9) for _ in range(3)]
    bad = [CameraIntrinsics(fx=2000, fy=2000, cx=0, cy=0, confidence=0.05) for _ in range(4)]
    combined = combine_intrinsics(good + bad)
    assert combined.fx == 500 and combined.cx == 320


def _noisy_gravity(count=30, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(count):
        v = np.array([0.0, 1.0, 0.0]) + rng.normal(0, noise, 3)
        estimates.append(GravityEstimate(direction_camera=v / np.linalg.norm(v), confidence=0.8))
    return estimates


def test_smoothed_gravity_is_unit_length():
    """GravityEstimate.direction_camera is documented as a unit vector."""
    for estimate in smooth_gravity(_noisy_gravity()):
        length = np.linalg.norm(estimate.direction_camera)
        assert abs(length - 1.0) < 1e-6, f"Gravity has length {length:.4f}, not 1"


def test_smoothing_reduces_noise():
    raw = _noisy_gravity()
    truth = np.array([0.0, 1.0, 0.0])

    def mean_error(estimates):
        return np.mean([np.degrees(np.arccos(np.clip(e.direction_camera @ truth, -1, 1))) for e in estimates])

    assert mean_error(smooth_gravity(raw)) < mean_error(raw)


def test_level_camera_draws_horizon_through_center():
    """Gravity straight down (camera y) puts the horizon on the row through cy."""
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    intrinsics = CameraIntrinsics(fx=50, fy=50, cx=32, cy=24)
    result = draw_gravity(image, GravityEstimate(direction_camera=np.array([0.0, 1.0, 0.0])), intrinsics)
    assert result.shape == image.shape
    assert result[24, 2].any() and not result[5, 2].any()
