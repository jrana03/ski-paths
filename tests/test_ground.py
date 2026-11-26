"""Tests for steps 2.2 and 2.5: fitting the snow, finding downhill, smoothing over time."""

import numpy as np

from ski_paths.geometry.ground import downhill_from_gravity, fit_ground_plane, plausible_ground, smooth_ground
from ski_paths.schemas import GravityEstimate, GroundPlane

GRAVITY_LEVEL = np.array([0.0, 1.0, 0.0])  # Level camera: gravity points along camera +y


def tilted_plane(slope_deg):
    """Snow 1.5 m below the camera. Positive slopes drop away as you look forward (z)."""
    s = np.radians(slope_deg)
    normal = np.array([0.0, -np.cos(s), np.sin(s)])  # Up out of the snow, leaning downhill
    return normal, 1.5


def sample_plane(normal, offset, count, rng):
    u = np.cross(normal, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    a, b = rng.uniform(-10, 10, (2, count))
    return -offset * normal + a[:, None] * u + b[:, None] * v


def plane(inlier_ratio, normal=(0.0, -1.0, 0.0), offset=1.5):
    """A GroundPlane for tests: flat snow below a level camera by default."""
    return GroundPlane(np.array(normal), offset, np.array([0.0, 0.0, 1.0]), 0.0, inlier_ratio)


def test_ransac_recovers_plane_despite_outliers(config):
    rng = np.random.default_rng(0)
    normal, offset = tilted_plane(20)
    inliers = sample_plane(normal, offset, 700, rng) + rng.normal(0, 0.02, (700, 3))
    outliers = rng.uniform(-10, 10, (300, 3))
    config = {**config, "geometry": {"ransac_iterations": 200, "ransac_inlier_meters": 0.15}}

    plane_fit = fit_ground_plane(np.vstack([inliers, outliers]), GravityEstimate(GRAVITY_LEVEL, 1.0), config)

    assert np.degrees(np.arccos(abs(plane_fit.normal_camera @ normal))) < 1.0
    assert abs(plane_fit.offset - offset) < 0.05
    assert plane_fit.normal_camera @ -GRAVITY_LEVEL > 0, "Normal should point up, out of the snow"
    assert abs(np.degrees(plane_fit.slope_radians) - 20) < 1.0


def test_downhill_runs_along_snow_and_with_gravity():
    normal, _ = tilted_plane(20)
    downhill, slope = downhill_from_gravity(normal, GRAVITY_LEVEL)
    assert abs(downhill @ normal) < 1e-9, "Downhill must lie in the snow surface"
    assert downhill @ GRAVITY_LEVEL > 0, "Downhill must point the way gravity pulls"
    assert abs(np.degrees(slope) - 20) < 1e-6


def test_smooth_ground_holds_through_bad_frame():
    planes = [plane(0.9), plane(0.05, normal=(1.0, 0.0, 0.0), offset=9.0), plane(0.9)]
    smoothed = smooth_ground(planes)
    assert len(smoothed) == 3
    assert np.allclose(smoothed[1].normal_camera, [0, -1, 0]), "A poor fit should not move the ground"
    assert smoothed[1].offset == 1.5


def test_snow_rising_ahead_is_rejected():
    """POV footage faces downhill: a plane that climbs ahead of the camera is a depth error."""
    falling, _ = tilted_plane(20)
    rising, _ = tilted_plane(-20)
    assert plausible_ground(falling, GRAVITY_LEVEL)
    assert not plausible_ground(rising, GRAVITY_LEVEL)


def test_too_steep_is_rejected_even_after_refit(config):
    """Every point lies on a 50 degree slope, so the refit cannot escape the 45 degree limit."""
    rng = np.random.default_rng(1)
    normal, offset = tilted_plane(50)
    points = sample_plane(normal, offset, 500, rng)
    config = {**config, "geometry": {"ransac_iterations": 100, "ransac_inlier_meters": 0.15}}
    assert fit_ground_plane(points, GravityEstimate(GRAVITY_LEVEL, 1.0), config) is None


def test_crossing_a_steep_slope_is_plausible():
    """A 35 degree slope falling away to the right (the skier is traversing) must be accepted."""
    s = np.radians(35)
    normal = np.array([np.sin(s), -np.cos(s), 0.0])  # Leans right, toward downhill
    assert plausible_ground(normal, GRAVITY_LEVEL)
