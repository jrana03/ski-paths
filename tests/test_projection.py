"""Geometry tests for step 2.1: pixels, rays and the ground plane."""

import numpy as np

from ski_paths.geometry.projection import (
    camera_to_ground,
    camera_to_pixel,
    ground_to_camera,
    intersect_ground,
    pixel_to_ray,
)
from ski_paths.schemas import CameraIntrinsics, CameraPose, GroundPlane

# fx and fy differ on purpose: real lenses and resized frames often have unequal values.
INTRINSICS = CameraIntrinsics(fx=500.0, fy=400.0, cx=320.0, cy=240.0)

# Flat snow 1.5 m below a level camera (camera y points down, so the snow is at y = 1.5).
FLAT_GROUND = GroundPlane(
    normal_camera=np.array([0.0, -1.0, 0.0]),
    offset=1.5,
    downhill_camera=np.array([0.0, 0.0, 1.0]),
    slope_radians=0.0,
    inlier_ratio=1.0,
)


def test_principal_point_ray_points_straight_ahead():
    ray = pixel_to_ray([[320.0, 240.0]], INTRINSICS)[0]
    assert np.allclose(ray, [0, 0, 1])


def test_camera_point_round_trips_through_pixel():
    """point -> pixel -> ray: the ray must point at the original point."""
    points = np.array([[1.0, 0.5, 4.0], [-2.0, 1.5, 10.0], [0.3, -0.7, 2.0]])
    pixels, valid = camera_to_pixel(points, INTRINSICS)
    assert valid.all()
    rays = pixel_to_ray(pixels, INTRINSICS)
    expected = points / np.linalg.norm(points, axis=1, keepdims=True)
    assert np.allclose(rays, expected, atol=1e-9), "Pixel and ray conversions disagree"


def test_points_behind_camera_are_invalid():
    _, valid = camera_to_pixel(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 2.0]]), INTRINSICS)
    assert valid.tolist() == [False, True]


def test_ray_intersects_known_ground_plane():
    """A ray 45 degrees down hits snow 1.5 m below at 1.5 m ahead."""
    ray = np.array([[0.0, 1.0, 1.0]]) / np.sqrt(2)
    points, valid = intersect_ground(ray, FLAT_GROUND)
    assert valid[0]
    assert np.allclose(points[0], [0.0, 1.5, 1.5])


def test_ray_parallel_to_ground_is_invalid():
    rays = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 1.0]])  # Sideways, and upward toward the sky
    _, valid = intersect_ground(rays / np.linalg.norm(rays, axis=1, keepdims=True), FLAT_GROUND)
    assert not valid.any()


def test_ground_and_camera_transforms_are_inverses():
    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    pose = CameraPose(rotation=rotation, translation=np.array([1.0, 2.0, 1.5]))
    points = np.array([[0.5, -1.0, 3.0], [2.0, 0.0, 0.0]])
    assert np.allclose(ground_to_camera(camera_to_ground(points, pose), pose), points)


# ----- Lens distortion --------------------------------------------------------------

WIDE = CameraIntrinsics(fx=500.0, fy=500.0, cx=640.0, cy=360.0, distortion=np.array([-0.15]))


def test_distorted_round_trip():
    """point -> distorted pixel -> ray must still point at the point, including near the edges."""
    points = np.array([[0.0, 0.0, 5.0], [3.0, 1.0, 5.0], [-4.0, -2.0, 5.0]])
    pixels, valid = camera_to_pixel(points, WIDE)
    assert valid.all()
    rays = pixel_to_ray(pixels, WIDE)
    assert np.allclose(rays, points / np.linalg.norm(points, axis=1, keepdims=True), atol=1e-6)


def test_barrel_distortion_pulls_edges_inward():
    """A wide lens (k1 < 0) draws an off-center point closer to the image center than a pinhole would."""
    point = np.array([[3.0, 0.0, 5.0]])
    pinhole = CameraIntrinsics(fx=500.0, fy=500.0, cx=640.0, cy=360.0)
    u_pinhole = camera_to_pixel(point, pinhole)[0][0, 0]
    u_wide = camera_to_pixel(point, WIDE)[0][0, 0]
    assert 640 < u_wide < u_pinhole


def test_center_pixel_is_unaffected_by_distortion():
    assert np.allclose(pixel_to_ray([[640.0, 360.0]], WIDE)[0], [0, 0, 1])
