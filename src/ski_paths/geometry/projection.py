"""Convert between pixels, camera rays and ground points. Learning step 2.1.

Almost every overlay bug passes through here, so test this file thoroughly.
All functions take N x 2 or N x 3 arrays so whole batches are converted at once.
Lens distortion is ignored for now: GeoCalib's pinhole model has none.
"""

from __future__ import annotations

import numpy as np


def pixel_to_ray(pixels, intrinsics):
    """Return unit rays in the camera frame for N pixel positions (N x 2 -> N x 3)."""
    pixels = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    x = (pixels[:, 0] - intrinsics.cx) / intrinsics.fx
    y = (pixels[:, 1] - intrinsics.cy) / intrinsics.fy
    rays = np.stack([x, y, np.ones_like(x)], axis=1)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def camera_to_pixel(points_camera, intrinsics):
    """Return (pixels N x 2, valid N) for N camera-frame points.

    Points at or behind the camera (z <= 0) cannot be seen and are marked invalid.
    """
    points = np.atleast_2d(np.asarray(points_camera, dtype=np.float64))
    z = points[:, 2]
    valid = z > 1e-6
    safe_z = np.where(valid, z, 1.0)
    u = intrinsics.fx * points[:, 0] / safe_z + intrinsics.cx
    v = intrinsics.fy * points[:, 1] / safe_z + intrinsics.cy
    return np.stack([u, v], axis=1), valid


def intersect_ground(rays, ground):
    """Return (points N x 3, valid N): where camera rays strike the ground plane.

    The plane is normal . X + offset = 0 and every ray starts at the camera
    (the origin), so X = t * ray with t = -offset / (normal . ray).
    """
    rays = np.atleast_2d(np.asarray(rays, dtype=np.float64))
    normal = np.asarray(ground.normal_camera, dtype=np.float64)
    denominator = rays @ normal
    parallel = np.abs(denominator) < 1e-6
    t = -ground.offset / np.where(parallel, 1.0, denominator)
    valid = ~parallel & (t > 0)
    return rays * t[:, None], valid


def camera_to_ground(points_camera, pose):
    """Return ground-frame points: rotation * point + translation."""
    points = np.atleast_2d(np.asarray(points_camera, dtype=np.float64))
    return points @ pose.rotation.T + pose.translation


def ground_to_camera(points_ground, pose):
    """Return camera-frame points: inverse rotation * (point - translation)."""
    points = np.atleast_2d(np.asarray(points_ground, dtype=np.float64))
    # For a rotation matrix the inverse is the transpose; row vectors flip it again.
    return (points - pose.translation) @ pose.rotation
