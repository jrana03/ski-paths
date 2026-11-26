"""Convert between pixels, camera rays and ground points. Learning step 2.1.

Almost every overlay bug passes through here, so test this file thoroughly.
All functions take N x 2 or N x 3 arrays so whole batches are converted at once.

Lens distortion uses GeoCalib's one-parameter radial model. Wide action-camera
lenses bend straight lines, so a pixel near the edge of the image is really
further from the center than a pinhole camera would say. With normalized image
coordinates x = (u - cx) / fx and y = (v - cy) / fy:

    distorted = undistorted * (1 + k1 * r^2),   r^2 = x^2 + y^2 of the undistorted point

k1 < 0 is barrel distortion, typical of wide lenses. With no distortion
(intrinsics.distortion is None or k1 = 0) everything reduces to the pinhole model.
"""

from __future__ import annotations

import numpy as np


def radial_k1(intrinsics) -> float:
    """The lens's k1 distortion coefficient, or 0.0 for a pinhole camera."""
    if intrinsics.distortion is None or len(intrinsics.distortion) == 0:
        return 0.0
    return float(intrinsics.distortion[0])


def distort_normalized(x, y, k1):
    """Apply radial distortion to undistorted normalized coordinates."""
    factor = 1.0 + k1 * (x * x + y * y)
    return x * factor, y * factor


def undistort_normalized(x_d, y_d, k1, iterations: int = 20):
    """Invert distort_normalized.

    There is no exact formula, so solve it by fixed-point iteration: guess
    the undistorted point, measure its radius, divide the distortion back out,
    repeat. A handful of rounds converges for the mild k1 values GeoCalib reports.
    """
    if k1 == 0.0:
        return x_d, y_d
    x, y = x_d.copy(), y_d.copy()
    for _ in range(iterations):
        factor = 1.0 + k1 * (x * x + y * y)
        # Guard against a factor near zero at extreme corners, where the model breaks down.
        factor = np.where(np.abs(factor) < 1e-3, 1e-3, factor)
        x, y = x_d / factor, y_d / factor
    return x, y


def undistort_pixels(pixels, intrinsics):
    """Return where N pixels would land in a perfect pinhole image (N x 2 -> N x 2).

    Useful for OpenCV functions that assume no distortion, such as PnP.
    """
    pixels = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    x, y = undistort_normalized((pixels[:, 0] - intrinsics.cx) / intrinsics.fx,
                                (pixels[:, 1] - intrinsics.cy) / intrinsics.fy, radial_k1(intrinsics))
    return np.stack([x * intrinsics.fx + intrinsics.cx, y * intrinsics.fy + intrinsics.cy], axis=1)


def pixel_to_ray(pixels, intrinsics):
    """Return unit rays in the camera frame for N pixel positions (N x 2 -> N x 3)."""
    pixels = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    # Undo the pinhole projection: shift by the principal point, divide by focal length (pixels -> normalized image coordinates at z = 1).
    x_d = (pixels[:, 0] - intrinsics.cx) / intrinsics.fx
    y_d = (pixels[:, 1] - intrinsics.cy) / intrinsics.fy
    # Remove lens distortion so the ray points where the light really came from.
    x, y = undistort_normalized(x_d, y_d, radial_k1(intrinsics))
    rays = np.stack([x, y, np.ones_like(x)], axis=1)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def camera_to_pixel(points_camera, intrinsics):
    """Return (pixels N x 2, valid N) for N camera-frame points.

    Points at or behind the camera (z <= 0) cannot be seen and are marked invalid.
    """
    points = np.atleast_2d(np.asarray(points_camera, dtype=np.float64))
    z = points[:, 2]
    # Swap invalid depths for 1.0 so the division never produces inf or NaN; those rows are masked by valid anyway.
    valid = z > 1e-6
    safe_z = np.where(valid, z, 1.0)
    # Pinhole projection to normalized coordinates (x / z, y / z), then add the lens's distortion,
    # then scale to pixels: u = fx * x_d + cx, v = fy * y_d + cy.
    k1 = radial_k1(intrinsics)
    x_d, y_d = distort_normalized(points[:, 0] / safe_z, points[:, 1] / safe_z, k1)
    if k1 < 0:
        # Barrel distortion folds back on itself beyond r^2 = -1 / (3 k1): points that far out
        # are outside the lens's usable field of view, so they cannot be drawn reliably.
        r2 = (points[:, 0] / safe_z) ** 2 + (points[:, 1] / safe_z) ** 2
        valid = valid & (r2 < -1.0 / (3.0 * k1))
    u = intrinsics.fx * x_d + intrinsics.cx
    v = intrinsics.fy * y_d + intrinsics.cy
    return np.stack([u, v], axis=1), valid


def intersect_ground(rays, ground):
    """Return (points N x 3, valid N): where camera rays strike the ground plane.

    The plane is normal . X + offset = 0 and every ray starts at the camera
    (the origin), so X = t * ray with t = -offset / (normal . ray).
    """
    rays = np.atleast_2d(np.asarray(rays, dtype=np.float64))
    normal = np.asarray(ground.normal_camera, dtype=np.float64)
    # A ray nearly parallel to the plane never hits it; t <= 0 means the hit is behind the camera.
    denominator = rays @ normal
    parallel = np.abs(denominator) < 1e-6
    t = -ground.offset / np.where(parallel, 1.0, denominator)
    valid = ~parallel & (t > 0)
    return rays * t[:, None], valid


def camera_to_ground(points_camera, pose):
    """Return ground-frame points: rotation * point + translation."""
    points = np.atleast_2d(np.asarray(points_camera, dtype=np.float64))
    # Points are rows (N x 3), so R @ p becomes p @ R.T for the whole batch.
    return points @ pose.rotation.T + pose.translation


def ground_to_camera(points_ground, pose):
    """Return camera-frame points: inverse rotation * (point - translation)."""
    points = np.atleast_2d(np.asarray(points_ground, dtype=np.float64))
    # For a rotation matrix the inverse is the transpose; row vectors flip it again.
    return (points - pose.translation) @ pose.rotation
