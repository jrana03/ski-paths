"""Convert between pixels, camera rays and ground points. Learning step 2.1.

Almost every overlay bug passes through here, so test this file thoroughly.
"""

from __future__ import annotations


def pixel_to_ray(pixels, intrinsics):
    """Return unit rays in the camera frame for N pixel positions.

    Pseudocode:
        remove lens distortion if it is known
        x = (u - cx) / fx
        y = (v - cy) / fy
        ray = normalize([x, y, 1])
    """
    raise NotImplementedError("Step 2.1")


def camera_to_pixel(points_camera, intrinsics):
    """Return pixels for N camera-frame points.

    Pseudocode:
        mark points behind the camera (z <= 0) as invalid
        u = fx * x / z + cx
        v = fy * y / z + cy
        apply lens distortion if it is known
    """
    raise NotImplementedError("Step 2.1")


def intersect_ground(rays, ground):
    """Return where camera rays strike the ground plane.

    Pseudocode:
        t = -ground.offset / (ground.normal . ray)
        mark rays nearly parallel to the plane, or with t <= 0, as invalid
        return ray * t
    """
    raise NotImplementedError("Step 2.1")


def camera_to_ground(points_camera, pose):
    """Pseudocode: return pose.rotation * point + pose.translation."""
    raise NotImplementedError("Step 2.1")


def ground_to_camera(points_ground, pose):
    """Pseudocode: return inverse rotation * (point - pose.translation)."""
    raise NotImplementedError("Step 2.1")
