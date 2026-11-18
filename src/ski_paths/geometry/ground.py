"""Fit the local snow surface and find downhill. Learning step 2.2."""

from __future__ import annotations


def depth_to_points(depth, mask, intrinsics, sample_count: int):
    """Return camera-frame 3D points for sampled snow pixels.

    Pseudocode:
        choose snow pixels in the lower and middle image, up to sample_count
        rays = pixel_to_ray(pixels, intrinsics)
        scale each ray so that its z equals the pixel's depth
        return the 3D points
    """
    raise NotImplementedError("Step 2.2")


def fit_ground_plane(points, gravity, config: dict):
    """Fit a plane robustly using RANSAC.

    Pseudocode:
        repeat ransac_iterations times:
            choose 3 random points and calculate their plane
            discard it if its tilt relative to gravity is implausible
            count points within ransac_inlier_meters
            keep the plane with the most inliers
        refit the best plane to all of its inliers
        make its normal point opposite gravity
    """
    raise NotImplementedError("Step 2.2")


def downhill_from_gravity(normal, gravity):
    """Return the downhill direction and slope angle.

    Pseudocode:
        downhill = gravity - (gravity . normal) * normal
        slope = angle between normal and the upward direction, -gravity
        return normalize(downhill), slope

    If slope is nearly zero, downhill is unreliable: lower confidence.
    """
    raise NotImplementedError("Step 2.2")


def fit_local_slopes(points_ground, grid, config: dict) -> tuple:
    """Return slope and roughness for each grid cell, for the terrain view.

    A single plane gives one slope for the whole view, so the terrain view
    needs local measurements.

    Pseudocode:
        for each grid cell:
            collect snow points within slope_smoothing_m of the cell center
            if there are too few points: mark slope unknown
            otherwise:
                fit a small plane to those points
                slope = angle between that plane's normal and up
                roughness = spread of the points around that plane
        return slope and roughness arrays

    Monocular depth is noisy close up and far away, so expect to tune the
    smoothing area. Step 3.7.
    """
    raise NotImplementedError("Step 3.7")


def smooth_ground(planes: list) -> list:
    """Reduce jitter in fitted planes over time.

    Pseudocode:
        smooth normals and offsets with a short filter
        weight frames by inlier ratio
        hold the last good estimate through brief bad frames
    """
    raise NotImplementedError("Step 2.5")
