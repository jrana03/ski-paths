"""Fit the local snow surface and find downhill. Learning step 2.2.

Planes are written normal . X + offset = 0 in the camera frame (x right,
y down, z forward), with the normal pointing up out of the snow.
"""

from __future__ import annotations

import numpy as np

from ..schemas import GroundPlane, SceneClass
from .projection import pixel_to_ray

MAX_TILT_FROM_LEVEL_DEG = 30.0  # Ski runs are rarely steeper; steeper "ground" is probably a mistake
# POV footage faces down the hill, so the snow should not rise ahead of the camera.
# Downhill's forward (camera z) part must be at least this; slightly negative allows traverses.
MIN_DOWNHILL_FORWARD = -0.2


def depth_to_points(depth, mask, intrinsics, sample_count: int, seed: int = 0, max_depth_m: float = 25.0):
    """Return camera-frame 3D points (N x 3) for sampled snow pixels.

    Only nearby snow is used: the lower half of the image, closer than
    max_depth_m. Far snow is where monocular depth is least reliable, and it
    can pull the plane away from the snow right under the skier.
    """
    labels = mask.labels
    depth_m = depth.depth_m
    height = labels.shape[0]
    usable = (labels == SceneClass.SNOW) & np.isfinite(depth_m) & (depth_m > 0) & (depth_m < max_depth_m)
    usable[: height // 2] = False

    rows, cols = np.nonzero(usable)
    if len(rows) == 0:
        return np.empty((0, 3))
    if len(rows) > sample_count:
        chosen = np.random.default_rng(seed).choice(len(rows), sample_count, replace=False)
        rows, cols = rows[chosen], cols[chosen]

    rays = pixel_to_ray(np.stack([cols, rows], axis=1), intrinsics)
    # depth_m is distance along z, so stretch each ray until its z equals the depth.
    return rays * (depth_m[rows, cols] / rays[:, 2])[:, None]


def _plane_through(points):
    """Normal and offset of the plane through 3 points, or None if they are in a line."""
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    length = np.linalg.norm(normal)
    if length < 1e-9:
        return None
    normal /= length
    return normal, -normal @ points[0]


def _refit(points):
    """Least-squares plane: the normal is the direction of least spread (SVD)."""
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center)[2][-1]
    return normal, -normal @ center


def plausible_ground(normal, gravity_down) -> bool:
    """True if a plane could be the snow a POV skier is riding down.

    Two checks, both against gravity:
    - not tilted more than MAX_TILT_FROM_LEVEL_DEG from level
    - not rising ahead of the camera: downhill must not point back at the camera
    """
    normal = np.asarray(normal, dtype=np.float64)
    gravity_down = np.asarray(gravity_down, dtype=np.float64)
    if normal @ -gravity_down < 0:  # Orient the normal up before judging it
        normal = -normal
    if normal @ -gravity_down < np.cos(np.radians(MAX_TILT_FROM_LEVEL_DEG)):
        return False
    downhill, _ = downhill_from_gravity(normal, gravity_down)
    return downhill[2] >= MIN_DOWNHILL_FORWARD


def fit_ground_plane(points, gravity, config: dict, seed: int = 0) -> GroundPlane | None:
    """Fit a plane robustly using RANSAC.

    Returns None with too few points, or when the best plane is implausible
    (see plausible_ground). smooth_ground then holds the last good plane.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return None
    down = np.asarray(gravity.direction_camera, dtype=np.float64)
    up = -down
    iterations = int(config["geometry"]["ransac_iterations"])
    threshold = float(config["geometry"]["ransac_inlier_meters"])
    rng = np.random.default_rng(seed)

    best_inliers = None
    for _ in range(iterations):
        candidate = _plane_through(points[rng.choice(len(points), 3, replace=False)])
        if candidate is None:
            continue
        normal, offset = candidate
        if not plausible_ground(normal, down):
            continue
        inliers = np.abs(points @ normal + offset) < threshold
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers is None or best_inliers.sum() < 3:
        return None

    normal, offset = _refit(points[best_inliers])
    if normal @ up < 0:  # Make the normal point up, away from the snow
        normal, offset = -normal, -offset
    # The refit uses all inliers and can drift past the limits the candidates passed.
    if not plausible_ground(normal, down):
        return None
    downhill, slope = downhill_from_gravity(normal, down)
    return GroundPlane(
        normal_camera=normal,
        offset=float(offset),
        downhill_camera=downhill,
        slope_radians=slope,
        inlier_ratio=float(best_inliers.mean()),
    )


def downhill_from_gravity(normal, gravity):
    """Return (unit downhill direction, slope angle in radians).

    Downhill is gravity with the part along the normal removed, which leaves
    the part of gravity that runs along the snow. On flat ground almost
    nothing is left, so downhill is unreliable there.
    """
    normal = np.asarray(normal, dtype=np.float64)
    gravity = np.asarray(gravity, dtype=np.float64)
    along_snow = gravity - (gravity @ normal) * normal
    slope = float(np.arccos(np.clip(normal @ -gravity, -1.0, 1.0)))
    length = np.linalg.norm(along_snow)
    if length < 1e-9:
        return np.zeros(3), slope
    return along_snow / length, slope


def fit_local_slopes(points_ground, grid, config: dict) -> tuple:
    """Return slope and roughness for each grid cell, for the difficulty colors.

    A single plane gives one slope for the whole view, so the difficulty colors
    need local measurements.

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
    smoothing area. Step 3.2.
    """
    raise NotImplementedError("Step 3.2")


def smooth_ground(planes: list, strength: float = 0.7, min_inlier_ratio: float = 0.3) -> list:
    """Reduce jitter in fitted planes over time.

    Each output blends the previous output with the new plane. Planes with a
    high inlier ratio pull harder. Missing or poor planes (inlier ratio below
    min_inlier_ratio) hold the last good estimate instead.
    """
    smoothed = []
    current = None
    for plane in planes:
        good = plane is not None and plane.inlier_ratio >= min_inlier_ratio
        if current is None:
            current = plane if good else None
        elif good:
            pull = (1 - strength) * plane.inlier_ratio
            normal = (1 - pull) * current.normal_camera + pull * plane.normal_camera
            normal /= np.linalg.norm(normal)
            offset = (1 - pull) * current.offset + pull * plane.offset
            # Keep downhill on the new plane: remove any part along the normal.
            downhill = plane.downhill_camera - (plane.downhill_camera @ normal) * normal
            norm = np.linalg.norm(downhill)
            current = GroundPlane(
                normal_camera=normal,
                offset=float(offset),
                downhill_camera=downhill / norm if norm > 1e-9 else plane.downhill_camera,
                slope_radians=(1 - pull) * current.slope_radians + pull * plane.slope_radians,
                inlier_ratio=plane.inlier_ratio,
            )
        smoothed.append(current)
    # Frames before the first good plane borrow it.
    first_good = next((p for p in smoothed if p is not None), None)
    return [p if p is not None else first_good for p in smoothed]
