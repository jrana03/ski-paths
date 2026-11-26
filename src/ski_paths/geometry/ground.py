"""Fit the local snow surface and find downhill. Learning step 2.2.

Planes are written normal . X + offset = 0 in the camera frame (x right,
y down, z forward), with the normal pointing up out of the snow.
"""

from __future__ import annotations

import numpy as np

from ..schemas import GroundPlane, SceneClass
from .projection import pixel_to_ray

# Defaults for the plane checks; configs/default.yaml (geometry section) overrides them.
# Steep backcountry lines reach 40 degrees or more, so only reject what no one skis.
MAX_TILT_FROM_LEVEL_DEG = 45.0
# Downhill's forward (camera z) part. 1 = facing straight downhill, 0 = crossing the slope
# sideways, -1 = facing straight uphill. Skiers cross slopes all the time, so only reject
# planes whose downhill points clearly back at the camera. -0.3 was chosen on dev clips:
# looser values let in reversed planes from depth errors, stricter ones reject real traverses.
MIN_DOWNHILL_FORWARD = -0.3


def depth_to_points(depth, mask, intrinsics, sample_count: int, seed: int = 0, max_depth_m: float = 25.0,
                    skip_top_fraction: float = 0.5):
    """Return camera-frame 3D points (N x 3) for sampled snow pixels.

    By default only nearby snow is used: the lower half of the image, closer
    than max_depth_m. Far snow is where monocular depth is least reliable, and
    it can pull the plane away from the snow right under the skier. The terrain
    map (step 3.2) relaxes both limits because it needs points further ahead.
    """
    labels = mask.labels
    depth_m = depth.depth_m
    height = labels.shape[0]
    # Boolean height x width mask of snow pixels with a sensible depth.
    usable = (labels == SceneClass.SNOW) & np.isfinite(depth_m) & (depth_m > 0) & (depth_m < max_depth_m)
    usable[: int(height * skip_top_fraction)] = False

    # Randomly subsample so RANSAC cost stays fixed; the seed makes results repeatable.
    rows, cols = np.nonzero(usable)
    if len(rows) == 0:
        return np.empty((0, 3))
    if len(rows) > sample_count:
        chosen = np.random.default_rng(seed).choice(len(rows), sample_count, replace=False)
        rows, cols = rows[chosen], cols[chosen]

    # pixel_to_ray wants (u, v) = (column, row) order.
    rays = pixel_to_ray(np.stack([cols, rows], axis=1), intrinsics)
    # depth_m is distance along z, so stretch each ray until its z equals the depth.
    return rays * (depth_m[rows, cols] / rays[:, 2])[:, None]


def _plane_through(points):
    """Normal and offset of the plane through 3 points, or None if they are in a line."""
    # The cross product of two edges is perpendicular to the triangle; near zero length means the points are collinear.
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    length = np.linalg.norm(normal)
    if length < 1e-9:
        return None
    normal /= length
    return normal, -normal @ points[0]


def _refit(points):
    """Least-squares plane: the normal is the direction of least spread (SVD)."""
    # SVD (singular value decomposition) of the centered points: the last row of Vt
    # is the direction in which the points vary least, i.e. the plane normal.
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center)[2][-1]
    return normal, -normal @ center


def plausible_ground(normal, gravity_down, max_tilt_deg: float = MAX_TILT_FROM_LEVEL_DEG,
                     min_downhill_forward: float = MIN_DOWNHILL_FORWARD) -> bool:
    """True if a plane could be the snow a POV skier is riding down.

    Two checks, both against gravity:
    - not tilted more than max_tilt_deg from level
    - not clearly rising ahead of the camera: downhill's forward part is at least
      min_downhill_forward (crossing a slope sideways is fine)
    """
    normal = np.asarray(normal, dtype=np.float64)
    gravity_down = np.asarray(gravity_down, dtype=np.float64)
    if normal @ -gravity_down < 0:  # Orient the normal up before judging it
        normal = -normal
    if normal @ -gravity_down < np.cos(np.radians(max_tilt_deg)):
        return False
    downhill, _ = downhill_from_gravity(normal, gravity_down)
    return downhill[2] >= min_downhill_forward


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
    max_tilt = float(config["geometry"].get("max_ground_tilt_deg", MAX_TILT_FROM_LEVEL_DEG))
    min_forward = float(config["geometry"].get("min_downhill_forward", MIN_DOWNHILL_FORWARD))
    rng = np.random.default_rng(seed)

    # RANSAC (random sample consensus): repeatedly fit a plane to 3 random points,
    # count points within threshold meters of it, and keep the plane with the most inliers.
    best_inliers = None
    for _ in range(iterations):
        candidate = _plane_through(points[rng.choice(len(points), 3, replace=False)])
        if candidate is None:
            continue
        normal, offset = candidate
        if not plausible_ground(normal, down, max_tilt, min_forward):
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
    if not plausible_ground(normal, down, max_tilt, min_forward):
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
    # Project gravity onto the plane by removing its component along the unit normal.
    along_snow = gravity - (gravity @ normal) * normal
    # The angle between the normal and true up equals the angle of the surface from level.
    slope = float(np.arccos(np.clip(normal @ -gravity, -1.0, 1.0)))
    length = np.linalg.norm(along_snow)
    if length < 1e-9:
        return np.zeros(3), slope
    return along_snow / length, slope


def ground_up(grid) -> np.ndarray:
    """Straight up (against gravity) written in the ground frame.

    The ground frame's z axis is the fitted plane's normal, not true up: on a
    slope it leans downhill. Downhill is +y, so true up leans back toward -y
    by the overall slope angle.
    """
    s = grid.slope_radians
    return np.array([0.0, -np.sin(s), np.cos(s)])


def fit_local_slopes(points_ground, grid, config: dict) -> tuple:
    """Return (slope radians, roughness meters) for each grid cell. Step 3.2.

    A single plane gives one slope for the whole view, so the difficulty colors
    need local measurements. For each observed cell, the snow points within
    slope_smoothing_m of its center get their own small plane:
    - slope = angle between that plane's normal and true up
    - roughness = spread (standard deviation) of the points around that plane
    Cells with fewer than min_points_per_cell points, or unobserved cells, are NaN.

    Monocular depth is noisy close up and far away, so expect to tune the
    smoothing area.
    """
    from scipy.spatial import cKDTree

    from ..terrain.grid import cell_centers

    settings = config["terrain"]
    radius = float(settings["slope_smoothing_m"])
    min_points = int(settings.get("min_points_per_cell", 12))
    shape = grid.observed.shape
    slopes = np.full(shape, np.nan)
    roughness = np.full(shape, np.nan)

    points = np.asarray(points_ground, dtype=np.float64)
    if len(points) < min_points:
        return slopes, roughness
    up = ground_up(grid)
    # A k-d tree over ground xy makes "all points within radius" queries fast.
    tree = cKDTree(points[:, :2])
    centers = cell_centers(grid)

    # Fit a small plane per observed cell, using the same SVD trick as _refit.
    for r, c in zip(*np.nonzero(grid.observed)):
        nearby = tree.query_ball_point(centers[r, c], radius)
        if len(nearby) < min_points:
            continue
        patch = points[nearby]
        center = patch.mean(axis=0)
        normal = np.linalg.svd(patch - center, full_matrices=False)[2][-1]
        # The SVD normal can point up or down; abs() makes the angle the same either way.
        slopes[r, c] = np.arccos(np.clip(abs(normal @ up), 0.0, 1.0))
        # Signed distances of the patch points from their local plane.
        roughness[r, c] = np.std((patch - center) @ normal)
    return slopes, roughness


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
            # An exponential moving average whose step size grows with the new plane's inlier ratio.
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
