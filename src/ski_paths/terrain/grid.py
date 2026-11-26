"""Build a bird's-eye map of the slope ahead. Learning step 3.1.

The grid lives on the snow in the ground frame (x across the hill, y downhill,
z up). Rows run forward, the way the camera faces; columns run to the right.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..geometry.projection import camera_to_pixel, ground_to_camera
from ..schemas import SceneClass, TerrainGrid

OBSTACLE_CLASSES = (SceneClass.TREE, SceneClass.ROCK, SceneClass.FENCE_OR_POLE)


def right_of(forward_xy):
    """The ground-frame direction 90 degrees to the right of forward_xy."""
    return np.array([forward_xy[1], -forward_xy[0]])


def cell_centers(grid) -> np.ndarray:
    """Ground-frame xy of every cell center: rows x cols x 2."""
    rows, cols = grid.observed.shape
    # Broadcasting rows x 1 x 1 against 1 x cols x 1 builds every cell center at once.
    r = np.arange(rows)[:, None, None]
    c = np.arange(cols)[None, :, None]
    step = grid.cell_size_m
    return grid.origin_xy_m + r * step * grid.forward_xy + c * step * right_of(grid.forward_xy)


def cells_at(grid, points_xy) -> tuple:
    """Return (rows, cols, inside) for ground-frame points: which cell each lands in."""
    # Dot products with the grid's unit axes give distances along each axis, then round to cell indices.
    relative = np.asarray(points_xy, dtype=np.float64) - grid.origin_xy_m
    rows = np.round(relative @ grid.forward_xy / grid.cell_size_m).astype(int)
    cols = np.round(relative @ right_of(grid.forward_xy) / grid.cell_size_m).astype(int)
    n_rows, n_cols = grid.observed.shape
    inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    return rows, cols, inside


def camera_forward_xy(pose) -> np.ndarray:
    """The camera's viewing direction flattened onto the snow, as a ground-frame unit 2-vector."""
    # The camera looks along its own +z; rotate that into the ground frame and drop the height.
    forward = pose.rotation @ np.array([0.0, 0.0, 1.0])
    flat = forward[:2]
    length = np.linalg.norm(flat)
    return flat / length if length > 1e-6 else np.array([0.0, 1.0])


def build_local_grid(scene_mask, geometry, config: dict) -> TerrainGrid:
    """Return a TerrainGrid covering the slope ahead of the skier.

    Each cell center is projected into the image and takes the label it lands on:
    - snow: observed, open
    - tree, rock or fence: observed, obstacle
    - anything else (sky, a person, the skier's own body, off-screen, behind
      the camera): unobserved

    A cell hidden behind a tree lands on the tree and is marked as an obstacle.
    That is wrong but cautious, which is the right way to be wrong here.
    """
    settings = config["terrain"]
    step = float(settings["cell_size_m"])
    # Grid size in cells = size in meters / cell size in meters.
    n_rows = int(round(float(settings["grid_length_m"]) / step))
    n_cols = int(round(float(settings["grid_width_m"]) / step))

    forward = camera_forward_xy(geometry.pose)
    right = right_of(forward)
    position = geometry.pose.translation[:2]
    # Cell (0, 0) is half a cell ahead of the skier, at the grid's left edge.
    origin = position + 0.5 * step * forward - (n_cols - 1) / 2 * step * right

    # indexing="ij" makes the arrays rows x cols, matching image-style indexing.
    rows, cols = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    centers = origin + rows[..., None] * step * forward + cols[..., None] * step * right
    points_ground = np.column_stack([centers.reshape(-1, 2), np.zeros(n_rows * n_cols)])

    # Ground -> camera -> pixel, then read the segmentation label under each cell center.
    pixels, valid = camera_to_pixel(ground_to_camera(points_ground, geometry.pose), geometry.intrinsics)
    labels = scene_mask.labels
    height, width = labels.shape
    u = np.round(pixels[:, 0]).astype(int)
    v = np.round(pixels[:, 1]).astype(int)
    on_screen = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    # -1 marks cells that project off screen or behind the camera.
    seen_label = np.full(len(u), -1)
    seen_label[on_screen] = labels[v[on_screen], u[on_screen]]
    seen_label = seen_label.reshape(n_rows, n_cols)

    obstacle = np.isin(seen_label, OBSTACLE_CLASSES)
    observed = obstacle | (seen_label == SceneClass.SNOW)
    if obstacle.any():
        # Euclidean distance transform: for each non-obstacle cell, the distance in cells
        # to the nearest obstacle cell, multiplied by step to get meters.
        clearance = distance_transform_edt(~obstacle) * step
    else:
        clearance = np.full(obstacle.shape, np.inf)

    # Rotate downhill from the camera frame into the ground frame and keep a unit xy direction.
    downhill = geometry.pose.rotation @ geometry.ground.downhill_camera
    downhill_xy = downhill[:2] / max(np.linalg.norm(downhill[:2]), 1e-9)
    return TerrainGrid(
        origin_xy_m=origin,
        forward_xy=forward,
        cell_size_m=step,
        static_obstacle=obstacle,
        observed=observed,
        clearance_m=clearance,
        slope_radians=float(geometry.ground.slope_radians),
        downhill_xy=downhill_xy,
    )
