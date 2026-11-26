"""Draw the difficulty colors on the snow. Step 3.5."""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry.projection import camera_to_pixel, ground_to_camera
from ..schemas import DifficultyLevel, SceneClass
from ..terrain.grid import cell_centers, right_of

LEVEL_COLORS_RGB = {
    DifficultyLevel.GREEN: (40, 190, 70),
    DifficultyLevel.YELLOW: (250, 215, 40),
    DifficultyLevel.ORANGE: (250, 130, 30),
    DifficultyLevel.RED: (225, 35, 35),
}

LEGEND_TEXT = {
    DifficultyLevel.GREEN: "Comfortable",
    DifficultyLevel.YELLOW: "Take care",
    DifficultyLevel.ORANGE: "Challenging",
    DifficultyLevel.RED: "Avoid",
}


def draw_difficulty_layers(image, grid, difficulty, geometry, scene_mask, opacity: float, layer_opacity: float = 0.45):
    """Paint the visible snow with each cell's difficulty color.

    Each colored cell's four corners are projected into the image and filled.
    Only snow pixels are painted, so colors never cover trees, people, sky or
    the filming skier's own body, even where a cell's outline overlaps them.
    """
    # Final blend weight: the base layer opacity scaled by frame confidence.
    strength = layer_opacity * opacity
    if strength <= 0:
        return image
    height, width = image.shape[:2]
    # Half-cell offsets along the grid axes, in meters, used to build each cell's corners.
    half = grid.cell_size_m / 2
    forward, right = grid.forward_xy * half, right_of(grid.forward_xy) * half
    centers = cell_centers(grid)

    layer = np.zeros_like(image)
    # painted records which pixels any cell polygon covered (1) so blending can be limited to them.
    painted = np.zeros((height, width), dtype=np.uint8)
    for level, color in LEVEL_COLORS_RGB.items():
        rows, cols = np.nonzero(difficulty.levels == level)
        if len(rows) == 0:
            continue
        c = centers[rows, cols]
        corners = np.stack([c - forward - right, c - forward + right, c + forward + right, c + forward - right], axis=1)
        # corners is cells x 4 x 2; flatten to (cells * 4) x 3 ground points with z = 0 (on the snow).
        flat = np.column_stack([corners.reshape(-1, 2), np.zeros(len(rows) * 4)])
        pixels, valid = camera_to_pixel(ground_to_camera(flat, geometry.pose), geometry.intrinsics)
        pixels, valid = pixels.reshape(-1, 4, 2), valid.reshape(-1, 4).all(axis=1)
        # Skip cells that project absurdly far off-screen (points just in front of the camera).
        sane = valid & (np.abs(pixels).max(axis=(1, 2)) < 4 * max(width, height))
        # cv2.fillPoly wants int32 pixel polygons.
        polygons = [np.round(p).astype(np.int32) for p in pixels[sane]]
        if polygons:
            cv2.fillPoly(layer, polygons, color)
            cv2.fillPoly(painted, polygons, 1)

    paint = (painted == 1) & (scene_mask.labels == SceneClass.SNOW)
    out = image.astype(np.float32)
    out[paint] = (1 - strength) * out[paint] + strength * layer[paint]
    return out.round().astype(np.uint8)


def draw_difficulty_legend(image):
    """Draw a small key in the top-left corner explaining each color for a beginner."""
    out = image.copy()
    # Scale sizes relative to a 720-pixel-tall frame so the legend looks the same at any resolution.
    scale = max(out.shape[0] / 720, 0.4)
    box, gap = int(18 * scale), int(8 * scale)
    x0, y0 = int(16 * scale), int(16 * scale)
    panel_h = 4 * (box + gap) + gap + int(26 * scale)
    panel_w = int(190 * scale)
    # Darken the panel background to 45% brightness so white text stays readable.
    region = out[y0 - gap:y0 - gap + panel_h, x0 - gap:x0 - gap + panel_w].astype(np.float32)
    out[y0 - gap:y0 - gap + panel_h, x0 - gap:x0 - gap + panel_w] = (region * 0.45).astype(np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, "Beginner terrain", (x0, y0 + int(14 * scale)), font, 0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    y = y0 + int(26 * scale)
    for level, color in LEVEL_COLORS_RGB.items():
        cv2.rectangle(out, (x0, y), (x0 + box, y + box), color, -1)
        cv2.putText(out, LEGEND_TEXT[level], (x0 + box + gap, y + box - int(4 * scale)), font,
                    0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA)
        y += box + gap
    return out
