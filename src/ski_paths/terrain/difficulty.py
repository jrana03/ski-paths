"""Rate each patch of visible ground for a beginner skier. Learning steps 3.3 and 3.4.

These are transparent rules, not a trained model, so every color is
explainable. Tune the limits in the terrain section of configs/default.yaml.
"""

from __future__ import annotations

import numpy as np

from ..schemas import DifficultyLevel, TerrainDifficulty
from .grid import cell_centers, cells_at


def rate_beginner_difficulty(grid, config: dict) -> TerrainDifficulty:
    """Return TerrainDifficulty for a TerrainGrid with local slopes filled in. Step 3.3.

    Rules, in order (the first that applies wins):
    1. UNSEEN if the cell was not observed or its slope is unknown.
       Unknown ground must never look safe.
    2. RED if it is an obstacle or within obstacle_buffer_m of one.
    3. GREEN, YELLOW, ORANGE or RED by slope band.
    4. One level harder (up to RED) if roughness is above rough_snow_m.
    """
    settings = config["terrain"]
    bands = settings["beginner_slope_bands_deg"]
    shape = grid.observed.shape
    # Bands are in degrees, so convert the measured slopes before comparing.
    slope = np.degrees(grid.cell_slope_radians) if grid.cell_slope_radians is not None else np.full(shape, np.nan)
    # Missing roughness counts as smooth.
    rough = grid.cell_roughness_m if grid.cell_roughness_m is not None else np.zeros(shape)

    unseen = ~grid.observed | np.isnan(slope)
    # clearance_m is in meters, as is the buffer.
    near_obstacle = grid.static_obstacle | (grid.clearance_m < float(settings["obstacle_buffer_m"]))

    by_slope = np.full(shape, DifficultyLevel.RED, dtype=np.int64)
    by_slope[slope <= float(bands["orange"])] = DifficultyLevel.ORANGE
    by_slope[slope <= float(bands["yellow"])] = DifficultyLevel.YELLOW
    by_slope[slope <= float(bands["green"])] = DifficultyLevel.GREEN

    is_rough = np.nan_to_num(rough, nan=0.0) > float(settings["rough_snow_m"])
    # Adding a boolean adds 0 or 1, i.e. one level harder; np.minimum caps it at RED.
    levels = np.minimum(by_slope + is_rough, DifficultyLevel.RED)
    levels[near_obstacle] = DifficultyLevel.RED
    levels[unseen] = DifficultyLevel.UNSEEN

    # Boolean masks explaining why a cell got its color, each excluding higher-priority reasons.
    reasons = {
        "unseen": unseen,
        "near_obstacle": near_obstacle & ~unseen,
        "rough": is_rough & ~unseen & ~near_obstacle,
    }
    return TerrainDifficulty(levels=levels.astype(np.int64), reasons=reasons)


def smooth_difficulty_in_time(previous_grid, previous, grid, current, config: dict) -> TerrainDifficulty:
    """Reduce color flicker between frames. Step 3.4.

    The grid moves with the skier, so each current cell first finds the
    previous cell at the same spot on the snow. Then:
    - harder than before: switch at once (caution must not lag)
    - easier than before: switch only after easier_after_frames frames in a row
    - unseen now, or nothing to compare with: take the current rating
    """
    wait = int(config["terrain"].get("easier_after_frames", 3))
    levels = current.levels.copy()
    streak = np.zeros(levels.shape, dtype=np.int64)
    if previous is None or previous_grid is None:
        return TerrainDifficulty(levels=levels, reasons=current.reasons, easier_streak=streak)

    # Look up, for each current cell center, which previous-grid cell covers the same snow.
    rows, cols, inside = cells_at(previous_grid, cell_centers(grid).reshape(-1, 2))
    rows, cols, inside = rows.reshape(levels.shape), cols.reshape(levels.shape), inside.reshape(levels.shape)
    old_levels = np.full(levels.shape, DifficultyLevel.UNSEEN, dtype=np.int64)
    old_streak = np.zeros(levels.shape, dtype=np.int64)
    old_levels[inside] = previous.levels[rows[inside], cols[inside]]
    if previous.easier_streak is not None:
        old_streak[inside] = previous.easier_streak[rows[inside], cols[inside]]

    comparable = (old_levels != DifficultyLevel.UNSEEN) & (levels != DifficultyLevel.UNSEEN)
    changed = comparable & (levels != old_levels)
    easier = levels < old_levels

    # Cells that must wait keep their old color and count another frame.
    waited = old_streak + 1
    hold = changed & easier & (waited < wait)
    levels[hold] = old_levels[hold]
    streak[hold] = waited[hold]
    return TerrainDifficulty(levels=levels, reasons=current.reasons, easier_streak=streak)
