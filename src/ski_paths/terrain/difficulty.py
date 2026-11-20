"""Rate each patch of visible ground for a beginner skier. Learning steps 3.3 and 3.4.

These are transparent rules, not a trained model, so every color is
explainable. Tune the limits in the terrain section of configs/default.yaml.
"""

from __future__ import annotations


def rate_beginner_difficulty(grid, config: dict):
    """Return TerrainDifficulty for a TerrainGrid with local slopes filled in. Step 3.3.

    Pseudocode:
        bands = beginner_slope_bands_deg
        for each cell:
            if not observed, or slope unknown: UNSEEN
            elif obstacle, or clearance < obstacle_buffer_m: RED
            else:
                level = GREEN, YELLOW, ORANGE or RED by slope band
                if roughness > rough_snow_m: raise level by one, up to RED
        store which rule decided each cell, for debugging
        return TerrainDifficulty
    """
    raise NotImplementedError("Step 3.3")


def smooth_difficulty_in_time(previous, current, config: dict):
    """Reduce color flicker between frames. Step 3.4.

    Pseudocode:
        carry previous levels into the current grid using camera motion
        change a cell's level only if the new level persists for a few frames
        always switch immediately toward a harder level, for caution
    """
    raise NotImplementedError("Step 3.4")
