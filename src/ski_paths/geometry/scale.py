"""Estimate real-world scale from video alone. Learning step 2.3.

Scale is the factor that turns model units into meters:  meters = scale * model units.
"""

from __future__ import annotations

import numpy as np

PLAUSIBLE_SCALE = (0.2, 5.0)  # Metric depth models are rarely off by more than this


def scale_from_camera_height(planes: list, config: dict) -> float | None:
    """Compare the fitted camera height with a typical height.

    The camera sits at the origin, so its height above the plane is |offset|.
    """
    heights = [abs(p.offset) for p in planes if p is not None and abs(p.offset) > 1e-6]
    if not heights:
        return None
    # Median across frames resists a few bad plane fits. The result is in model units.
    measured = float(np.median(heights))
    # Optional boost: a known mount height beats the typical guess.
    known = (config.get("boosts") or {}).get("known_mount_height_m")
    true_height = float(known) if known else float(config["geometry"]["typical_camera_height_m"])
    return true_height / measured


def scale_from_skiers(tracks: list, depth_maps: list, intrinsics, config: dict) -> float | None:
    """Use the apparent height of other skiers as a measuring stick.

    Pseudocode:
        for each confident, fully visible skier box:
            expected distance = fx * typical_skier_height_m / box height
            measured distance = model depth at that skier
            store expected / measured
        return the median, or None if there are too few samples

    This needs tracked skiers, so add it in Milestone 4.
    """
    raise NotImplementedError("Step 4.4")


def combine_scale(candidates: list, config: dict) -> float:
    """Merge the available scale estimates for a shot.

    A known mount height (an optional boost) replaces the typical camera height,
    so it is handled by the caller passing it in config; here we only merge.
    Missing and implausible values are dropped; with nothing left, return 1.0
    (trust the metric depth model as it is).
    """
    low, high = PLAUSIBLE_SCALE
    # Median of the remaining candidates, again for robustness.
    usable = [c for c in candidates if c is not None and low <= c <= high]
    if not usable:
        return 1.0
    return float(np.median(usable))
