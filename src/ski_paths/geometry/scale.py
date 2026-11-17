"""Estimate real-world scale from video alone. Learning step 2.3."""

from __future__ import annotations


def scale_from_camera_height(planes: list, config: dict) -> float | None:
    """Compare the fitted camera height with a typical height.

    Pseudocode:
        measured = median of abs(plane offset) over the shot
        return typical_camera_height_m / measured
    """
    raise NotImplementedError("Step 2.3")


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

    Pseudocode:
        if a known mount height boost exists: prefer it
        drop missing and extreme values
        return the median of the rest, or 1.0 with a confidence penalty
    """
    raise NotImplementedError("Step 2.3")
