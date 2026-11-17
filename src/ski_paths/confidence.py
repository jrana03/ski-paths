"""Decide how much to trust each frame and how visible the overlay should be.

Learning steps 2.6 (first version) and 6.1 (full version).
The core promise of the project: hard footage produces a faded overlay, never
a confidently wrong path.
"""

from __future__ import annotations

from .schemas import ConfidenceReport


def score_frame(scene_mask, geometry, previous_geometry, config: dict) -> ConfidenceReport:
    """Combine independent warning signs into one score from 0 to 1.

    Pseudocode:
        snow = fraction of the lower image labeled snow
        fit = ground plane inlier ratio
        motion = camera tracking quality
        stability = how little ground and gravity jumped since the last frame
        gravity = gravity model confidence
        overall = cautious combination, such as the minimum or a weighted minimum
        return overall with every component kept for debugging
    """
    raise NotImplementedError("Step 2.6")


def overlay_opacity(report: ConfidenceReport, config: dict) -> float:
    """Convert confidence into overlay opacity.

    Pseudocode:
        if overall is below hide_below: return 0
        if overall is above fade_start: return 1
        otherwise interpolate linearly between them
    """
    raise NotImplementedError("Step 2.6")
