"""Treat predicted skiers as moving obstacles. Learning step 5.6."""

from __future__ import annotations


class MovingObstacles:
    def __init__(self, predictions: list, style_weights: dict):
        """Pseudocode: store predictions and the style's skier clearance."""
        raise NotImplementedError("Step 5.6")

    def blocks(self, xy_m, time_s: float) -> bool:
        """Return whether a position is unsafe at a given time.

        Pseudocode:
            for each prediction:
                interpolate mean and covariance at time_s
                margin = skier_clearance_m + multiple of uncertainty
                if distance from xy_m to mean < margin: return True
            return False
        """
        raise NotImplementedError("Step 5.6")
