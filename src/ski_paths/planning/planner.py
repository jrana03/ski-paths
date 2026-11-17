"""Coordinate planning and keep the path steady. Steps 3.6 and 5.6."""

from __future__ import annotations


class Planner:
    def __init__(self, style, style_weights: dict, config: dict):
        """Pseudocode: store the style and clear the previous path."""
        raise NotImplementedError("Step 3.6")

    def plan(self, grid, skier_state, predictions: list):
        """Return a PlannedPath, or None if no safe path exists.

        Pseudocode:
            moving = MovingObstacles(predictions, weights), or None
            states = astar(grid, skier_state, weights, config, moving)
            if states is None: return None
            candidate = smooth the path and add speeds
            if the previous path is still safe and nearly as good:
                keep the previous path
            otherwise switch to candidate
            return the chosen path

        Sticking with a good path prevents visible flip-flopping.
        """
        raise NotImplementedError("Step 3.6")
