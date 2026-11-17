"""Metrics for planned paths. Learning step 6.3."""

from __future__ import annotations


def minimum_clearance(path, grid, skier_trajectories) -> dict:
    """Return closest approach to static obstacles and to actual skiers.

    Pseudocode:
        for each path point:
            static distance = lookup in grid clearance
            skier distance = distance to skiers' actual positions at that time
        return the smallest of each
    """
    raise NotImplementedError("Step 6.3")


def is_physically_skiable(path, physics: dict) -> bool:
    """Pseudocode: check every curve radius against its speed limit."""
    raise NotImplementedError("Step 6.3")


def style_difference(path_a, path_b) -> dict:
    """Pseudocode: compare average speed, turn count and path separation."""
    raise NotImplementedError("Step 6.3")
