"""Convert blocky planner output into a smooth ski line. Learning step 3.5."""

from __future__ import annotations


def smooth_path(states: list, grid, config: dict):
    """Return evenly spaced smooth ground-frame points.

    Pseudocode:
        convert grid states to ground positions
        fit a smoothing spline
        sample it at even distances
        if smoothing entered an obstacle: reduce smoothing and retry
    """
    raise NotImplementedError("Step 3.5")


def add_speed_profile(points, grid, start_speed_ms: float, physics: dict):
    """Return speeds and arrival times for each point.

    Pseudocode:
        forward pass: accelerate using next_speed
        backward pass: limit speed to what each turn radius allows
        arrival times = cumulative distance / speed
    """
    raise NotImplementedError("Step 3.5")
