"""Simple physical limits for a skier. Learning step 3.2."""

from __future__ import annotations


def terminal_speed(slope_radians: float, physics: dict) -> float:
    """Return the speed where drag balances downhill force.

    Pseudocode:
        drive = mass * g * (sin(slope) - friction * cos(slope))
        if drive <= 0: return 0
        return sqrt(2 * drive / (air_density * drag_area))
    """
    raise NotImplementedError("Step 3.2")


def minimum_turn_radius(speed_ms: float, physics: dict) -> float:
    """Pseudocode: return speed^2 / max_lateral_accel_ms2."""
    raise NotImplementedError("Step 3.2")


def next_speed(speed_ms: float, heading_vs_fall_line: float, slope_radians: float, distance_m: float, physics: dict) -> float:
    """Update speed after travelling a short distance.

    Pseudocode:
        along_slope = gravity component in the travel direction
        acceleration = along_slope - friction term - drag term
        speed^2 = speed^2 + 2 * acceleration * distance
        return sqrt(max(speed^2, 0))
    """
    raise NotImplementedError("Step 3.2")
