"""Where is the filming skier heading? Learning step 6.1."""

from __future__ import annotations


def estimate_own_motion(geometry: list, index: int, config: dict) -> tuple:
    """Return (ground position, velocity) of the filming skier at one frame.

    Pseudocode:
        take camera positions (pose.translation x, y) over the last motion_window_s
        velocity = slope of a straight-line fit through them, per second
        if speed is below min_speed_ms or tracking quality is poor:
            use the downhill direction at a slow default speed instead
        return position, velocity

    Speed comes from camera motion times scale, so it is approximate.
    """
    raise NotImplementedError("Step 6.1")


def build_corridor(position_xy, velocity_xy, time_s: float, config: dict):
    """Return the TravelCorridor the skier will cover if they keep going.

    Pseudocode:
        lookahead = max(lookahead_seconds * speed, min_lookahead_m)
        centerline = points along the velocity direction, every ~0.5 m, up to lookahead
        times = time_s + distance along centerline / speed
        half_width = corridor_half_width_m
        return TravelCorridor

    Start straight. A later improvement: bend the centerline using the
    current turn rate, so it follows a skier who is mid-turn.
    """
    raise NotImplementedError("Step 6.1")
