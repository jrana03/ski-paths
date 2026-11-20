"""Metrics for go-around arrows. Learning step 7.3.

Needs a few clips where you have labeled, by hand, when something was
actually in the skier's way and which side was open.
"""

from __future__ import annotations


def warning_lead_time(overlays: list, labeled_events: list) -> list:
    """Seconds between the arrow first appearing and the skier reaching each real hazard.

    Pseudocode:
        for each labeled event (hazard, time the skier reached it):
            find the first frame before it with a detour for that hazard
            lead time = event time - that frame's time, or 0 if never warned
        return the list (report median and how many were missed)
    """
    raise NotImplementedError("Step 7.3")


def false_alarm_rate(overlays: list, labeled_events: list) -> float:
    """Share of shown arrows that match no labeled hazard."""
    raise NotImplementedError("Step 7.3")


def detour_clearance(overlays: list, grid_by_frame: list, skier_trajectories: list) -> dict:
    """Closest approach of each drawn arrow to obstacles and to skiers' actual positions.

    Pseudocode:
        for each arrow point:
            static distance = lookup in grid clearance
            skier distance = distance to skiers' actual (not predicted) positions at that time
        return the smallest of each: an arrow that leads into a skier is a failure
    """
    raise NotImplementedError("Step 7.3")


def side_flip_rate(overlays: list) -> float:
    """Pseudocode: left-right switches per minute while the same hazard is shown; lower is steadier."""
    raise NotImplementedError("Step 7.3")
