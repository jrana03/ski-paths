"""Decide which way to go around a hazard and shape the arrow. Learning step 6.3."""

from __future__ import annotations


def choose_side(hazard, corridor, grid, difficulty, predictions: list, config: dict) -> str | None:
    """Return "left" or "right" to pass the hazard on, or None if neither is safe.

    Pseudocode:
        for each side:
            sample the strip of ground beside the hazard, out to detour_width_m
            blocked if it has obstacles, unseen cells, or other predicted skiers
            score = free width - difficulty penalty (orange and red cells cost more)
        if the hazard is a moving skier:
            prefer passing behind them: the side they are moving away from
        if both sides are blocked: return None (the overlay shows a stop warning)
        return the side with the better score
    """
    raise NotImplementedError("Step 6.3")


def detour_arrow(hazard, side: str, corridor, config: dict):
    """Return a DetourArrow: a smooth ground-frame curve around the hazard.

    Pseudocode:
        start = the skier's position
        apex = beside the hazard on the chosen side, at radius + detour_margin_m
        end = back on the corridor beyond the hazard
        fit a smooth curve through start, apex and end
        sample evenly spaced points
    """
    raise NotImplementedError("Step 6.3")


def stabilize_detour(previous, current, hazard_changed: bool, config: dict):
    """Stop the arrow from flipping between left and right. Step 6.4.

    Pseudocode:
        if there is no previous arrow, or the hazard changed: return current
        if current chooses the other side:
            switch only if the other side has stayed better for side_hold_seconds
            (hysteresis), or the previous side has become blocked
        blend the arrow's points over arrow_smoothing_seconds
    """
    raise NotImplementedError("Step 6.4")
