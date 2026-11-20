"""Draw the final overlay: terrain colors, other skiers and go-around arrows.

Steps 3.5, 4.5, 5.6 and 6.4.
"""

from __future__ import annotations


def draw_skiers(image, tracks: list, frame_index: int, opacity: float):
    """Pseudocode: draw a highlight on each currently visible skier. Step 4.5."""
    raise NotImplementedError("Step 4.5")


def draw_predictions(image, predictions: list, geometry, opacity: float):
    """Draw each skier's predicted route on the snow, widening with uncertainty. Step 5.6.

    Pseudocode:
        for each prediction:
            project means and uncertainty ellipses into the image
            draw a fading trail, ending in a small arrowhead
    """
    raise NotImplementedError("Step 5.6")


def draw_detour_arrow(image, detour, geometry, scene_mask, opacity: float):
    """Draw the go-around arrow as chevrons lying on the snow. Step 6.4.

    Pseudocode:
        project the arrow's ground points into the image
        draw chevrons along the curve, larger when close, pointing the way to go
        outline the hazard it avoids (a ring on the snow around a tree or skier)
        draw behind trees and people using the scene mask
        brighten as time_to_reach shrinks
    """
    raise NotImplementedError("Step 6.4")


def draw_blocked_warning(image, hazard, geometry, opacity: float):
    """Pseudocode: when neither side is safe, mark the hazard and show "slow down". Step 6.4."""
    raise NotImplementedError("Step 6.4")


def compose_overlay(overlay_frame, config: dict):
    """Return one finished video frame. Built up in steps 3.5, 4.5, 5.6 and 6.4.

    Pseudocode:
        opacity = overlay_opacity(confidence)
        if opacity is 0: return the original frame
        if difficulty is set: draw_difficulty_layers(...) and the legend
        draw_skiers(...) and draw_predictions(...) when present
        if detour is set: draw_detour_arrow(...)
        elif a hazard is present but no side is safe: draw_blocked_warning(...)
        show a low-confidence notice when relevant

    Draw order matters: colors first, then skiers, then arrows on top.
    """
    raise NotImplementedError("Steps 3.5, 4.5, 5.6 and 6.4")
