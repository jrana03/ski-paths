"""Draw the final heads-up display. Steps 3.6, 4.5 and 5.6."""

from __future__ import annotations


def draw_path(image, path, geometry, opacity: float):
    """Draw the path as a ribbon lying on the snow.

    Pseudocode:
        create left and right ribbon edges on the ground
        project both edges into the image
        fill the ribbon, narrowing naturally with distance
        color by planned speed
        draw behind obstacles and skiers using the scene mask
    """
    raise NotImplementedError("Step 3.6")


def draw_turn_arrows(image, path, geometry, opacity: float):
    """Pseudocode: locate upcoming curves and draw ground-aligned arrows."""
    raise NotImplementedError("Step 3.6")


def draw_skiers(image, tracks: list, frame_index: int, opacity: float):
    """Pseudocode: draw a highlight on each currently visible skier."""
    raise NotImplementedError("Step 4.5")


def draw_predictions(image, predictions: list, geometry, opacity: float):
    """Draw each skier's predicted route, widening with uncertainty.

    Pseudocode:
        for each prediction:
            project means and uncertainty ellipses into the image
            draw a fading trail
    """
    raise NotImplementedError("Step 5.6")


def compose_overlay(overlay_frame, config: dict):
    """Return one finished video frame.

    Pseudocode:
        opacity = overlay_opacity(confidence)
        if opacity is 0: return the original frame
        if overlay_frame.difficulty is set (terrain view):
            draw_difficulty_layers(...) and the legend at that opacity
            label the view "Beginner terrain"
        otherwise (optimal path view):
            draw path, arrows, skiers and predictions at that opacity
            show the style name
        show a low-confidence notice when relevant
    """
    raise NotImplementedError("Steps 3.6 and 3.7")


def stabilize_path_in_time(paths: list, config: dict) -> list:
    """Pseudocode: blend consecutive drawn paths over path_smoothing_seconds."""
    raise NotImplementedError("Step 3.6")
