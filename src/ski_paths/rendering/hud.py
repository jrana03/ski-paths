"""Draw the final overlay: terrain colors, other skiers and go-around arrows.

Steps 3.5, 4.5, 5.6 and 6.4.
"""

from __future__ import annotations


# Bright colors that stand out on snow and are not used by the difficulty layers.
TRACK_COLORS_RGB = [(0, 200, 255), (255, 80, 200), (150, 110, 255), (0, 230, 180), (255, 255, 255)]


def box_at(track, frame_index: int):
    """The track's box at frame_index, or None if the skier was not seen then."""
    try:
        return track.boxes_xyxy[track.frame_indices.index(frame_index)]
    except ValueError:
        return None


def draw_skiers(image, tracks: list, frame_index: int, opacity: float):
    """Draw corner brackets and an ID tag on each skier visible at frame_index. Step 4.5.

    Brackets, not full boxes, so the skier stays visible. Each track keeps one
    color (chosen from its ID), so you can see when an ID switches.
    """
    import cv2

    overlay = image.copy()
    thickness = max(2, image.shape[0] // 360)
    for track in tracks:
        box = box_at(track, frame_index)
        if box is None:
            continue
        left, top, right, bottom = (int(round(v)) for v in box)
        color = TRACK_COLORS_RGB[track.track_id % len(TRACK_COLORS_RGB)]
        arm = max(6, (right - left) // 4)  # Length of each bracket arm, in pixels
        for x, y, dx, dy in ((left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1)):
            cv2.line(overlay, (x, y), (x + dx * arm, y), color, thickness, cv2.LINE_AA)
            cv2.line(overlay, (x, y), (x, y + dy * arm), color, thickness, cv2.LINE_AA)
        cv2.putText(overlay, f"#{track.track_id}", (left, max(12, top - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * thickness / 2, color, max(1, thickness - 1), cv2.LINE_AA)
    # Blend so the highlights fade with the rest of the overlay when confidence drops.
    return cv2.addWeighted(overlay, opacity, image, 1 - opacity, 0)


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

    Draw order matters: colors first, then skiers, then arrows on top.
    Layers that are empty (not built yet, or not estimated on this frame) are skipped.
    """
    from ..confidence import overlay_opacity
    from .terrain import draw_difficulty_layers, draw_difficulty_legend

    image = overlay_frame.frame.image
    # No confidence report means nothing trustworthy to draw, so the overlay is hidden.
    opacity = overlay_opacity(overlay_frame.confidence, config) if overlay_frame.confidence else 0.0
    terrain = config["terrain"]

    if opacity > 0 and overlay_frame.difficulty is not None and overlay_frame.scene_mask is not None:
        image = draw_difficulty_layers(
            image, overlay_frame.grid, overlay_frame.difficulty, overlay_frame.geometry,
            overlay_frame.scene_mask, opacity, float(terrain["layer_opacity"]),
        )
    # Skier boxes always draw at full strength. They come straight from the
    # detector and tracker in image pixels and never use the ground geometry
    # that the confidence score measures, so a shaky ground estimate is no reason
    # to hide a skier who is clearly there. (Predictions and arrows below are
    # placed with that geometry, so they do follow the confidence.)
    if overlay_frame.active_tracks:
        image = draw_skiers(image, overlay_frame.active_tracks, overlay_frame.frame.index, 1.0)
    if opacity > 0 and overlay_frame.predictions:
        image = draw_predictions(image, overlay_frame.predictions, overlay_frame.geometry, opacity)
    if opacity > 0 and overlay_frame.detour is not None:
        image = draw_detour_arrow(image, overlay_frame.detour, overlay_frame.geometry, overlay_frame.scene_mask, opacity)

    if terrain.get("show_legend", True):
        image = draw_difficulty_legend(image)
    if opacity < 1:
        image = _low_confidence_notice(image, opacity)
    return image


def _low_confidence_notice(image, opacity: float):
    """Small text in the bottom-left corner saying the overlay is faded or hidden."""
    import cv2

    out = image.copy()
    text = "Low confidence: overlay hidden" if opacity == 0 else "Low confidence: overlay faded"
    scale = max(out.shape[0] / 720, 0.4)
    cv2.putText(out, text, (int(16 * scale), out.shape[0] - int(16 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    return out
