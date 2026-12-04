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


def ellipse_points(mean, covariance, level: float, count: int = 36):
    """count points (count x 2) on the level-probability ellipse of a 2D Gaussian.

    The covariance's eigenvectors are the ellipse's axes and the square roots
    of its eigenvalues are the spread along each axis. Scaling by
    sqrt(-2 ln(1 - level)) (the chi-squared quantile from
    evaluation/prediction_metrics.py) gives the region that holds level of the probability.
    """
    import numpy as np

    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=np.float64))
    radius = np.sqrt(-2.0 * np.log(1.0 - level))
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # unit circle, count x 2
    # Stretch the unit circle along each axis, then turn it to the axes' directions.
    return np.asarray(mean) + (circle * radius * np.sqrt(np.maximum(values, 0.0))) @ vectors.T


def draw_predictions(image, predictions: list, geometry, opacity: float, level: float = 0.9,
                     ellipse_seconds=(1.0, 2.0, 3.0)):
    """Draw each skier's predicted route on the snow, widening with uncertainty. Step 5.6.

    Predictions are ground-frame meters on the snow (z = 0), projected into
    the image the same way as the Milestone 2 grid. Each route is:
    - a trail from near to far that fades out, because later points are less certain,
    - uncertainty ellipses at ellipse_seconds ahead (level-probability regions),
      which grow with time: the skier could be anywhere inside,
    - an arrowhead at the end, showing direction.
    Uses the skier's track color, so route and brackets match.

    Everything is drawn onto one layer plus a per-pixel strength ("alpha")
    mask, then blended once: cheaper than blending each line separately.
    """
    import cv2
    import numpy as np

    from ..geometry.projection import camera_to_pixel, ground_to_camera

    if opacity <= 0 or not predictions or geometry is None:
        return image
    height, width = image.shape[:2]
    thickness = max(2, height // 360)
    layer = image.copy()
    alpha = np.zeros((height, width), np.float32)

    def to_pixels(points_xy):
        """Ground points N x 2 -> (pixels N x 2 int, usable N): in front of the camera and roughly on screen."""
        points = np.column_stack([points_xy, np.zeros(len(points_xy))])
        pixels, valid = camera_to_pixel(ground_to_camera(points, geometry.pose), geometry.intrinsics)
        usable = valid & (np.abs(pixels[:, 0]) < 4 * width) & (np.abs(pixels[:, 1]) < 4 * height)
        return np.round(np.nan_to_num(pixels)).astype(np.int32), usable

    def stroke(draw, strength):
        """Run a cv2 drawing call on the color layer and, with the same shape, on the alpha mask."""
        draw(layer, color)
        draw(alpha, float(strength))

    for prediction in predictions:
        color = TRACK_COLORS_RGB[prediction.track_id % len(TRACK_COLORS_RGB)]
        steps = len(prediction.mean_xy_m)
        pixels, usable = to_pixels(prediction.mean_xy_m)
        # Fade from 0.9 near the skier to 0.3 at the end of the route.
        strengths = np.linspace(0.9, 0.3, steps)
        for k in range(steps - 1):
            if usable[k] and usable[k + 1]:
                p, q = tuple(int(v) for v in pixels[k]), tuple(int(v) for v in pixels[k + 1])
                stroke(lambda img, c, p=p, q=q: cv2.line(img, p, q, c, thickness, cv2.LINE_AA), strengths[k])

        # Uncertainty ellipses, drawn only if the whole outline is in front of the camera.
        elapsed = prediction.times_s - prediction.times_s[0] + (prediction.times_s[1] - prediction.times_s[0])
        for seconds in ellipse_seconds:
            k = int(np.argmin(np.abs(elapsed - seconds)))
            outline, ok = to_pixels(ellipse_points(prediction.mean_xy_m[k], prediction.covariance_xy[k], level))
            if ok.all():
                stroke(lambda img, c, o=outline: cv2.polylines(img, [o.reshape(-1, 1, 2)], True, c,
                                                                max(1, thickness - 1), cv2.LINE_AA),
                       strengths[k] * 0.8)

        # Arrowhead: aim from a few steps back (far points are close together on screen),
        # with a tip about 4 line widths long. OpenCV gives tip length as a fraction (0-1] of the line.
        back = max(0, steps - 4)
        if steps >= 2 and usable[-1] and usable[back]:
            p, q = tuple(int(v) for v in pixels[back]), tuple(int(v) for v in pixels[-1])
            length = float(np.hypot(q[0] - p[0], q[1] - p[1]))
            if length >= 2:
                tip = min(1.0, 4 * thickness / length)
                stroke(lambda img, c, p=p, q=q, tip=tip: cv2.arrowedLine(img, p, q, c, thickness, cv2.LINE_AA,
                                                                          tipLength=tip),
                       strengths[-1] + 0.2)

    weight = (alpha * opacity)[..., None]  # height x width x 1, so it broadcasts over the 3 color channels
    return (image * (1 - weight) + layer * weight).round().astype(np.uint8)


ARROW_COLOR_RGB = (40, 140, 255)  # Electric blue: not a difficulty color or a track color
WARNING_COLOR_RGB = (255, 40, 40)
CHEVRON_SPACING_M = 1.5  # Distance between chevrons along the arrow
CHEVRON_LENGTH_M = 0.7  # Chevron size on the snow; perspective makes far ones look smaller
CHEVRON_HALF_WIDTH_M = 0.6
NEAREST_CHEVRON_M = 4.0  # Closer chevrons fill the bottom of the frame (and the skier's own skis)


def _ground_polygon_to_pixels(points_xy, geometry, width: int, height: int):
    """Project ground points (z = 0) into the image; return int pixels, or None if any is unusable."""
    import numpy as np

    from ..geometry.projection import camera_to_pixel, ground_to_camera

    points = np.column_stack([points_xy, np.zeros(len(points_xy))])
    pixels, valid = camera_to_pixel(ground_to_camera(points, geometry.pose), geometry.intrinsics)
    if not valid.all() or np.abs(pixels).max() > 4 * max(width, height):
        return None
    return np.round(pixels).astype(np.int32)


def _ground_ring(center_xy, radius_m: float, count: int = 48):
    """count x 2 ground points on a circle around center_xy."""
    import numpy as np

    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.asarray(center_xy) + radius_m * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _occluders(scene_mask):
    """Boolean image of pixels that hide the snow: trees, rocks, fences, people, the skier's own body."""
    import numpy as np

    from ..schemas import SceneClass

    hiding = (SceneClass.TREE, SceneClass.ROCK, SceneClass.FENCE_OR_POLE, SceneClass.PERSON, SceneClass.OWN_BODY)
    return np.isin(scene_mask.labels, hiding)


def _blend(image, layer, alpha, scene_mask):
    """Blend layer onto image with a per-pixel alpha, but never over occluding objects."""
    import numpy as np

    if scene_mask is not None:
        # Drawing on the ground with occlusion: a tree standing in front of the
        # arrow hides it, so the arrow looks like it lies on the snow behind the tree.
        alpha = np.where(_occluders(scene_mask), 0.0, alpha)
    weight = alpha[..., None]
    return (image * (1 - weight) + layer * weight).round().astype(np.uint8)


def draw_detour_arrow(image, detour, geometry, scene_mask, opacity: float):
    """Draw the go-around arrow as chevrons lying on the snow. Step 6.4.

    - Chevrons are built in ground meters and then projected, so perspective
      makes near ones large and far ones small, like paint on the snow.
    - Each chevron points along the curve, the way to go.
    - A ring on the snow outlines the hazard being avoided.
    - Trees and people in front hide the drawing (see _blend).
    - It brightens as the hazard gets closer (time_to_reach shrinks).
    """
    import cv2
    import numpy as np

    if opacity <= 0 or detour is None or geometry is None:
        return image
    height, width = image.shape[:2]
    thickness = max(2, height // 300)
    layer = image.copy()
    alpha = np.zeros((height, width), np.float32)
    warn = 3.0  # Matches the default avoidance.warn_within_seconds; only sets the brightness ramp
    strength = opacity * (0.55 + 0.45 * (1 - min(detour.hazard.time_to_reach_s, warn) / warn))

    # Resample the curve at even spacing along its length.
    xy = detour.xy_m
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    for s in np.arange(NEAREST_CHEVRON_M, lengths[-1], CHEVRON_SPACING_M):
        point = np.array([np.interp(s, lengths, xy[:, 0]), np.interp(s, lengths, xy[:, 1])])
        ahead = np.array([np.interp(s + 0.3, lengths, xy[:, 0]), np.interp(s + 0.3, lengths, xy[:, 1])])
        tangent = (ahead - point) / max(np.linalg.norm(ahead - point), 1e-9)
        normal = np.array([tangent[1], -tangent[0]])
        # A "V" pointing along the tangent: two back corners and the tip, with a notch.
        shape = np.array([
            point - tangent * CHEVRON_LENGTH_M / 2 + normal * CHEVRON_HALF_WIDTH_M,
            point + tangent * CHEVRON_LENGTH_M / 2,
            point - tangent * CHEVRON_LENGTH_M / 2 - normal * CHEVRON_HALF_WIDTH_M,
            point - tangent * CHEVRON_LENGTH_M * 0.1,
        ])
        polygon = _ground_polygon_to_pixels(shape, geometry, width, height)
        if polygon is None:
            continue
        # White outline first, then the blue fill on top, so it stands out on bright snow.
        cv2.polylines(layer, [polygon], True, (255, 255, 255), thickness + 2, cv2.LINE_AA)
        cv2.polylines(alpha, [polygon], True, float(strength), thickness + 2, cv2.LINE_AA)
        cv2.fillPoly(layer, [polygon], ARROW_COLOR_RGB, cv2.LINE_AA)
        cv2.fillPoly(alpha, [polygon], float(strength), cv2.LINE_AA)

    ring = _ground_polygon_to_pixels(_ground_ring(detour.hazard.xy_m, detour.hazard.radius_m), geometry,
                                     width, height)
    if ring is not None:
        cv2.polylines(layer, [ring], True, ARROW_COLOR_RGB, thickness, cv2.LINE_AA)
        cv2.polylines(alpha, [ring], True, float(strength * 0.7), thickness, cv2.LINE_AA)
    return _blend(image, layer, alpha, scene_mask)


def draw_blocked_warning(image, hazard, geometry, opacity: float, scene_mask=None):
    """When neither side is safe: a red ring around the hazard and a "SLOW DOWN" banner. Step 6.4."""
    import cv2
    import numpy as np

    if opacity <= 0 or hazard is None:
        return image
    height, width = image.shape[:2]
    out = image
    if geometry is not None:
        layer = image.copy()
        alpha = np.zeros((height, width), np.float32)
        ring = _ground_polygon_to_pixels(_ground_ring(hazard.xy_m, hazard.radius_m), geometry, width, height)
        if ring is not None:
            thickness = max(2, height // 250)
            cv2.polylines(layer, [ring], True, WARNING_COLOR_RGB, thickness, cv2.LINE_AA)
            cv2.polylines(alpha, [ring], True, float(opacity), thickness, cv2.LINE_AA)
            out = _blend(image, layer, alpha, scene_mask)

    # The banner is screen text, not on the snow, so it is never hidden.
    banner = out.copy()
    scale = max(height / 720, 0.4)
    text = "SLOW DOWN"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.2 * scale, max(1, int(2 * scale)))
    x, y = (width - text_w) // 2, int(60 * scale)
    pad = int(10 * scale)
    cv2.rectangle(banner, (x - pad, y - text_h - pad), (x + text_w + pad, y + pad), WARNING_COLOR_RGB, -1)
    cv2.putText(banner, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.2 * scale, (255, 255, 255),
                max(1, int(2 * scale)), cv2.LINE_AA)
    return cv2.addWeighted(banner, opacity, out, 1 - opacity, 0)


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
        prediction = config.get("prediction", {})
        image = draw_predictions(
            image, overlay_frame.predictions, overlay_frame.geometry, opacity,
            float(prediction.get("coverage_level", 0.9)), prediction.get("ellipse_seconds", (1.0, 2.0, 3.0)),
        )
    # Arrows have their own opacity: they also depend on the skier's own heading estimate (step 7.1).
    from ..confidence import arrow_opacity

    arrows = arrow_opacity(overlay_frame.confidence, config) if overlay_frame.confidence else 0.0
    if not config.get("rendering", {}).get("show_arrows", True):
        arrows = 0.0  # Guidance layer switched off: no arrows and no "slow down" banner
    if arrows > 0 and overlay_frame.detour is not None:
        image = draw_detour_arrow(image, overlay_frame.detour, overlay_frame.geometry, overlay_frame.scene_mask, arrows)
    elif arrows > 0 and overlay_frame.hazards:
        # Hazards to warn about but no arrow: both sides were blocked (step 6.3).
        image = draw_blocked_warning(image, overlay_frame.hazards[0], overlay_frame.geometry, arrows,
                                     overlay_frame.scene_mask)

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
