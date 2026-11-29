"""Estimate real-world scale from video alone. Learning step 2.3.

Scale is the factor that turns model units into meters:  meters = scale * model units.
"""

from __future__ import annotations

import numpy as np

PLAUSIBLE_SCALE = (0.2, 5.0)  # Metric depth models are rarely off by more than this


def scale_from_camera_height(planes: list, config: dict) -> float | None:
    """Compare the fitted camera height with a typical height.

    The camera sits at the origin, so its height above the plane is |offset|.
    """
    heights = [abs(p.offset) for p in planes if p is not None and abs(p.offset) > 1e-6]
    if not heights:
        return None
    # Median across frames resists a few bad plane fits. The result is in model units.
    measured = float(np.median(heights))
    # Optional boost: a known mount height beats the typical guess.
    known = (config.get("boosts") or {}).get("known_mount_height_m")
    true_height = float(known) if known else float(config["geometry"]["typical_camera_height_m"])
    return true_height / measured


def scale_from_skiers(detections_per_frame: list, depth_maps: list, intrinsics, config: dict,
                      min_samples: int = 10) -> float | None:
    """Use the apparent height of other skiers as a measuring stick. Step 4.4.

    A person of real height H at distance Z appears fy * H / Z pixels tall
    (pinhole camera), so Z = fy * H / box height. Comparing that with the depth
    model's distance at the skier gives meters per model unit.

    Only confident boxes well inside the image are used: a box cut off by the
    edge is too short. Returns the median over all samples, or None with fewer
    than min_samples.
    """
    typical_height = float(config["geometry"]["typical_skier_height_m"])
    min_score = float(config["tracking"]["high_score"])
    ratios = []
    for detections, depth in zip(detections_per_frame, depth_maps):
        image_height, image_width = depth.depth_m.shape
        for detection in detections:
            left, top, right, bottom = detection.box_xyxy
            box_height = bottom - top
            inside = left > 2 and top > 2 and right < image_width - 2 and bottom < image_height - 2
            if detection.score < min_score or not inside or box_height < 40:
                continue
            expected = intrinsics.fy * typical_height / box_height
            # Median depth over the middle of the box: the edges often include snow behind the skier.
            cx, cy, half_w, half_h = (left + right) / 2, (top + bottom) / 2, (right - left) / 4, box_height / 4
            patch = depth.depth_m[int(cy - half_h):int(cy + half_h), int(cx - half_w):int(cx + half_w)]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if patch.size:
                ratios.append(expected / float(np.median(patch)))
    if len(ratios) < min_samples:
        return None
    return float(np.median(ratios))


def combine_scale(candidates: list, config: dict) -> float:
    """Merge the available scale estimates for a shot.

    A known mount height (an optional boost) replaces the typical camera height,
    so it is handled by the caller passing it in config; here we only merge.
    Missing and implausible values are dropped; with nothing left, return 1.0
    (trust the metric depth model as it is).
    """
    low, high = PLAUSIBLE_SCALE
    # Median of the remaining candidates, again for robustness.
    usable = [c for c in candidates if c is not None and low <= c <= high]
    if not usable:
        return 1.0
    return float(np.median(usable))
