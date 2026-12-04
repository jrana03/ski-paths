"""Decide how much to trust each frame and how visible the overlay should be.

Learning steps 2.6 (first version) and 7.1 (full version).
The core promise of the project: hard footage produces a faded overlay, never
confidently wrong colors or arrows.
"""

from __future__ import annotations

import numpy as np

from .schemas import ConfidenceReport, SceneClass

UNSTABLE_DEGREES = 10.0  # A ground normal jumping this much between frames scores 0
GOOD_SNOW_FRACTION = 0.4  # This much snow in the lower image scores 1


def score_frame(scene_mask, geometry, previous_geometry, config: dict, gravity_confidence: float = 1.0) -> ConfidenceReport:
    """Combine independent warning signs into one score from 0 to 1.

    The overall score is the minimum of the components: any single strong
    warning sign is enough to distrust the frame.
    """
    labels = scene_mask.labels
    # Only the lower half of the image is checked, where the ground should be.
    lower = labels[labels.shape[0] // 2:]
    snow = min(1.0, float((lower == SceneClass.SNOW).mean()) / GOOD_SNOW_FRACTION)

    if previous_geometry is None:
        stability = 1.0
    else:
        # Angle between this frame's and the previous frame's ground normal (unit vectors).
        # Clipping guards arccos against tiny rounding errors outside [-1, 1].
        cos = np.clip(geometry.ground.normal_camera @ previous_geometry.ground.normal_camera, -1, 1)
        stability = max(0.0, 1.0 - np.degrees(np.arccos(cos)) / UNSTABLE_DEGREES)

    components = {
        "snow": snow,
        "fit": float(geometry.ground.inlier_ratio),
        "motion": float(geometry.pose.tracking_quality),
        "stability": float(stability),
        "gravity": float(gravity_confidence),
    }
    return ConfidenceReport(overall=min(components.values()), components=components)


def overlay_opacity(report: ConfidenceReport, config: dict) -> float:
    """Convert confidence into overlay opacity.

    Below hide_below: hidden (0). Above fade_start: fully visible (1).
    In between: a straight-line fade.
    """
    hide_below = float(config["confidence"]["hide_below"])
    fade_start = float(config["confidence"]["fade_start"])
    if report.overall < hide_below:
        return 0.0
    if report.overall >= fade_start:
        return 1.0
    return (report.overall - hide_below) / (fade_start - hide_below)


# Weight of the heading component when the skier's direction is only the downhill guess (step 6.1).
GUESSED_HEADING = 0.5


def arrow_opacity(report: ConfidenceReport, config: dict) -> float:
    """Opacity for go-around arrows and warnings. Step 7.1.

    Arrows depend on everything the terrain colors do, plus the filming
    skier's own heading and speed. When the pipeline had to guess the heading
    (standing still, or camera motion lost), it records a "heading" component
    below 1, and arrows fade further than the terrain colors. Confidently
    wrong arrows are the worst failure this project can have.
    """
    heading = float(report.components.get("heading", 1.0))
    return overlay_opacity(ConfidenceReport(overall=min(report.overall, heading)), config)
