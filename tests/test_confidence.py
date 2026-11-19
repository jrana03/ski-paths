"""Tests for step 2.6: confidence score and overlay fading."""

import numpy as np

from ski_paths.confidence import overlay_opacity, score_frame
from ski_paths.schemas import CameraIntrinsics, CameraPose, ConfidenceReport, GeometryFrame, SceneClass, SceneMask
from test_ground import plane

CONFIG = {"confidence": {"fade_start": 0.6, "hide_below": 0.3}}


def test_opacity_hidden_and_full():
    assert overlay_opacity(ConfidenceReport(0.1), CONFIG) == 0.0
    assert overlay_opacity(ConfidenceReport(0.9), CONFIG) == 1.0


def test_opacity_rises_with_confidence():
    """0.54 is 80% of the way from 0.3 (hidden) to 0.6 (fully visible)."""
    assert abs(overlay_opacity(ConfidenceReport(0.54), CONFIG) - 0.8) < 1e-9
    assert overlay_opacity(ConfidenceReport(0.5), CONFIG) < overlay_opacity(ConfidenceReport(0.55), CONFIG)


def test_overall_is_weakest_component():
    labels = np.full((10, 10), SceneClass.SNOW, dtype=np.uint8)
    geometry = GeometryFrame(
        frame_index=0,
        intrinsics=CameraIntrinsics(1, 1, 0, 0),
        ground=plane(0.9),
        pose=CameraPose(np.eye(3), np.zeros(3), tracking_quality=0.4),
        scale=1.0,
    )
    report = score_frame(SceneMask(labels), geometry, None, CONFIG, gravity_confidence=0.8)
    assert report.overall == 0.4
    assert report.components["snow"] == 1.0
