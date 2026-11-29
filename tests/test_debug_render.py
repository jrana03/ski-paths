"""Tests for step 1.3: debug drawing and video export."""

import cv2
import numpy as np

from ski_paths.rendering.debug import CLASS_COLORS_RGB, draw_depth, draw_scene_mask, write_debug_video
from ski_paths.schemas import DepthMap, SceneClass, SceneMask


def test_written_video_reads_back(tmp_path):
    """Frames written must be readable, at the same size. The size is not square on purpose."""
    width, height = 64, 48
    frames = [np.full((height, width, 3), 128, dtype=np.uint8) for _ in range(10)]
    output = tmp_path / "out.mp4"

    assert write_debug_video(frames, str(output), fps=15.0) == 10

    capture = cv2.VideoCapture(str(output))
    read_back = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        read_back.append(image)
    capture.release()
    assert len(read_back) == 10, f"Wrote 10 frames but read back {len(read_back)}"
    assert read_back[0].shape[:2] == (height, width)


def test_scene_mask_tints_only_labeled_pixels():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    labels = np.full((4, 4), SceneClass.OTHER, dtype=np.uint8)
    labels[:2] = SceneClass.SNOW
    result = draw_scene_mask(image, SceneMask(labels=labels), alpha=1.0)
    assert tuple(result[0, 0]) == CLASS_COLORS_RGB[SceneClass.SNOW]
    assert tuple(result[3, 3]) == (0, 0, 0)


def test_draw_depth_places_depth_beside_frame():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    depth = np.linspace(1, 50, 200, dtype=np.float32).reshape(10, 20)
    depth[0, 0] = np.nan
    result = draw_depth(image, DepthMap(depth_m=depth))
    assert result.shape == (10, 40, 3)
    assert tuple(result[0, 20]) == (0, 0, 0), "Missing depth should be black"


def test_skier_brackets_are_drawn_only_when_seen():
    import numpy as np

    from ski_paths.rendering.hud import draw_skiers
    from ski_paths.schemas import Track

    image = np.zeros((240, 320, 3), np.uint8)
    track = Track(track_id=1, frame_indices=[5], boxes_xyxy=[np.array([100.0, 50, 140, 150])], scores=[0.9])
    drawn = draw_skiers(image, [track], 5, opacity=1.0)
    assert drawn[50:60, 95:145].any(), "A bracket should appear at the top-left corner"
    assert not draw_skiers(image, [track], 6, opacity=1.0).any(), "Not seen in frame 6: nothing drawn"


def test_skiers_stay_visible_when_terrain_confidence_is_low():
    """Skier boxes do not use ground geometry, so low confidence must not hide them."""
    from ski_paths.rendering.hud import compose_overlay
    from ski_paths.schemas import Frame, OverlayFrame, Track

    image = np.zeros((240, 320, 3), np.uint8)
    track = Track(track_id=1, frame_indices=[5], boxes_xyxy=[np.array([100.0, 50, 140, 150])], scores=[0.9])
    # confidence=None means "no trustworthy geometry": opacity 0 for every geometry-based layer.
    overlay = OverlayFrame(frame=Frame(index=5, time_s=0.0, image=image), geometry=None, active_tracks=[track])
    drawn = compose_overlay(overlay, {"terrain": {"show_legend": False}})
    assert drawn[50:60, 95:145].any(), "The skier's bracket should still be drawn"
