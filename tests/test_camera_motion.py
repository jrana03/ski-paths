"""Tests for step 2.4: following points and chaining camera motion."""

import numpy as np

from ski_paths.geometry.camera_motion import StepMotion, integrate_poses, track_static_points
from ski_paths.schemas import Frame, SceneClass, SceneMask
from test_ground import plane


def test_still_camera_stays_put_at_camera_height():
    steps = [StepMotion(np.eye(3), np.zeros(3), 1.0)] * 5
    poses = integrate_poses(steps, plane(0.9, offset=0.75), scale=2.0)
    assert len(poses) == 6
    for pose in poses:
        assert np.allclose(pose.translation, [0, 0, 1.5])


def test_moving_forward_moves_downhill():
    """The camera faces downhill. Moving 1 unit forward brings the scenery 1 unit closer (t = -1 in z)."""
    steps = [StepMotion(np.eye(3), np.array([0.0, 0.0, -1.0]), 1.0)] * 3
    poses = integrate_poses(steps, plane(0.9, offset=0.75), scale=2.0)
    assert np.allclose(poses[-1].translation, [0, 6.0, 1.5])


def test_tracks_shifted_texture():
    rng = np.random.default_rng(0)
    gray = (rng.random((60, 80)) * 255).astype(np.uint8)
    gray = np.kron(gray, np.ones((2, 2), dtype=np.uint8))  # 120 x 160 blocky texture with clear corners
    image = np.repeat(gray[:, :, None], 3, axis=2)
    shifted = np.roll(image, 3, axis=1)  # Everything moves 3 px right
    mask = SceneMask(labels=np.full((120, 160), SceneClass.SNOW, dtype=np.uint8))

    matches = track_static_points(Frame(0, 0.0, image), Frame(1, 0.1, shifted), mask)
    assert len(matches.previous_px) > 20
    shift = np.median(matches.current_px - matches.previous_px, axis=0)
    assert np.allclose(shift, [3, 0], atol=0.2)
