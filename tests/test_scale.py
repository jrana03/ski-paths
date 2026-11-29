"""Tests for step 2.3: estimating real-world scale."""

from ski_paths.geometry.scale import combine_scale, scale_from_camera_height
from test_ground import plane


def test_camera_height_gives_scale(config):
    """The model thinks the camera is 0.75 units up; a typical camera is 1.5 m up, so scale is 2."""
    config = {**config, "geometry": {"typical_camera_height_m": 1.5}}
    planes = [plane(0.9, offset=0.75), plane(0.9, offset=0.7), plane(0.9, offset=0.8)]
    assert abs(scale_from_camera_height(planes, config) - 2.0) < 1e-9


def test_known_mount_height_beats_typical(config):
    config = {**config, "geometry": {"typical_camera_height_m": 1.5}, "boosts": {"known_mount_height_m": 1.2}}
    assert abs(scale_from_camera_height([plane(0.9, offset=0.6)], config) - 2.0) < 1e-9


def test_combine_scale_drops_missing_and_extreme(config):
    assert abs(combine_scale([None, 1.1, 1.3, 40.0], config) - 1.2) < 1e-9
    assert combine_scale([None], config) == 1.0


def test_skier_heights_give_scale(config):
    """A 1.6 m skier drawn 80 px tall with fy 500 is 10 m away; the model says 5, so scale is 2."""
    import numpy as np

    from ski_paths.geometry.scale import scale_from_skiers
    from ski_paths.schemas import CameraIntrinsics, DepthMap, Detection

    config = {**config, "geometry": {"typical_skier_height_m": 1.6}, "tracking": {"high_score": 0.5}}
    intrinsics = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    depth = DepthMap(depth_m=np.full((480, 640), 5.0, dtype=np.float32))
    detections = [[Detection(np.array([300.0, 200, 320, 280]), 0.9)] for _ in range(12)]
    assert abs(scale_from_skiers(detections, [depth] * 12, intrinsics, config) - 2.0) < 1e-6
    # Too few samples: no estimate.
    assert scale_from_skiers(detections[:3], [depth] * 3, intrinsics, config) is None
