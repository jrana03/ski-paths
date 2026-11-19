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
