"""Tests for step 1.8: run_perception with fake models (no downloads, no GPU)."""

import numpy as np

from ski_paths.pipeline import debug_frames, run_perception
from ski_paths.schemas import CameraIntrinsics, DepthMap, Frame, GravityEstimate, SceneClass, SceneMask


class FakeModel:
    def __init__(self, make):
        self.make = make
        self.calls = 0

    def predict(self, frame):
        self.calls += 1
        return self.make(frame)


def fake_models():
    def mask(frame):
        return SceneMask(labels=np.full(frame.image.shape[:2], SceneClass.SNOW, dtype=np.uint8))

    def depth(frame):
        return DepthMap(depth_m=np.full(frame.image.shape[:2], 10.0, dtype=np.float32))

    def calibration(frame):
        return (
            CameraIntrinsics(fx=40, fy=40, cx=16, cy=12, confidence=0.9),
            GravityEstimate(direction_camera=np.array([0.0, 1.0, 0.0]), confidence=0.9),
        )

    return {"segmenter": FakeModel(mask), "depth": FakeModel(depth), "calibrator": FakeModel(calibration)}


def make_frames(count=5):
    return [Frame(index=i, time_s=i / 15, image=np.zeros((24, 32, 3), dtype=np.uint8)) for i in range(count)]


def test_run_perception_returns_one_output_per_frame(tmp_path, config):
    config = {**config, "cache_dir": str(tmp_path), "models": {"segmentation": "fake", "depth": "fake"}}
    frames = make_frames()
    perception = run_perception(frames, {}, config, fake_models(), "clip-shot0")
    assert len(perception["masks"]) == len(perception["depth"]) == len(perception["gravity"]) == 5
    assert perception["intrinsics"].fx == 40

    images = list(debug_frames(frames, perception))
    assert len(images) == 5 and images[0].shape == (24, 64, 3)


def test_run_perception_uses_cache_on_second_run(tmp_path, config):
    config = {**config, "cache_dir": str(tmp_path), "models": {"segmentation": "fake", "depth": "fake"}}
    frames = make_frames()
    run_perception(frames, {}, config, fake_models(), "clip-shot0")
    models = fake_models()
    run_perception(frames, {}, config, models, "clip-shot0")
    assert all(model.calls == 0 for model in models.values())


def test_build_geometry_on_flat_snow(config):
    """Fake depth of flat snow 1.5 m below a level camera gives one GeometryFrame per frame."""
    from ski_paths.pipeline import build_geometry

    height, width = 24, 32
    intrinsics = CameraIntrinsics(fx=40, fy=40, cx=16, cy=12, confidence=0.9)
    rows = np.arange(height, dtype=np.float64)[:, None].repeat(width, axis=1)
    below_horizon = rows > intrinsics.cy
    depth = np.full((height, width), np.nan)
    depth[below_horizon] = 1.5 * intrinsics.fy / (rows[below_horizon] - intrinsics.cy)
    frames = make_frames(4)
    perception = {
        "masks": [SceneMask(np.full((height, width), SceneClass.SNOW, dtype=np.uint8)) for _ in frames],
        "depth": [DepthMap(depth.astype(np.float32)) for _ in frames],
        "gravity": [GravityEstimate(np.array([0.0, 1.0, 0.0]), 0.9) for _ in frames],
        "intrinsics": intrinsics,
    }
    config = {
        **config,
        "geometry": {"ransac_iterations": 100, "ransac_inlier_meters": 0.05,
                     "typical_camera_height_m": 1.5, "ground_sample_count": 500},
    }
    geometry = build_geometry(frames, perception, {}, config)
    assert len(geometry) == 4
    assert abs(geometry[0].ground.offset - 1.5) < 0.05
    assert abs(geometry[0].scale - 1.0) < 0.05


def test_follow_skiers_without_detector_is_empty(config):
    from ski_paths.pipeline import follow_skiers

    assert follow_skiers([], {"masks": []}, [], config) == ([], [])


def test_video_name_keeps_the_folder_so_same_named_clips_do_not_collide():
    from ski_paths.pipeline import video_name

    assert video_name("data/raw/dev/clip1.mp4") == "dev-clip1"
    assert video_name("data/raw/heldout/clip1.mp4") == "heldout-clip1"
