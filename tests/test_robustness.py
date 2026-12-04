"""The core promise: any ski video finishes without a crash. Step 7.1.

These use fake perception models (flat snow), so they run on the CPU with no
downloads. The stress-clip test runs the real models and is opt-in:
    set SKI_PATHS_STRESS=1, then run pytest tests/test_robustness.py
"""

import copy
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from ski_paths.schemas import (
    CameraIntrinsics, ConfidenceReport, DepthMap, Frame, GravityEstimate, SceneClass, SceneMask,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
WIDTH, HEIGHT = 64, 48
INTRINSICS = CameraIntrinsics(fx=40, fy=40, cx=32, cy=24, confidence=0.9)


def small_config(tmp_path):
    """The default config, shrunk for tiny frames, with every boost off and no detector."""
    config = copy.deepcopy(DEFAULT)
    config["video"]["processing_width"] = WIDTH
    config["cache_dir"] = str(tmp_path / "cache")
    config["models"]["detector"] = ""
    config["models"]["predictor_checkpoint"] = ""
    config["geometry"]["ground_sample_count"] = 300
    config["terrain"].update(grid_length_m=10.0, grid_width_m=8.0, point_sample_count=2000)
    config["boosts"] = {key: (False if isinstance(value, bool) else None) for key, value in DEFAULT["boosts"].items()}
    return config


def flat_snow_depth():
    """Depth of flat snow 1.5 m below a level camera: rows below the horizon only."""
    rows = np.arange(HEIGHT, dtype=np.float64)[:, None].repeat(WIDTH, axis=1)
    depth = np.full((HEIGHT, WIDTH), np.nan)
    below = rows > INTRINSICS.cy
    depth[below] = 1.5 * INTRINSICS.fy / (rows[below] - INTRINSICS.cy)
    return depth.astype(np.float32)


class Fake:
    def __init__(self, make):
        self.make = make

    def predict(self, frame):
        return self.make(frame)


def fake_models():
    return {
        "segmenter": Fake(lambda f: SceneMask(np.full(f.image.shape[:2], SceneClass.SNOW, np.uint8))),
        "depth": Fake(lambda f: DepthMap(flat_snow_depth())),
        "calibrator": Fake(lambda f: (INTRINSICS, GravityEstimate(np.array([0.0, 1.0, 0.0]), 0.9))),
    }


def textured_frames(count=20):
    """Random-texture frames, so the camera-motion tracker has corners to follow."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    return [Frame(index=i, time_s=i / 15, image=image) for i in range(count)]


def test_every_stress_clip_finishes(tmp_path):
    if not os.environ.get("SKI_PATHS_STRESS"):
        pytest.skip("Slow: runs the real models on data/raw/stress. Set SKI_PATHS_STRESS=1 to run it")
    from ski_paths.pipeline import run_pipeline

    clips = sorted((ROOT / "data" / "raw" / "stress").glob("*.mp4"))
    assert clips, "No stress clips found"
    for clip in clips:
        output = tmp_path / f"{clip.stem}.mp4"
        run_pipeline(str(clip), str(output), DEFAULT)
        assert output.exists() and output.stat().st_size > 0


def test_no_boosts_are_required(tmp_path, make_video, monkeypatch):
    """A whole video, end to end, with every boost off and fake models: an overlay video comes out."""
    import cv2

    from ski_paths import pipeline

    monkeypatch.setattr(pipeline, "load_perception_models", lambda config: fake_models())
    rng = np.random.default_rng(1)
    colors = [tuple(int(v) for v in rng.integers(150, 255, 3)) for _ in range(75)]  # 2.5 s at 30 fps
    video = make_video(colors, fps=30.0, width=WIDTH, height=HEIGHT)
    output = tmp_path / "out.mp4"
    records = []
    pipeline.run_pipeline(video, str(output), small_config(tmp_path), records)
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    capture.release()
    assert records, "The shot produced overlays rather than falling back to plain frames"


def test_clip_with_no_other_skiers_still_shows_terrain(tmp_path):
    from ski_paths.pipeline import process_shot, run_perception

    config = small_config(tmp_path)
    frames = textured_frames()
    perception = run_perception(frames, {}, config, fake_models(), "test-shot0")
    overlays = process_shot(frames, perception, {}, config)
    assert len(overlays) == len(frames)
    assert all(o.active_tracks == [] and o.predictions == [] for o in overlays)
    assert any(o.difficulty is not None and (o.difficulty.levels > 0).any() for o in overlays)


def test_a_failing_layer_does_not_lose_the_shot(tmp_path, monkeypatch):
    """If the go-around stage crashes, the terrain still renders (error boundary)."""
    from ski_paths import pipeline

    def broken(*args):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(pipeline, "find_detours", broken)
    config = small_config(tmp_path)
    frames = textured_frames(10)
    perception = pipeline.run_perception(frames, {}, config, fake_models(), "test-shot0")
    overlays = pipeline.process_shot(frames, perception, {}, config)
    assert len(overlays) == 10 and all(o.detour is None for o in overlays)


def test_bad_geometry_hides_overlay():
    from ski_paths.confidence import arrow_opacity, overlay_opacity
    from ski_paths.rendering.hud import compose_overlay
    from ski_paths.schemas import Hazard, OverlayFrame

    report = ConfidenceReport(overall=0.05, components={"fit": 0.05})
    assert overlay_opacity(report, DEFAULT) == 0.0
    assert arrow_opacity(report, DEFAULT) == 0.0
    image = np.full((HEIGHT, WIDTH, 3), 200, np.uint8)
    overlay = OverlayFrame(frame=Frame(0, 0.0, image), geometry=None, confidence=report,
                           hazards=[Hazard("static", np.zeros(2), 1.0, 1.0)])
    config = copy.deepcopy(DEFAULT)
    config["terrain"]["show_legend"] = False
    drawn = compose_overlay(overlay, config)
    # Only the "overlay hidden" notice in the bottom-left corner may change: no warning banner on top.
    assert np.array_equal(drawn[: HEIGHT // 2], image[: HEIGHT // 2])


def test_guessed_heading_fades_arrows_but_not_terrain():
    from ski_paths.confidence import arrow_opacity, overlay_opacity

    report = ConfidenceReport(overall=0.9, components={"heading": 0.5})
    assert overlay_opacity(report, DEFAULT) == 1.0
    assert 0 < arrow_opacity(report, DEFAULT) < 1.0
