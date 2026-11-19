"""Shared test helpers: tiny synthetic videos, so tests need no real footage."""

import cv2
import numpy as np
import pytest


@pytest.fixture
def config():
    return {
        "video": {"processing_width": 64, "processing_fps": 15},
        "shots": {"detector_threshold": 27.0, "min_shot_seconds": 2.0},
    }


@pytest.fixture
def make_video(tmp_path):
    """Write a video of solid-color frames and return its path.

    colors_rgb: one RGB color per frame. Written with plain OpenCV, so these
    files do not depend on the code being tested.
    """

    def _make(colors_rgb, fps=30.0, width=64, height=48, name="test.mp4"):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        assert writer.isOpened()
        for rgb in colors_rgb:
            frame_rgb = np.full((height, width, 3), rgb, dtype=np.uint8)
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        return str(path)

    return _make


RED = (230, 20, 20)
BLUE = (20, 20, 230)
