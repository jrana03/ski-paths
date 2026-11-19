"""Tests for step 1.1: reading video."""

import pytest

from conftest import RED
from ski_paths.ingest.video import iter_frames, probe_video


def test_probe_reads_properties(make_video):
    path = make_video([RED] * 30, fps=30.0, width=64, height=48)
    info = probe_video(path)
    assert (info.width, info.height) == (64, 48)
    assert info.fps == pytest.approx(30.0)
    assert info.frame_count == 30


def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_video(str(tmp_path / "missing.mp4"))


def test_frames_are_rgb(make_video, config):
    """A red video must come out red: channel 0 high, channel 2 low."""
    path = make_video([RED] * 5)
    frame = next(iter_frames(path, config))
    red, green, blue = frame.image[24, 32]
    assert red > 150 and blue < 100, f"Expected red, got RGB {(red, green, blue)}"


def test_frames_resized_to_processing_width(make_video, config):
    path = make_video([RED] * 5, width=128, height=96)
    frame = next(iter_frames(path, config))
    assert frame.image.shape == (48, 64, 3)


def test_sampling_reaches_processing_fps(make_video, config):
    """60 frames at 30 fps is 2 seconds; at 15 fps that keeps 30 frames."""
    path = make_video([RED] * 60, fps=30.0)
    frames = list(iter_frames(path, config))
    assert len(frames) == 30
    gaps = [b.time_s - a.time_s for a, b in zip(frames, frames[1:])]
    assert all(gap == pytest.approx(1 / 15) for gap in gaps)


def test_slow_video_keeps_every_frame(make_video, config):
    path = make_video([RED] * 20, fps=10.0)
    assert len(list(iter_frames(path, config))) == 20


def test_end_frame_is_exclusive(make_video, config):
    path = make_video([RED] * 30, fps=15.0)
    frames = list(iter_frames(path, config, end_frame=10))
    assert [f.index for f in frames] == list(range(10))
