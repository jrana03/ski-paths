"""Tests for step 1.2: splitting at editing cuts."""

from conftest import BLUE, RED
from ski_paths.ingest.shots import split_into_shots


def assert_shots_cover_video(shots, frame_count):
    """Shots must start at 0, touch each other, and end at the last frame (exclusive)."""
    assert shots[0].start_frame == 0
    for earlier, later in zip(shots, shots[1:]):
        assert earlier.end_frame == later.start_frame, "Shots must not gap or overlap"
    assert shots[-1].end_frame == frame_count, (
        f"Last shot ends at {shots[-1].end_frame}, but end_frame is exclusive "
        f"and the video has {frame_count} frames"
    )


def test_unedited_video_is_one_shot_covering_all_frames(make_video, config):
    path = make_video([RED] * 90)
    shots = split_into_shots(path, config)
    assert len(shots) == 1
    assert_shots_cover_video(shots, 90)


def test_cut_splits_into_two_shots(make_video, config):
    path = make_video([RED] * 60 + [BLUE] * 60)
    shots = split_into_shots(path, config)
    assert len(shots) == 2
    assert abs(shots[1].start_frame - 60) <= 1
    assert_shots_cover_video(shots, 120)


def test_short_shots_are_not_plannable(make_video, config):
    """At 30 fps, 30 frames is 1 second: shorter than min_shot_seconds."""
    path = make_video([RED] * 30 + [BLUE] * 90)
    shots = split_into_shots(path, config)
    assert [shot.plannable for shot in shots] == [False, True]
