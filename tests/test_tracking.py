"""Tests for steps 4.3 and 4.4: tracking identities and placing skiers on the snow."""

import numpy as np

from ski_paths.schemas import CameraIntrinsics, CameraPose, Detection, Frame, GeometryFrame, GroundPlane, Track
from ski_paths.tracking.ground_tracks import foot_pixel, ground_point, tracks_to_ground_trajectories
from ski_paths.tracking.tracker import BoxKalman, SkierTracker, estimate_camera_shift

FPS = 15


def tracking_config():
    return {
        "video": {"processing_fps": FPS},
        "tracking": {
            "high_score": 0.5, "low_score": 0.2, "match_iou": 0.3, "confirm_hits": 3,
            "max_missed_seconds": 0.5, "min_track_seconds": 1.0, "compensate_camera_motion": False,
            "max_range_m": 40.0, "max_gap_seconds": 0.5, "smoothing_seconds": 0.0,
        },
        "prediction": {"sample_hz": 5},
    }


def blank_frames(count, height=480, width=640):
    return [Frame(index=i, time_s=i / FPS, image=np.zeros((height, width, 3), np.uint8)) for i in range(count)]


def box(cx, cy, w=20, h=50):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


def test_kalman_learns_constant_velocity():
    kalman = BoxKalman(box(100, 200))
    for step in range(1, 15):
        kalman.predict()
        kalman.update(box(100 + 4 * step, 200))
    kalman.predict()  # No detection: the filter should keep moving at about 4 px per frame
    assert abs((kalman.box[0] + kalman.box[2]) / 2 - (100 + 4 * 15)) < 2


def test_two_skiers_keep_their_ids():
    """Two skiers moving apart keep separate, stable IDs."""
    frames = blank_frames(30)
    detections = [[Detection(box(100 + 3 * i, 200), 0.9), Detection(box(400 - 3 * i, 220), 0.8)] for i in range(30)]
    tracks = SkierTracker(tracking_config()).track_shot(frames, detections)
    assert len(tracks) == 2
    assert all(len(t.frame_indices) == 30 for t in tracks)


def test_short_gap_keeps_the_same_track():
    """A skier hidden for 3 frames (less than max_missed_seconds) continues with the same ID."""
    frames = blank_frames(30)
    detections = [[] if 10 <= i < 13 else [Detection(box(100 + 3 * i, 200), 0.9)] for i in range(30)]
    tracks = SkierTracker(tracking_config()).track_shot(frames, detections)
    assert len(tracks) == 1
    assert len(tracks[0].frame_indices) == 27


def test_one_frame_false_alarm_never_becomes_a_track():
    frames = blank_frames(30)
    detections = [[Detection(box(300, 300), 0.9)] if i == 5 else [] for i in range(30)]
    assert SkierTracker(tracking_config()).track_shot(frames, detections) == []


def test_camera_shift_is_measured_from_texture():
    rng = np.random.default_rng(0)
    texture = (rng.uniform(0, 255, (240, 320)) > 128).astype(np.uint8) * 255
    import cv2

    texture = cv2.GaussianBlur(texture, (5, 5), 0)
    previous = np.dstack([texture] * 3)
    shifted = np.roll(previous, shift=(0, 6), axis=(0, 1))  # Everything moves 6 px right
    affine = estimate_camera_shift(previous, shifted)
    assert affine is not None
    assert abs(affine[0, 2] - 6) < 1 and abs(affine[1, 2]) < 1


# ----- Step 4.4: onto the snow ------------------------------------------------------

INTRINSICS = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
FLAT = GroundPlane(np.array([0.0, -1.0, 0.0]), 1.5, np.array([0.0, 0.0, 1.0]), 0.0, 1.0)
# Ground frame: x right, y downhill (= camera forward here), z up. Camera 1.5 m above the origin.
POSE = CameraPose(rotation=np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), translation=np.array([0, 0, 1.5]))
GEOMETRY = GeometryFrame(0, INTRINSICS, FLAT, POSE, scale=1.0)


def box_on_snow(x, y, height_px=60):
    """A box whose feet stand at ground (x, y) for the level camera above."""
    u = INTRINSICS.cx + INTRINSICS.fx * x / y
    v = INTRINSICS.cy + INTRINSICS.fy * 1.5 / y
    return np.array([u - 10, v - height_px, u + 10, v])


def test_foot_pixel_is_bottom_center():
    assert foot_pixel([10, 20, 30, 80]).tolist() == [20, 80]


def test_foot_lands_where_the_skier_stands():
    point = ground_point(box_on_snow(2.0, 10.0), GEOMETRY, 480, tracking_config())
    assert np.allclose(point, [2.0, 10.0], atol=1e-6)


def test_feet_cut_off_by_the_image_edge_are_rejected():
    assert ground_point(np.array([300.0, 400, 320, 480]), GEOMETRY, 480, tracking_config()) is None


def test_trajectory_is_evenly_resampled_in_meters():
    """A skier moving 1 m downhill per second for 3 s, seen at 15 fps, resampled at 5 Hz."""
    frames = blank_frames(46)
    track = Track(track_id=7)
    for i, frame in enumerate(frames):
        track.frame_indices.append(frame.index)
        track.boxes_xyxy.append(box_on_snow(1.0, 8.0 + frame.time_s))
        track.scores.append(0.9)
    (trajectory,) = tracks_to_ground_trajectories([track], frames, [GEOMETRY] * len(frames), tracking_config())
    assert trajectory.track_id == 7
    assert np.allclose(np.diff(trajectory.times_s), 0.2)
    assert np.allclose(trajectory.xy_m[:, 1], 8.0 + trajectory.times_s, atol=1e-6)
    assert np.allclose(trajectory.xy_m[:, 0], 1.0, atol=1e-6)


def test_long_gap_splits_a_trajectory():
    frames = blank_frames(60)
    track = Track(track_id=1)
    for frame in frames:
        if 25 <= frame.index < 35:  # 10 frames = 0.67 s hidden, longer than max_gap_seconds
            continue
        track.frame_indices.append(frame.index)
        track.boxes_xyxy.append(box_on_snow(0.0, 8.0 + frame.time_s))
        track.scores.append(0.9)
    pieces = tracks_to_ground_trajectories([track], frames, [GEOMETRY] * len(frames), tracking_config())
    assert len(pieces) == 2
