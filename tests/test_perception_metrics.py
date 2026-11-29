"""Tests for steps 4.2 and 4.3: mAP and IDF1 on tiny hand-made examples."""

import numpy as np

from ski_paths.evaluation.perception_metrics import detection_map, tracking_idf1
from ski_paths.schemas import Detection, Track

SKIER_A = np.array([0.0, 0, 10, 30])
SKIER_B = np.array([50.0, 0, 60, 30])


def test_perfect_detections_score_one():
    labels = {"img1": [SKIER_A, SKIER_B]}
    predictions = {"img1": [Detection(SKIER_A, 0.9), Detection(SKIER_B, 0.8)]}
    assert detection_map(predictions, labels) == 1.0


def test_confident_false_alarm_lowers_ap():
    labels = {"img1": [SKIER_A]}
    predictions = {"img1": [Detection(np.array([100.0, 100, 110, 130]), 0.95), Detection(SKIER_A, 0.5)]}
    # Recall reaches 1 only at precision 1/2, so AP = 0.5.
    assert np.isclose(detection_map(predictions, labels), 0.5)


def test_missed_skier_halves_ap():
    labels = {"img1": [SKIER_A, SKIER_B]}
    predictions = {"img1": [Detection(SKIER_A, 0.9)]}
    assert np.isclose(detection_map(predictions, labels), 0.5)


def make_track(track_id, frames, box):
    return Track(track_id=track_id, frame_indices=list(frames), boxes_xyxy=[box] * len(frames), scores=[0.9] * len(frames))


def test_idf1_perfect_tracking_is_one():
    labels = {"a": {f: SKIER_A for f in range(10)}}
    assert tracking_idf1([make_track(1, range(10), SKIER_A)], labels) == 1.0


def test_idf1_id_switch_halfway_scores_half():
    """Every box is right, but the ID changes halfway, so only half the frames count."""
    labels = {"a": {f: SKIER_A for f in range(10)}}
    tracks = [make_track(1, range(5), SKIER_A), make_track(2, range(5, 10), SKIER_A)]
    assert np.isclose(tracking_idf1(tracks, labels), 2 * 5 / (10 + 10))
