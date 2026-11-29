"""Tests for step 4.1: box overlap, non-max suppression and detection filtering. No network needed."""

import numpy as np

from ski_paths.perception.detection import box_iou, filter_detections, non_max_suppression, remove_own_body
from ski_paths.schemas import Detection, SceneClass, SceneMask


def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    a = [[0, 0, 10, 10]]
    assert box_iou(a, a)[0, 0] == 1.0
    assert box_iou(a, [[20, 20, 30, 30]])[0, 0] == 0.0
    # Overlap 5 x 10 = 50; union 100 + 100 - 50 = 150.
    assert np.isclose(box_iou(a, [[5, 0, 15, 10]])[0, 0], 50 / 150)


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = [[0, 0, 10, 20], [1, 0, 11, 20], [50, 0, 60, 20]]
    keep = non_max_suppression(boxes, [0.6, 0.9, 0.5], iou_threshold=0.5)
    assert keep.tolist() == [1, 2], "The 0.9 box wins its pair; the far box survives"


def test_filter_keeps_confident_people_of_useful_size():
    boxes = [[0, 0, 10, 40], [0, 0, 10, 40], [0, 0, 10, 8], [0, 0, 10, 40]]
    scores = [0.8, 0.1, 0.9, 0.9]
    classes = [0, 0, 0, 2]  # The last one is a car
    kept = filter_detections(boxes, scores, classes, min_score=0.2, min_height_px=16)
    assert [d.score for d in kept] == [0.8]


def test_own_body_boxes_are_removed():
    labels = np.full((100, 100), SceneClass.SNOW, dtype=np.uint8)
    labels[70:, 40:60] = SceneClass.OWN_BODY  # The filming skier's hands at the bottom
    mask = SceneMask(labels=labels)
    own = Detection(np.array([40.0, 70, 60, 100]), 0.9)
    other = Detection(np.array([10.0, 10, 20, 40]), 0.9)
    assert remove_own_body([own, other], mask, max_overlap=0.3) == [other]
