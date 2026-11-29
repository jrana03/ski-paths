"""Metrics for detection and tracking. Learning steps 4.2 and 4.3.

Written out by hand so you can see what the numbers mean. Libraries such as
pycocotools (mAP) and TrackEval (IDF1) are the standard tools; once yours
work, compare with them on the same labels.
"""

from __future__ import annotations

import numpy as np

from ..perception.detection import box_iou


def match_detections(predicted: list, labeled_boxes, iou_threshold: float = 0.5) -> list:
    """For one image, return (score, is_correct) for each predicted Detection.

    Predictions are taken from best score to worst. Each one claims the labeled
    box it overlaps most, if that box is unclaimed and the IoU reaches
    iou_threshold; otherwise it is a false positive. A second box on the same
    skier is therefore a false positive too.
    """
    labeled = np.asarray(labeled_boxes, dtype=np.float64).reshape(-1, 4)
    order = sorted(predicted, key=lambda d: -d.score)
    claimed = np.zeros(len(labeled), dtype=bool)
    results = []
    for detection in order:
        if len(labeled) == 0:
            results.append((detection.score, False))
            continue
        overlaps = box_iou(detection.box_xyxy, labeled)[0]
        overlaps[claimed] = -1.0  # A labeled skier can only be found once
        best = int(np.argmax(overlaps))
        correct = overlaps[best] >= iou_threshold
        if correct:
            claimed[best] = True
        results.append((detection.score, bool(correct)))
    return results


def precision_recall(predictions: dict, labels: dict, iou_threshold: float = 0.5) -> tuple:
    """Precision and recall at every score cut-off, over a whole set of images.

    predictions: {image id: list of Detection}; labels: {image id: N x 4 boxes}.
    Returns (precision array, recall array, scores array), best score first.
    Reading across them shows the trade-off of each possible score threshold.
    """
    results = []
    for image_id, boxes in labels.items():
        results.extend(match_detections(predictions.get(image_id, []), boxes, iou_threshold))
    total_labeled = sum(len(np.asarray(b).reshape(-1, 4)) for b in labels.values())
    if not results or total_labeled == 0:
        return np.array([]), np.array([]), np.array([])
    results.sort(key=lambda r: -r[0])
    scores = np.array([r[0] for r in results])
    correct = np.array([r[1] for r in results], dtype=np.float64)
    true_positives = np.cumsum(correct)
    precision = true_positives / np.arange(1, len(correct) + 1)
    recall = true_positives / total_labeled
    return precision, recall, scores


def detection_map(predictions: dict, labels: dict, iou_threshold: float = 0.5) -> float:
    """Average precision (AP) at one IoU threshold; with one class ("skier") it equals mAP.

    AP is the area under the precision-recall curve, after making precision
    never increase as recall grows (the "all-point interpolation" used by
    Pascal VOC and COCO). 1.0 = every skier found with no false alarms.
    COCO's headline mAP averages this over IoU thresholds 0.5 to 0.95.
    """
    precision, recall, _ = precision_recall(predictions, labels, iou_threshold)
    if len(precision) == 0:
        return 0.0
    # Pad so the curve starts at recall 0 and ends at the last recall reached.
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    # Running maximum from the right: the best precision achievable at this recall or higher.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def tracking_idf1(tracks: list, labels: dict, iou_threshold: float = 0.5) -> float:
    """IDF1: how well track identities agree with labeled identities, 0 to 1.

    labels: {labeled skier id: {frame index: box}}. tracks: list of Track.

    Each labeled skier is paired with at most one track, choosing the pairing
    (Hungarian algorithm) that maximizes IDTP, the number of frames where a
    paired track overlaps its skier. Then
        IDF1 = 2 * IDTP / (labeled boxes + tracked boxes)
    A tracker that swaps IDs halfway scores about 0.5 for that skier, even if
    every box is in the right place.
    """
    from scipy.optimize import linear_sum_assignment

    labeled_ids = list(labels)
    total_labeled = sum(len(frames) for frames in labels.values())
    total_tracked = sum(len(t.frame_indices) for t in tracks)
    if total_labeled + total_tracked == 0:
        return 1.0
    if not labeled_ids or not tracks:
        return 0.0

    # agree[i, j] = frames where track j overlaps labeled skier i well enough.
    agree = np.zeros((len(labeled_ids), len(tracks)))
    for j, track in enumerate(tracks):
        for frame_index, box in zip(track.frame_indices, track.boxes_xyxy):
            for i, skier in enumerate(labeled_ids):
                labeled_box = labels[skier].get(frame_index)
                if labeled_box is not None and box_iou(box, labeled_box)[0, 0] >= iou_threshold:
                    agree[i, j] += 1
    rows, cols = linear_sum_assignment(-agree)  # Negative, because it minimizes
    idtp = agree[rows, cols].sum()
    return float(2 * idtp / (total_labeled + total_tracked))
