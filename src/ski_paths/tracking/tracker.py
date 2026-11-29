"""Keep each skier's identity across frames. Learning step 4.3.

A small tracker in the style of SORT and ByteTrack, written out so every part
is visible:

1. Camera motion compensation: a POV camera shakes and turns, which moves every
   box on screen. Estimate that image motion from the background and apply it
   to each track's predicted box before matching.
2. Kalman filter: each track predicts where its box will be next, assuming
   constant velocity, and blends that prediction with each new detection.
3. Hungarian algorithm: match predicted boxes to detections so the total
   overlap (IoU) is as large as possible.
4. Two rounds of matching (the ByteTrack idea): confident detections first,
   then weak ones, which often belong to a partly hidden skier.
5. Lifecycle: tracks are tentative until matched confirm_hits times, and retire
   after max_missed_seconds without a match.

Not included: appearance re-identification, which reconnects a skier after a
long occlusion. Ultralytics' BoT-SORT has it if you want to compare.
"""

from __future__ import annotations

import numpy as np

from ..perception.detection import box_iou
from ..schemas import SceneClass, Track


# ----- Kalman filter ----------------------------------------------------------------


def box_to_state(box):
    """(left, top, right, bottom) -> (center x, center y, width, height)."""
    left, top, right, bottom = box
    return np.array([(left + right) / 2, (top + bottom) / 2, right - left, bottom - top], dtype=np.float64)


def state_to_box(state):
    """(center x, center y, width, height, ...) -> (left, top, right, bottom)."""
    cx, cy, w, h = state[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class BoxKalman:
    """Constant-velocity Kalman filter over a box.

    State x (8 numbers): center x, center y, width, height, and the rate of
    change of each, in pixels and pixels per frame. P is the 8 x 8 covariance:
    how unsure the filter is about each number and how errors are related.
    """

    def __init__(self, box):
        self.x = np.concatenate([box_to_state(box), np.zeros(4)])
        h = self.x[3]
        # Position is known roughly from the detection; velocity is unknown at first, so very uncertain.
        self.P = np.diag(np.square([0.1 * h, 0.1 * h, 0.1 * h, 0.1 * h, h, h, 0.5 * h, 0.5 * h]))
        # F moves the state one frame forward: position += velocity.
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        # H picks the measured part (the box) out of the state.
        self.H = np.eye(4, 8)

    def _noise(self):
        """Noise scales with box height: a near (big) skier moves more pixels per frame than a far one."""
        h = max(self.x[3], 1.0)
        process = np.diag(np.square([0.05 * h, 0.05 * h, 0.05 * h, 0.05 * h, 0.02 * h, 0.02 * h, 0.01 * h, 0.01 * h]))
        measurement = np.diag(np.square([0.05 * h, 0.05 * h, 0.05 * h, 0.05 * h]))
        return process, measurement

    def predict(self):
        """Step forward one frame. Uncertainty grows (P gets bigger) because nothing was measured."""
        process, _ = self._noise()
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)  # A box cannot shrink below one pixel
        self.P = self.F @ self.P @ self.F.T + process

    def update(self, box):
        """Blend in a detection. The Kalman gain K decides how much to trust it versus the prediction."""
        _, measurement = self._noise()
        innovation = box_to_state(box) - self.H @ self.x  # How far the detection is from the prediction
        S = self.H @ self.P @ self.H.T + measurement  # Expected spread of that difference
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def shift(self, affine):
        """Apply camera motion (a 2 x 3 image transform) to the box center, size and velocity."""
        linear = affine[:, :2]
        self.x[:2] = linear @ self.x[:2] + affine[:, 2]
        self.x[4:6] = linear @ self.x[4:6]
        # A uniform zoom (scale part of the transform) also resizes the box.
        zoom = np.sqrt(abs(np.linalg.det(linear)))
        self.x[2:4] *= zoom
        self.x[6:8] *= zoom

    @property
    def box(self):
        return state_to_box(self.x)


# ----- Camera motion compensation ---------------------------------------------------


def estimate_camera_shift(previous_image, image, previous_mask=None):
    """Return a 2 x 3 transform mapping previous-frame pixels to this frame, or None.

    Tracks corners on the background (not people, not the skier's own body) with
    optical flow, then fits a similarity transform (shift, rotation, uniform
    zoom) with RANSAC so a few points on moving things cannot spoil it.
    """
    import cv2

    previous_gray = cv2.cvtColor(previous_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    allowed = None
    if previous_mask is not None:
        moving = (previous_mask.labels == SceneClass.PERSON) | (previous_mask.labels == SceneClass.OWN_BODY)
        allowed = (~moving).astype(np.uint8) * 255
    corners = cv2.goodFeaturesToTrack(previous_gray, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=allowed)
    if corners is None or len(corners) < 10:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, corners, None)
    good = status.ravel() == 1
    if good.sum() < 10:
        return None
    affine, _ = cv2.estimateAffinePartial2D(corners[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return affine


# ----- Tracker ----------------------------------------------------------------------


class _LiveTrack:
    """A track while the shot is being processed (the output Track is built from it at the end)."""

    def __init__(self, track_id: int, detection, frame_index: int):
        self.track_id = track_id
        self.filter = BoxKalman(detection.box_xyxy)
        self.hits = 1  # Total matches so far
        self.missed = 0  # Frames in a row with no match
        self.confirmed = False
        self.output = Track(track_id=track_id)
        self._record(frame_index, detection.score)

    def _record(self, frame_index: int, score: float):
        # The filtered box is stored, not the raw detection: it jitters less.
        self.output.frame_indices.append(frame_index)
        self.output.boxes_xyxy.append(self.filter.box)
        self.output.scores.append(score)

    def matched(self, detection, frame_index: int, confirm_hits: int):
        self.filter.update(detection.box_xyxy)
        self.hits += 1
        self.missed = 0
        self.confirmed = self.confirmed or self.hits >= confirm_hits
        self._record(frame_index, detection.score)


def match_by_iou(tracks: list, detections: list, min_iou: float) -> tuple:
    """Hungarian matching on IoU. Returns (pairs of (track i, detection j), unmatched tracks, unmatched detections).

    linear_sum_assignment minimizes a total cost, so the cost is 1 - IoU.
    Pairs overlapping less than min_iou are rejected even if the algorithm chose them.
    """
    from scipy.optimize import linear_sum_assignment

    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))
    iou = box_iou([t.filter.box for t in tracks], [d.box_xyxy for d in detections])
    rows, cols = linear_sum_assignment(1.0 - iou)
    pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
    matched_tracks = {r for r, _ in pairs}
    matched_detections = {c for _, c in pairs}
    return (
        pairs,
        [i for i in range(len(tracks)) if i not in matched_tracks],
        [j for j in range(len(detections)) if j not in matched_detections],
    )


class SkierTracker:
    def __init__(self, config: dict):
        """Read the tracking settings; times are converted to frames using processing_fps."""
        settings = config["tracking"]
        fps = float(config["video"]["processing_fps"])
        self.high_score = float(settings["high_score"])
        self.low_score = float(settings["low_score"])
        self.match_iou = float(settings["match_iou"])
        self.confirm_hits = int(settings["confirm_hits"])
        self.max_missed = max(1, int(round(float(settings["max_missed_seconds"]) * fps)))
        self.min_length = max(1, int(round(float(settings["min_track_seconds"]) * fps)))
        self.compensate = bool(settings.get("compensate_camera_motion", True))

    def track_shot(self, frames: list, detections_per_frame: list, masks: list | None = None) -> list:
        """Return a Track for each distinct skier in one shot.

        frames and detections_per_frame line up one to one. masks (optional
        SceneMasks) keep people out of the camera-motion estimate.
        """
        live, finished = [], []
        next_id = 1
        for i, (frame, detections) in enumerate(zip(frames, detections_per_frame)):
            # 1. Move every track's box by the camera's own motion, then by the skier's predicted motion.
            if self.compensate and i > 0 and live:
                affine = estimate_camera_shift(frames[i - 1].image, frame.image, masks[i - 1] if masks else None)
                if affine is not None:
                    for track in live:
                        track.filter.shift(affine)
            for track in live:
                track.filter.predict()

            # 2. First round: confident detections against every live track.
            strong = [d for d in detections if d.score >= self.high_score]
            weak = [d for d in detections if self.low_score <= d.score < self.high_score]
            pairs, left_tracks, left_strong = match_by_iou(live, strong, self.match_iou)
            for t, d in pairs:
                live[t].matched(strong[d], frame.index, self.confirm_hits)

            # 3. Second round: weak detections can only continue an existing confirmed track, never start one.
            remaining = [live[t] for t in left_tracks if live[t].confirmed]
            pairs, _, _ = match_by_iou(remaining, weak, self.match_iou)
            continued = set()
            for t, d in pairs:
                remaining[t].matched(weak[d], frame.index, self.confirm_hits)
                continued.add(id(remaining[t]))

            # 4. Unmatched tracks count a miss; unmatched strong detections start new tentative tracks.
            for t in left_tracks:
                if id(live[t]) not in continued:
                    live[t].missed += 1
            for d in left_strong:
                live.append(_LiveTrack(next_id, strong[d], frame.index))
                next_id += 1

            # 5. Retire tracks missing too long, and tentative tracks that missed even once (likely false alarms).
            still = []
            for track in live:
                if track.missed > self.max_missed or (not track.confirmed and track.missed > 0):
                    finished.append(track)
                else:
                    still.append(track)
            live = still
        finished.extend(live)

        # Only confirmed tracks that were seen long enough become output.
        return [
            t.output for t in finished if t.confirmed and len(t.output.frame_indices) >= self.min_length
        ]
