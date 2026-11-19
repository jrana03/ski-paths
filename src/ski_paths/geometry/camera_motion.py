"""Estimate how the camera moves through the shot. Learning step 2.4.

Ground frame: x across the hill, y downhill, z up, in meters, with the origin
on the snow under the camera at the start of the shot.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..schemas import CameraPose, SceneClass

STATIC_CLASSES = (SceneClass.SNOW, SceneClass.TREE, SceneClass.ROCK, SceneClass.FENCE_OR_POLE)


@dataclass
class PointMatches:
    previous_px: np.ndarray  # N x 2
    current_px: np.ndarray  # N x 2
    survived: float  # Fraction of starting corners that passed every check


@dataclass
class StepMotion:
    """Moves points from the previous camera frame into the current one: X_cur = R X_prev + t."""

    rotation: np.ndarray
    translation: np.ndarray  # Model units (not yet meters)
    quality: float


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def track_static_points(previous_frame, current_frame, previous_mask, max_corners: int = 400) -> PointMatches:
    """Return matching points on things that do not move.

    Corners come only from stationary classes (not people, sky or the skier's
    own body). Each point is tracked forward with optical flow, then back
    again; points that do not return close to where they started are dropped.
    """
    previous_gray, current_gray = _gray(previous_frame.image), _gray(current_frame.image)
    allowed = np.isin(previous_mask.labels, STATIC_CLASSES).astype(np.uint8) * 255
    corners = cv2.goodFeaturesToTrack(previous_gray, max_corners, qualityLevel=0.01, minDistance=7, mask=allowed)
    if corners is None:
        return PointMatches(np.empty((0, 2)), np.empty((0, 2)), 0.0)

    forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, corners, None)
    backward, ok_backward, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward, None)
    round_trip_error = np.linalg.norm(corners - backward, axis=2).ravel()
    keep = ok_forward.ravel().astype(bool) & ok_backward.ravel().astype(bool) & (round_trip_error < 1.0)
    return PointMatches(
        previous_px=corners.reshape(-1, 2)[keep],
        current_px=forward.reshape(-1, 2)[keep],
        survived=float(keep.mean()),
    )


def estimate_step_motion(matches: PointMatches, previous_depth, intrinsics) -> StepMotion | None:
    """Estimate the camera's rotation and translation between two frames.

    Previous points become 3D using their depth, then PnP with RANSAC finds the
    camera motion that best explains where they appear in the current frame.
    """
    if len(matches.previous_px) < 6:
        return None
    cols = np.clip(matches.previous_px[:, 0].round().astype(int), 0, previous_depth.depth_m.shape[1] - 1)
    rows = np.clip(matches.previous_px[:, 1].round().astype(int), 0, previous_depth.depth_m.shape[0] - 1)
    z = previous_depth.depth_m[rows, cols]
    usable = np.isfinite(z) & (z > 0)
    if usable.sum() < 6:
        return None

    x = (matches.previous_px[usable, 0] - intrinsics.cx) / intrinsics.fx * z[usable]
    y = (matches.previous_px[usable, 1] - intrinsics.cy) / intrinsics.fy * z[usable]
    object_points = np.stack([x, y, z[usable]], axis=1)
    K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1.0]])
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, matches.current_px[usable].astype(np.float64), K, None, reprojectionError=2.0
    )
    if not ok or inliers is None:
        return None
    quality = matches.survived * len(inliers) / usable.sum()
    return StepMotion(rotation=cv2.Rodrigues(rvec)[0], translation=tvec.ravel(), quality=float(quality))


def ground_axes(ground) -> np.ndarray:
    """Rotation whose rows are the ground x, y, z axes written in camera coordinates."""
    z_axis = ground.normal_camera / np.linalg.norm(ground.normal_camera)
    y_axis = ground.downhill_camera
    if np.linalg.norm(y_axis) < 1e-6:  # Flat ground: use the camera's forward direction instead
        forward = np.array([0.0, 0.0, 1.0])
        y_axis = forward - (forward @ z_axis) * z_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    return np.stack([x_axis, y_axis, z_axis])


def integrate_poses(step_motions: list, first_ground, scale: float, planes: list | None = None,
                    height_correction: float = 0.1) -> list:
    """Chain frame-to-frame motion into one ground-frame pose per frame.

    step_motions has one entry per pair of frames (None where tracking failed,
    which keeps the camera still).

    planes, if given, has one smoothed plane per frame and limits drift:
    - Rotation comes straight from each frame's plane. Up (the normal) and
      downhill are fixed directions in the world, so they define the ground
      axes without adding up small rotation errors from frame to frame.
    - Height is gently pulled toward the height measured from the plane.
    Without planes, rotations are chained from the step motions instead.
    """
    rotation = ground_axes(first_ground)
    translation = np.array([0.0, 0.0, abs(first_ground.offset) * scale])
    poses = [CameraPose(rotation=rotation, translation=translation, tracking_quality=1.0)]

    for i, step in enumerate(step_motions, start=1):
        plane = planes[i] if planes is not None else None
        quality = 0.0
        if step is not None:
            step_back = step.rotation.T
            rotation = ground_axes(plane) if plane is not None else rotation @ step_back
            # The previous camera sits at step.translation in this camera's frame.
            translation = translation - rotation @ (step.translation * scale)
            quality = step.quality
        elif plane is not None:
            rotation = ground_axes(plane)
        if plane is not None:
            measured_height = abs(plane.offset) * scale
            translation = translation.copy()
            translation[2] += height_correction * (measured_height - translation[2])
        poses.append(CameraPose(rotation=rotation.copy(), translation=translation.copy(), tracking_quality=quality))
    return poses
