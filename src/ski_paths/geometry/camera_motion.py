"""Estimate how the camera moves through the shot. Learning step 2.4.

Ground frame: x across the hill, y downhill, z up, in meters, with the origin
on the snow under the camera at the start of the shot.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..schemas import CameraPose, SceneClass
from .projection import pixel_to_ray, undistort_pixels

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
    """Convert an RGB image to single-channel grayscale for corner detection and optical flow."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def track_static_points(previous_frame, current_frame, previous_mask, max_corners: int = 400) -> PointMatches:
    """Return matching points on things that do not move.

    Corners come only from stationary classes (not people, sky or the skier's
    own body). Each point is tracked forward with optical flow, then back
    again; points that do not return close to where they started are dropped.
    """
    previous_gray, current_gray = _gray(previous_frame.image), _gray(current_frame.image)
    # OpenCV masks are uint8 images where 255 means allowed and 0 means skip.
    allowed = np.isin(previous_mask.labels, STATIC_CLASSES).astype(np.uint8) * 255
    # Shi-Tomasi corner detector: finds up to max_corners strong corners at least
    # minDistance pixels apart. Output shape is N x 1 x 2 (float32 pixel positions).
    corners = cv2.goodFeaturesToTrack(previous_gray, max_corners, qualityLevel=0.01, minDistance=7, mask=allowed)
    if corners is None:
        return PointMatches(np.empty((0, 2)), np.empty((0, 2)), 0.0)

    # Lucas-Kanade optical flow on an image pyramid: finds where each corner moved.
    # Tracking back again and checking the round trip (under 1 pixel) rejects bad matches.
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
    # Round to the nearest pixel and clip so the depth lookup never goes out of bounds.
    cols = np.clip(matches.previous_px[:, 0].round().astype(int), 0, previous_depth.depth_m.shape[1] - 1)
    rows = np.clip(matches.previous_px[:, 1].round().astype(int), 0, previous_depth.depth_m.shape[0] - 1)
    z = previous_depth.depth_m[rows, cols]
    usable = np.isfinite(z) & (z > 0)
    if usable.sum() < 6:
        return None

    # Back-project the previous pixels to 3D camera points (model units): each pixel's ray
    # (lens distortion removed) stretched until its z equals the pixel's depth.
    rays = pixel_to_ray(matches.previous_px[usable], intrinsics)
    object_points = rays * (z[usable] / rays[:, 2])[:, None]
    # K is the 3 x 3 camera intrinsic matrix that OpenCV expects.
    K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1.0]])
    # PnP (Perspective-n-Point) with RANSAC: finds the rotation and translation that
    # project the 3D points onto their current pixels, ignoring matches off by over 2 pixels.
    # The current pixels are undistorted first, so OpenCV can treat the lens as a pinhole (None).
    image_points = undistort_pixels(matches.current_px[usable], intrinsics)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(object_points, image_points, K, None, reprojectionError=2.0)
    if not ok or inliers is None:
        return None
    # Quality combines how many corners survived tracking and how many PnP inliers there were.
    quality = matches.survived * len(inliers) / usable.sum()
    # Rodrigues converts OpenCV's axis-angle rotation vector into a 3 x 3 rotation matrix.
    return StepMotion(rotation=cv2.Rodrigues(rvec)[0], translation=tvec.ravel(), quality=float(quality))


def ground_axes(ground) -> np.ndarray:
    """Rotation whose rows are the ground x, y, z axes written in camera coordinates."""
    z_axis = ground.normal_camera / np.linalg.norm(ground.normal_camera)
    y_axis = ground.downhill_camera
    if np.linalg.norm(y_axis) < 1e-6:  # Flat ground: use the camera's forward direction instead
        forward = np.array([0.0, 0.0, 1.0])
        y_axis = forward - (forward @ z_axis) * z_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    # The third axis completes a right-handed frame.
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
    # Start directly above the ground-frame origin at the camera height, converted to meters.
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
            # Nudge height a fraction of the way toward the measured value each frame, limiting drift.
            translation[2] += height_correction * (measured_height - translation[2])
        poses.append(CameraPose(rotation=rotation.copy(), translation=translation.copy(), tracking_quality=quality))
    return poses
