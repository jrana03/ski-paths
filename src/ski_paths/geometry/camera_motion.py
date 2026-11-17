"""Estimate how the camera moves through the shot. Learning step 2.4."""

from __future__ import annotations


def track_static_points(previous_frame, current_frame, previous_mask):
    """Return matching points on things that do not move.

    Pseudocode:
        find corners on stationary classes, not people, sky or own body
        follow them into the current frame using optical flow
        check by tracking backward and discard unstable points
        return matched point pairs and the fraction that survived
    """
    raise NotImplementedError("Step 2.4")


def estimate_step_motion(matches, previous_depth, intrinsics):
    """Estimate the camera's rotation and translation between two frames.

    Pseudocode:
        convert previous points to 3D using their depth
        solve for motion from 3D-to-2D matches using PnP with RANSAC
        return rotation, translation and tracking quality
    """
    raise NotImplementedError("Step 2.4")


def integrate_poses(step_motions: list, first_ground, scale: float) -> list:
    """Chain frame-to-frame motion into one ground-frame path.

    Pseudocode:
        define the ground frame from the first ground plane
        pose = camera pose at the start of the shot
        for each step:
            pose = pose combined with the step
            gently correct height and tilt using the current ground plane
            append pose
        return poses

    Small errors add up over time, so the plane correction matters.
    """
    raise NotImplementedError("Step 2.4")
