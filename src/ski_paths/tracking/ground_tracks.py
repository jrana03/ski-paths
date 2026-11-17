"""Convert pixel tracks into ground-frame movement. Learning step 4.4."""

from __future__ import annotations


def foot_pixel(box_xyxy):
    """Pseudocode: return the bottom-center point of the skier's box."""
    raise NotImplementedError("Step 4.4")


def tracks_to_ground_trajectories(tracks: list, geometry: list, config: dict) -> list:
    """Return GroundTrajectory objects with camera motion removed.

    Pseudocode:
        for each track:
            for each observation:
                ray = pixel_to_ray(foot_pixel(box), intrinsics)
                point_camera = intersect_ground(ray, ground)
                point_ground = camera_to_ground(point_camera, pose)
            smooth the points
            resample evenly at sample_hz
        return trajectories
    """
    raise NotImplementedError("Step 4.4")
