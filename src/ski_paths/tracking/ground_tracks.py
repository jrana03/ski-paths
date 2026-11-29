"""Convert pixel tracks into ground-frame movement. Learning step 4.4.

The point of a skier that touches the snow is their feet, so the bottom
center of the box is cast as a ray and intersected with the ground plane.
Moving that point into the ground frame removes the filming skier's own
motion: what is left is how the other skier moves on the mountain.
"""

from __future__ import annotations

import numpy as np

from ..geometry.projection import camera_to_ground, intersect_ground, pixel_to_ray
from ..schemas import GroundTrajectory


def foot_pixel(box_xyxy):
    """Bottom-center (u, v) of a box: where the skier stands on the snow."""
    left, _, right, bottom = box_xyxy
    return np.array([(left + right) / 2.0, bottom])


def _moving_average(values, window: int):
    """Centered moving average along axis 0, shrinking the window at the ends so length is kept."""
    if window <= 1 or len(values) < 3:
        return values
    half = window // 2
    out = np.empty_like(values)
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = values[lo:hi].mean(axis=0)
    return out


def _split_at_gaps(times, points, max_gap: float) -> list:
    """Split a time series into pieces wherever two samples are more than max_gap seconds apart."""
    breaks = np.nonzero(np.diff(times) > max_gap)[0] + 1
    return list(zip(np.split(times, breaks), np.split(points, breaks)))


def ground_point(box_xyxy, geometry, image_height: int | None, config: dict):
    """Ground-frame (x, y) meters under a skier's feet, or None if it cannot be trusted.

    Rejected when:
    - the box touches the bottom edge of the image (feet probably cut off)
    - the foot ray does not hit the snow (it points at or above the horizon)
    - the point is further than max_range_m: at shallow angles a pixel of error
      moves the point many meters
    """
    settings = config["tracking"]
    if image_height is not None and box_xyxy[3] >= image_height - 2:
        return None
    ray = pixel_to_ray(foot_pixel(box_xyxy)[None], geometry.intrinsics)
    point_camera, valid = intersect_ground(ray, geometry.ground)
    if not valid[0]:
        return None
    # The plane is in model units; scale turns the point into meters, like the terrain points.
    point_camera = point_camera * geometry.scale
    if np.linalg.norm(point_camera[0]) > float(settings["max_range_m"]):
        return None
    return camera_to_ground(point_camera, geometry.pose)[0, :2]


def tracks_to_ground_trajectories(tracks: list, frames: list, geometry: list, config: dict) -> list:
    """Return GroundTrajectory objects, evenly sampled at prediction.sample_hz.

    For each track: convert each box to a ground point, drop untrusted points,
    split where the track has gaps longer than max_gap_seconds, resample each
    piece evenly in time, then smooth. A track can give several trajectories
    (all with its track_id), or none.
    """
    settings = config["tracking"]
    sample_hz = float(config["prediction"]["sample_hz"])
    max_gap = float(settings["max_gap_seconds"])
    min_seconds = float(settings["min_track_seconds"])
    smooth_window = max(1, int(round(float(settings["smoothing_seconds"]) * sample_hz)))
    # Look up each frame's position in the shot by its video frame index.
    position = {frame.index: i for i, frame in enumerate(frames)}

    trajectories = []
    for track in tracks:
        times, points = [], []
        for frame_index, box in zip(track.frame_indices, track.boxes_xyxy):
            i = position[frame_index]
            point = ground_point(box, geometry[i], frames[i].image.shape[0], config)
            if point is not None:
                times.append(frames[i].time_s)
                points.append(point)
        if len(times) < 2:
            continue
        for piece_times, piece_points in _split_at_gaps(np.array(times), np.array(points), max_gap):
            if piece_times[-1] - piece_times[0] < min_seconds:
                continue
            # Even time steps make the prediction model's job (and its windows) simpler.
            even = np.arange(piece_times[0], piece_times[-1] + 1e-9, 1.0 / sample_hz)
            # np.interp works on one coordinate at a time, so x and y are resampled separately.
            xy = np.stack([np.interp(even, piece_times, piece_points[:, k]) for k in range(2)], axis=1)
            trajectories.append(GroundTrajectory(track_id=track.track_id, times_s=even, xy_m=_moving_average(xy, smooth_window)))
    return trajectories
