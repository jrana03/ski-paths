"""Connect all stages, from an input video to an overlay video.

Keep this file short. It decides the order of work; every real calculation
lives in a stage module. It grows at the end of each milestone.
"""

from __future__ import annotations

from .schemas import SkiStyle


def run_pipeline(video_path: str, output_path: str, style: SkiStyle, config: dict) -> None:
    """Process a complete video.

    Pseudocode:
        info = probe_video(video_path)
        shots = split_into_shots(video_path, config)
        boosts = load optional boosts that are enabled and available

        for each shot long enough to plan on:
            try:
                overlays = process_shot(shot, style, boosts, config)
            except a recoverable stage failure:
                log the reason
                overlays = the shot's frames with no overlay
            render overlays and append them to output_path

    A bad shot must never end the whole run.
    """
    raise NotImplementedError("Build progressively: steps 1.8, 2.5, 3.6, 4.5, 5.6")


def process_shot(shot, style: SkiStyle, boosts: dict, config: dict) -> list:
    """Turn one continuous shot into a list of OverlayFrame objects.

    Pseudocode:
        frames = load the shot's normalized frames
        perception = run_perception(frames, boosts, config)
        geometry = build_geometry(frames, perception, boosts, config)
        tracks, trajectories = follow_skiers(frames, geometry, config)

        overlays = empty list
        for each planning tick:
            predictions = predict current skiers' movement
            grid = build_local_grid(perception, geometry, config)
            path = plan_path(grid, predictions, style, config)
            confidence = score_frame(...)
            add an OverlayFrame for this moment

        fill frames between ticks by interpolation
        return overlays
    """
    raise NotImplementedError("Build progressively: steps 2.5, 3.6, 4.5, 5.6")


def run_perception(frames: list, boosts: dict, config: dict) -> dict:
    """Run the pre-trained scene models.

    Pseudocode:
        masks = cached SceneSegmenter output per frame
        depth = cached DepthEstimator output per frame
        raw_calibration = cached CameraCalibrator output per frame
        intrinsics = one lens estimate for the whole shot
        gravity = time-smoothed gravity per frame, or IMU gravity if boosted
        return these together
    """
    raise NotImplementedError("Step 1.8")


def build_geometry(frames: list, perception: dict, boosts: dict, config: dict) -> list:
    """Create a GeometryFrame for each frame.

    Pseudocode:
        ground_planes = fit and smooth the ground for each frame
        scale = estimate one real-world scale for the shot
        poses = estimate camera motion between frames
        combine these into GeometryFrame objects
    """
    raise NotImplementedError("Step 2.5")


def follow_skiers(frames: list, geometry: list, config: dict) -> tuple:
    """Find other skiers and convert their movement into ground coordinates.

    Pseudocode:
        detections = SkierDetector output per frame
        tracks = SkierTracker output
        trajectories = tracks_to_ground_trajectories(tracks, geometry)
        return tracks, trajectories
    """
    raise NotImplementedError("Step 4.5")
