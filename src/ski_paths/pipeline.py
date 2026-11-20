"""Connect all stages, from an input video to an overlay video.

Keep this file short. It decides the order of work; every real calculation
lives in a stage module. It grows at the end of each milestone.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .cache import cached_stage
from .ingest.shots import split_into_shots
from .ingest.video import iter_frames
from .perception.calibration import combine_intrinsics, smooth_gravity
from .perception.segmentation import mark_own_body
from .confidence import overlay_opacity, score_frame
from .geometry.camera_motion import estimate_step_motion, integrate_poses, track_static_points
from .geometry.ground import depth_to_points, fit_ground_plane, smooth_ground
from .geometry.scale import combine_scale, scale_from_camera_height
from .rendering.debug import draw_depth, draw_gravity, draw_ground_grid, draw_scene_mask, write_debug_video
from .schemas import GeometryFrame
import numpy as np

log = logging.getLogger(__name__)


def run_pipeline(video_path: str, output_path: str, config: dict) -> list:
    """Process a complete video.

    Output: the snow colored by beginner difficulty, other skiers highlighted
    with their predicted movement, and arrows around anything in the way.

    Pseudocode:
        info = probe_video(video_path)
        shots = split_into_shots(video_path, config)
        boosts = load optional boosts that are enabled and available

        for each usable shot:
            try:
                overlays = process_shot(shot, boosts, config)
            except a recoverable stage failure:
                log the reason
                overlays = the shot's frames with no overlay
            render overlays and append them to output_path

    A bad shot must never end the whole run.

    Milestone 2 version: every shot becomes a debug video (mask, horizon,
    ground grid faded by confidence, depth panel). Later milestones replace the debug frames with process_shot.
    Returns a list of human-readable notes about shots that failed.
    """
    shots = split_into_shots(video_path, config)
    boosts: dict = {}
    models = load_perception_models(config)
    video_id = Path(video_path).stem
    notes = []

    def all_frames():
        for shot in shots:
            frames = list(iter_frames(video_path, config, shot.start_frame, shot.end_frame))
            if not frames:
                continue
            try:
                perception = run_perception(frames, boosts, config, models, f"{video_id}-shot{shot.shot_id}")
                geometry = build_geometry(frames, perception, boosts, config)
                yield from debug_frames(frames, perception, geometry, config)
            except Exception as error:  # A bad shot must not end the run.
                log.warning("Shot %d failed: %s", shot.shot_id, error)
                notes.append(f"shot {shot.shot_id}: no overlay ({error})")
                for frame in frames:
                    yield draw_depth(frame.image, _blank_depth(frame.image))

    write_debug_video(all_frames(), output_path, float(config["video"]["processing_fps"]))
    return notes


def _blank_depth(image):
    import numpy as np

    from .schemas import DepthMap

    return DepthMap(depth_m=np.full(image.shape[:2], np.nan, dtype=np.float32))


def debug_frames(frames: list, perception: dict, geometry: list | None = None, config: dict | None = None):
    """Yield one debug image per frame: overlays on the left, depth on the right.

    With geometry, the ground grid is drawn at an opacity set by the confidence score.
    """
    previous = None
    for i, frame in enumerate(frames):
        image = draw_scene_mask(frame.image, perception["masks"][i])
        image = draw_gravity(image, perception["gravity"][i], perception["intrinsics"])
        if geometry is not None:
            report = score_frame(
                perception["masks"][i], geometry[i], previous, config, perception["gravity"][i].confidence
            )
            if i % 20 == 0:
                print(i, report.components, round(float(np.degrees(geometry[i].ground.slope_radians)), 1))
            image = draw_ground_grid(image, geometry[i], config, overlay_opacity(report, config))
            previous = geometry[i]
        yield draw_depth(image, perception["depth"][i])


def process_shot(shot, boosts: dict, config: dict) -> list:
    """Turn one continuous shot into a list of OverlayFrame objects.

    Pseudocode:
        frames = load the shot's normalized frames
        perception = run_perception(frames, boosts, config)
        geometry = build_geometry(frames, perception, boosts, config)
        terrain = map_terrain(frames, perception, geometry, config)          # Milestone 3
        tracks, trajectories = follow_skiers(frames, geometry, config)      # Milestone 4
        predictions = predict_skiers(trajectories, frames, config)          # Milestone 5
        detours = find_detours(frames, geometry, terrain, predictions, config)  # Milestone 6

        for each frame:
            confidence = score_frame(...)
            add an OverlayFrame with that frame's grid, difficulty, active tracks,
                predictions, hazards and detour

    Build it up one milestone at a time: each new layer is optional, so the
    output keeps working while later layers are still empty.
    """
    raise NotImplementedError("Build progressively: steps 3.5, 4.5, 5.6, 6.4")


def map_terrain(frames: list, perception: dict, geometry: list, config: dict) -> list:
    """Return (TerrainGrid, TerrainDifficulty) for each frame. Milestone 3.

    Other skiers are not obstacles here: they move, so Milestone 6 handles
    them using predictions. The snow they hide stays uncolored until seen.

    Pseudocode:
        results = empty list
        previous = None
        for each frame:
            grid = build_local_grid(mask, geometry, config)
            add local slopes and roughness with fit_local_slopes
            difficulty = rate_beginner_difficulty(grid, config)
            difficulty = smooth_difficulty_in_time(previous, difficulty, config)
            results.append((grid, difficulty))
            previous = difficulty
        return results
    """
    raise NotImplementedError("Step 3.5")


def predict_skiers(trajectories: list, frames: list, config: dict) -> dict:
    """Return {frame index: list of MotionPrediction} at prediction.update_hz. Milestone 5.

    Pseudocode:
        predictor = LearnedPredictor if a checkpoint exists, else ConstantVelocityPredictor
        for each update time:
            for each trajectory with enough observed history at that time:
                predict its next future_seconds
        frames between updates reuse the latest predictions
    """
    raise NotImplementedError("Step 5.6")


def find_detours(frames: list, geometry: list, terrain: list, predictions: dict, config: dict) -> dict:
    """Return {frame index: (hazards, DetourArrow or None)}. Milestone 6.

    Pseudocode:
        previous = None
        for each update time at avoidance.update_hz:
            position, velocity = estimate_own_motion(geometry, i, config)
            corridor = build_corridor(position, velocity, time, config)
            hazards = static_hazards(grid, corridor, config)
                      + skier_hazards(predictions, corridor, config)
            urgent = most_urgent(hazards, config)
            if urgent is None: detour = None
            else:
                side = choose_side(urgent, corridor, grid, difficulty, predictions, config)
                detour = detour_arrow(urgent, side, corridor, config) if side else None
            detour = stabilize_detour(previous, detour, hazard changed?, config)
            previous = detour
        frames between updates reuse the latest result
    """
    raise NotImplementedError("Step 6.4")


def load_perception_models(config: dict) -> dict:
    """Load the three pre-trained models once per run."""
    from .perception.calibration import CameraCalibrator
    from .perception.depth import DepthEstimator
    from .perception.segmentation import SceneSegmenter

    return {
        "segmenter": SceneSegmenter(config),
        "depth": DepthEstimator(config),
        "calibrator": CameraCalibrator(config),
    }


def run_perception(frames: list, boosts: dict, config: dict, models: dict, cache_id: str) -> dict:
    """Run the pre-trained scene models on one shot.

    models: {"segmenter", "depth", "calibrator"}, each with predict(frame).
    Passing models in lets tests use fakes instead of real networks.
    cache_id names the shot in the cache, for example "clip1-shot0".
    """
    cache_dir = config.get("cache_dir", "data/cache")
    settings = {"models": config["models"], "video": config["video"], "frames": [f.index for f in frames]}

    def run(stage, name):
        model = models[name]
        return cached_stage(cache_dir, cache_id, stage, settings, lambda: [model.predict(f) for f in frames])

    masks = mark_own_body(run("segmentation", "segmenter"))
    depth = run("depth", "depth")
    raw_calibration = run("calibration", "calibrator")

    intrinsics = combine_intrinsics([k for k, _ in raw_calibration])
    if boosts.get("imu_gravity") is not None:
        gravity = boosts["imu_gravity"]
    else:
        gravity = smooth_gravity([g for _, g in raw_calibration])
    return {"masks": masks, "depth": depth, "intrinsics": intrinsics, "gravity": gravity}

def build_geometry(frames: list, perception: dict, boosts: dict, config: dict) -> list:
    """Create a GeometryFrame for each frame of one shot.

    Order: fit a ground plane per frame, smooth the planes over time, estimate
    one scale for the shot, then chain camera motion into ground-frame poses.
    Raises ValueError if no frame has a usable ground plane.
    """
    intrinsics = perception["intrinsics"]
    sample_count = int(config["geometry"].get("ground_sample_count", 3000))

    raw_planes = []
    for i in range(len(frames)):
        points = depth_to_points(
            perception["depth"][i], perception["masks"][i], intrinsics, sample_count, seed=i,
            max_depth_m=float(config["geometry"].get("ground_max_depth_m", 25.0)),
        )
        raw_planes.append(fit_ground_plane(points, perception["gravity"][i], config, seed=i))
    planes = smooth_ground(raw_planes)
    if planes[0] is None:
        raise ValueError("no usable ground plane in this shot")

    scale = combine_scale([scale_from_camera_height(planes, config)], config)

    steps = []
    for i in range(1, len(frames)):
        matches = track_static_points(frames[i - 1], frames[i], perception["masks"][i - 1])
        steps.append(estimate_step_motion(matches, perception["depth"][i - 1], intrinsics))
    poses = integrate_poses(steps, planes[0], scale, planes)

    return [
        GeometryFrame(frame_index=frame.index, intrinsics=intrinsics, ground=planes[i], pose=poses[i], scale=scale)
        for i, frame in enumerate(frames)
    ]


def follow_skiers(frames: list, geometry: list, config: dict) -> tuple:
    """Find other skiers and convert their movement into ground coordinates.

    Pseudocode:
        detections = SkierDetector output per frame
        tracks = SkierTracker output
        trajectories = tracks_to_ground_trajectories(tracks, geometry)
        return tracks, trajectories
    """
    raise NotImplementedError("Step 4.5")
