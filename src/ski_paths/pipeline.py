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
from .geometry.scale import combine_scale, scale_from_camera_height, scale_from_skiers
from .rendering.debug import draw_depth, draw_gravity, draw_ground_grid, draw_scene_mask, write_debug_video
from .geometry.ground import fit_local_slopes
from .geometry.projection import camera_to_ground
from .rendering.hud import compose_overlay
from .schemas import GeometryFrame, OverlayFrame
from .terrain.difficulty import rate_beginner_difficulty, smooth_difficulty_in_time
from .terrain.grid import build_local_grid
from .tracking.ground_tracks import tracks_to_ground_trajectories
from .tracking.tracker import SkierTracker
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
                overlays = process_shot(frames, perception, boosts, config)
            except a recoverable stage failure:
                log the reason
                overlays = the shot's frames with no overlay
            render overlays and append them to output_path

    A bad shot must never end the whole run.

    Milestone 3 version: each usable shot gets the difficulty colors. Set
    rendering.show_debug to true for the Milestone 2 debug video instead
    (mask, horizon, ground grid, depth panel). Short shots pass through
    unchanged. Returns a list of human-readable notes about shots that failed.
    """
    shots = split_into_shots(video_path, config)
    boosts: dict = {}
    models = load_perception_models(config)
    video_id = video_name(video_path)
    notes = []

    show_debug = bool(config.get("rendering", {}).get("show_debug", False))

    def plain(frames):
        """Yield frames without an overlay (with a blank depth panel in debug mode, to keep sizes equal)."""
        for frame in frames:
            yield draw_depth(frame.image, _blank_depth(frame.image)) if show_debug else frame.image

    def all_frames():
        """Yield every output image for the whole video, shot by shot."""
        for shot in shots:
            frames = list(iter_frames(video_path, config, shot.start_frame, shot.end_frame))
            if not frames:
                continue
            if not shot.usable:
                notes.append(f"shot {shot.shot_id}: too short, no overlay")
                yield from plain(frames)
                continue
            try:
                perception = run_perception(frames, boosts, config, models, f"{video_id}-shot{shot.shot_id}")
                if show_debug:
                    geometry = build_geometry(frames, perception, boosts, config)
                    rendered = list(debug_frames(frames, perception, geometry, config))
                else:
                    overlays = process_shot(frames, perception, boosts, config)
                    rendered = [compose_overlay(overlay, config) for overlay in overlays]
            except Exception as error:  # A bad shot must not end the run.
                log.warning("Shot %d failed: %s", shot.shot_id, error)
                notes.append(f"shot {shot.shot_id}: no overlay ({error})")
                rendered = plain(frames)
            yield from rendered

    # all_frames is a generator, so frames are rendered and written one shot at a time.
    write_debug_video(all_frames(), output_path, float(config["video"]["processing_fps"]))
    return notes


def _blank_depth(image):
    """Return an all-NaN DepthMap the size of image, drawn as black in the depth panel."""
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
            # Grid opacity follows the confidence score, so untrusted frames fade out.
            image = draw_ground_grid(image, geometry[i], config, overlay_opacity(report, config))
            previous = geometry[i]
        yield draw_depth(image, perception["depth"][i])


def process_shot(frames: list, perception: dict, boosts: dict, config: dict) -> list:
    """Turn one continuous shot into a list of OverlayFrame objects.

    Pseudocode for the finished version:
        geometry = build_geometry(frames, perception, boosts, config)
        terrain = map_terrain(frames, perception, geometry, config)          # Milestone 3
        tracks, trajectories = follow_skiers(frames, geometry, config)      # Milestone 4
        predictions = predict_skiers(trajectories, frames, config)          # Milestone 5
        detours = find_detours(frames, geometry, terrain, predictions, config)  # Milestone 6

        for each frame:
            confidence = score_frame(...)
            add an OverlayFrame with that frame's grid, difficulty, active tracks,
                predictions, hazards and detour

    Built up one milestone at a time: each new layer is optional, so the
    output keeps working while later layers are still empty. Milestone 3
    filled in the terrain; Milestone 4 adds the tracked skiers;
    Milestone 5 adds their predicted routes.
    """
    geometry = build_geometry(frames, perception, boosts, config)
    terrain = map_terrain(frames, perception, geometry, config)
    tracks, trajectories = follow_skiers(frames, perception, geometry, config)
    # Milestone 5: where each skier is likely to go next (empty when no skiers were tracked).
    predictions = predict_skiers(trajectories, frames, config) if trajectories else {}

    overlays = []
    for i, frame in enumerate(frames):
        report = score_frame(
            perception["masks"][i], geometry[i], geometry[i - 1] if i else None, config,
            perception["gravity"][i].confidence,
        )
        grid, difficulty = terrain[i]
        # Skiers seen in this frame (draw_skiers looks up each one's box for the frame).
        active = [t for t in tracks if frame.index in t.frame_indices]
        overlays.append(OverlayFrame(
            frame=frame, geometry=geometry[i], scene_mask=perception["masks"][i],
            grid=grid, difficulty=difficulty, active_tracks=active, confidence=report,
            predictions=predictions.get(frame.index, []),
        ))
    return overlays


def map_terrain(frames: list, perception: dict, geometry: list, config: dict) -> list:
    """Return (TerrainGrid, TerrainDifficulty) for each frame. Milestone 3.

    Other skiers are not obstacles here: they move, so Milestone 6 handles
    them using predictions. The snow they hide stays uncolored until seen.

    Snow points for the local slopes use more of the image than the ground
    plane fit does (point_skip_top_fraction, no depth limit), because the
    grid reaches further ahead. Points are scaled to meters and moved into
    the ground frame.
    """
    settings = config["terrain"]
    sample_count = int(settings.get("point_sample_count", 20000))
    skip_top = float(settings.get("point_skip_top_fraction", 0.3))

    results = []
    previous_grid = previous = None
    for i in range(len(frames)):
        grid = build_local_grid(perception["masks"][i], geometry[i], config)
        points_camera = depth_to_points(
            perception["depth"][i], perception["masks"][i], perception["intrinsics"], sample_count,
            seed=i, max_depth_m=np.inf, skip_top_fraction=skip_top,
        )
        # Depth points are in model units; multiplying by scale converts them to meters before moving them into the ground frame.
        points_ground = camera_to_ground(points_camera * geometry[i].scale, geometry[i].pose)
        grid.cell_slope_radians, grid.cell_roughness_m = fit_local_slopes(points_ground, grid, config)
        difficulty = rate_beginner_difficulty(grid, config)
        # The previous frame's grid and rating are carried forward to reduce flicker.
        difficulty = smooth_difficulty_in_time(previous_grid, previous, grid, difficulty, config)
        results.append((grid, difficulty))
        previous_grid, previous = grid, difficulty
    return results


def predict_skiers(trajectories: list, frames: list, config: dict) -> dict:
    """Return {frame index: list of MotionPrediction}, refreshed at prediction.update_hz. Step 5.6.

    The trained transformer is used when its checkpoint exists, otherwise the
    constant-velocity baseline, so the overlay works before step 5.4 too.

    At each update time t, every trajectory is cut off at t (only what had
    been seen by then) and predicted forward, if it has a full observed window
    and the skier was seen within the last sample. Frames between updates
    reuse the latest predictions, like a real-time system would.

    Known shortcut: trajectories were smoothed over the whole shot (step 4.4),
    so the last point before t has been averaged with up to
    smoothing_seconds / 2 of samples after t. Fine for an offline video; a
    live system would smooth with past samples only.
    """
    from pathlib import Path

    from .prediction.baseline import ConstantVelocityPredictor, steps_for
    from .schemas import GroundTrajectory

    settings = config["prediction"]
    checkpoint = config["models"].get("predictor_checkpoint")
    if checkpoint and Path(checkpoint).exists():
        from .prediction.model import LearnedPredictor

        predictor = LearnedPredictor(config, checkpoint)
    else:
        predictor = ConstantVelocityPredictor(config)
    sample_hz = float(settings["sample_hz"])
    past_steps = steps_for(float(settings["observed_seconds"]), sample_hz)
    update_interval = 1.0 / float(settings.get("update_hz", 5))
    # A skier whose latest point is older than this has left view (or is hidden): no prediction.
    max_age = 1.0 / sample_hz + 1e-6

    results, latest, next_update = {}, [], -np.inf
    for frame in frames:
        if frame.time_s >= next_update:
            latest = []
            for trajectory in trajectories:
                seen = trajectory.times_s <= frame.time_s + 1e-6
                if seen.sum() < past_steps or frame.time_s - trajectory.times_s[seen][-1] > max_age:
                    continue
                # Only what had been observed up to now: the predictor must not see the future.
                history = GroundTrajectory(trajectory.track_id, trajectory.times_s[seen], trajectory.xy_m[seen])
                latest.append(predictor.predict(history))
            next_update = frame.time_s + update_interval - 1e-6
        results[frame.index] = latest
    return results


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
    """Load the pre-trained models once per run.

    The skier detector is loaded only when models.detector is set, so the
    pipeline still runs (without skiers) before Ultralytics is installed.
    """
    from .perception.calibration import CameraCalibrator
    from .perception.depth import DepthEstimator
    from .perception.segmentation import SceneSegmenter

    models = {
        "segmenter": SceneSegmenter(config),
        "depth": DepthEstimator(config),
        "calibrator": CameraCalibrator(config),
    }
    if config["models"].get("detector"):
        from .perception.detection import SkierDetector

        models["detector"] = SkierDetector(config)
    return models


def video_name(video_path) -> str:
    """A cache and dataset name unique across folders: data/raw/heldout/clip1.mp4 -> "heldout-clip1".

    The file name alone is not enough: dev/clip1 and heldout/clip1 would share
    a cache folder and overwrite each other's results.
    """
    path = Path(video_path)
    return f"{path.parent.name}-{path.stem}" if path.parent.name else path.stem


def run_perception(frames: list, boosts: dict, config: dict, models: dict, cache_id: str) -> dict:
    """Run the pre-trained scene models on one shot.

    models: {"segmenter", "depth", "calibrator"} and optionally "detector", each with
    predict(frame). Passing models in lets tests use fakes instead of real networks.
    Without a detector, perception has no "detections" and the shot gets no skiers.
    cache_id names the shot in the cache, for example "clip1-shot0".
    """
    cache_dir = config.get("cache_dir", "data/cache")
    # Settings shared by every stage: frame size and rate, and which frames were sampled.
    shared = {"video": config["video"], "frames": [f.index for f in frames]}

    def run(stage, name, model_setting, extra=None):
        """Run one model over every frame, reusing the cached result when settings match.

        Each stage's key holds only its own model setting (plus any extra settings
        that change its output), so changing one model reruns only that stage.
        """
        model = models[name]
        settings = {**shared, "model": config["models"].get(model_setting), **(extra or {})}
        return cached_stage(cache_dir, cache_id, stage, settings, lambda: [model.predict(f) for f in frames])

    masks = mark_own_body(run("segmentation", "segmenter", "segmentation"))
    depth = run("depth", "depth", "depth")
    raw_calibration = run("calibration", "calibrator", "calibration")

    # Each raw calibration is an (intrinsics, gravity) pair; one lens estimate is shared by the whole shot.
    intrinsics = combine_intrinsics([k for k, _ in raw_calibration])
    if boosts.get("imu_gravity") is not None:
        gravity = boosts["imu_gravity"]
    else:
        gravity = smooth_gravity([g for _, g in raw_calibration])
    perception = {"masks": masks, "depth": depth, "intrinsics": intrinsics, "gravity": gravity}
    if "detector" in models:
        # Raw boxes, before own-body removal (that needs the masks; see follow_skiers).
        detection_settings = {"detection": config["detection"], "low_score": config["tracking"]["low_score"]}
        perception["detections"] = run("detection", "detector", "detector", detection_settings)
    return perception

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

    # One scale factor (meters per model unit) for the whole shot.
    candidates = [scale_from_camera_height(planes, config)]
    if config["geometry"].get("use_skier_scale") and perception.get("detections"):
        candidates.append(scale_from_skiers(perception["detections"], perception["depth"], intrinsics, config))
    scale = combine_scale(candidates, config)

    steps = []
    # Motion between each consecutive pair of frames, so steps has len(frames) - 1 entries.
    for i in range(1, len(frames)):
        matches = track_static_points(frames[i - 1], frames[i], perception["masks"][i - 1])
        steps.append(estimate_step_motion(matches, perception["depth"][i - 1], intrinsics))
    poses = integrate_poses(steps, planes[0], scale, planes)

    return [
        GeometryFrame(frame_index=frame.index, intrinsics=intrinsics, ground=planes[i], pose=poses[i], scale=scale)
        for i, frame in enumerate(frames)
    ]


def follow_skiers(frames: list, perception: dict, geometry: list, config: dict) -> tuple:
    """Find other skiers and convert their movement into ground coordinates. Step 4.5.

    Returns (tracks in pixels, trajectories in ground meters). Both are empty
    when perception has no detections (no detector configured).
    """
    from .perception.detection import remove_own_body

    if not perception.get("detections"):
        return [], []
    max_overlap = float(config["detection"]["max_own_body_overlap"])
    # Own-body pixels are known only after the whole shot is segmented, so this filter runs here.
    detections = [
        remove_own_body(d, mask, max_overlap) for d, mask in zip(perception["detections"], perception["masks"])
    ]
    tracks = SkierTracker(config).track_shot(frames, detections, perception["masks"])
    trajectories = tracks_to_ground_trajectories(tracks, frames, geometry, config)
    return tracks, trajectories
