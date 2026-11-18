# Learning Plan

Work through these steps in order and write the code yourself. Each `NotImplementedError` in the codebase names its step.

## How to use each step

- **Learn:** ideas to understand first.
- **Build:** files to implement.
- **Done when:** how to know it works.

Pseudocode is a suggested route, not an answer key. Change function signatures whenever you find a better design. Keep notes on what broke and what you tried, because that becomes your project write-up.

Good habits throughout:
- Commit after every completed step.
- Look at rendered results, not just numbers.
- Don't start a milestone until the previous checkpoint passes.
- When stuck, ask for a hint or code review before asking for a solution.

---

## Milestone 0: Set up

- [ ] **0.1 Environment**
  - **Learn:** virtual environments; what CUDA does; how PyTorch uses a graphics card.
  - **Build:** create `.venv` with Python 3.11 or 3.12 (your machine has 3.14, which machine learning packages may not fully support). Install PyTorch using the selector at pytorch.org, then run `pip install -e ".[dev]"`.
  - **Done when:** `torch.cuda.is_available()` prints `True`, or you've decided how to get a GPU (such as a cloud notebook).

- [ ] **0.2 Storage and Git**
  - **Learn:** Git basics; why large binaries do not belong in Git.
  - **Build:** run `git init` and make a first commit. This folder is inside OneDrive, so either keep video and weights outside it (and point your config there) or exclude these folders from syncing. Syncing gigabytes of video and a changing `.git` folder causes trouble.
  - **Done when:** `git status` does not list video or weight files.

- [ ] **0.3 Collect clips**
  - **Learn:** training, validation and test data; data leakage.
  - **Build:** gather clips into `data/raw/dev`, `heldout` and `stress`, following `data/README.md`. Aim for different cameras, resorts and mounts, and for clips with other skiers.
  - **Done when:** each folder has at least 2-3 clips, and no source video appears in two folders.

- [ ] **0.4 Understand the contracts**
  - **Learn:** Python dataclasses and type hints; YAML.
  - **Build:** read `docs/ARCHITECTURE.md` and `schemas.py`. Implement `config.py`.
  - **Done when:** you can load both config files, and can explain each coordinate frame without looking.

---

## Milestone 1: See the scene

- [ ] **1.1 Read video** (`ingest/video.py`)
  - **Learn:** frames, frame rate, resolution; BGR vs. RGB; video codecs.
  - **Build:** `probe_video`, `iter_frames`.
  - **Done when:** every clip loads, and timestamps increase steadily at your chosen rate.

- [ ] **1.2 Find cuts** (`ingest/shots.py`)
  - **Learn:** content-based scene detection.
  - **Build:** `split_into_shots`.
  - **Done when:** an edited clip splits correctly at its cuts, and an unedited one remains one shot.

- [ ] **1.3 Debug video** (`rendering/debug.py`)
  - **Learn:** OpenCV drawing; alpha blending.
  - **Build:** `write_debug_video`, `draw_scene_mask`, `draw_depth`. Test them with fake masks.
  - **Done when:** you can export a video with an overlay and play it.

- [ ] **1.4 Segmentation** (`perception/segmentation.py`)
  - **Learn:** semantic segmentation; encoder and decoder networks; label sets; Hugging Face model loading.
  - **Build:** `SceneSegmenter`, `map_model_labels`, then `mark_own_body`. Compare a few pre-trained label sets and pick one that has snow.
  - **Done when:** the mask video separates snow, trees, sky and people on dev clips. Write down where it fails.

- [ ] **1.5 Depth** (`perception/depth.py`)
  - **Learn:** monocular depth; relative vs. metric depth; why one image cannot truly determine scale.
  - **Build:** `DepthEstimator`.
  - **Done when:** the depth video looks sensible, with low flicker on well-lit clips. Try a flat-light clip and record what happens.

- [ ] **1.6 Gravity and lens** (`perception/calibration.py`)
  - **Learn:** focal length; lens distortion; gravity from visual clues. Read the GeoCalib project page and paper summary.
  - **Build:** `CameraCalibrator`, `combine_intrinsics`, `smooth_gravity`, `draw_gravity`.
  - **Done when:** the drawn horizon broadly follows the real one, including when the skier leans.

- [ ] **1.7 Cache** (`cache.py`)
  - **Learn:** hashing settings for cache keys; disk formats for arrays.
  - **Build:** `cached_stage`.
  - **Done when:** a second run skips the models and is dramatically faster.

- [ ] **1.8 Connect it** (`pipeline.py`, `scripts/run_pipeline.py`)
  - **Build:** `run_perception`, a first version of `run_pipeline`, and the command-line script.
  - **Done when:** **Checkpoint:** one command turns any dev clip into a debug video showing masks, depth and horizon.

---

## Milestone 2: Understand the slope

This is the hardest conceptual milestone and the one that decides how convincing the final demo looks.

- [ ] **2.1 Camera math** (`geometry/projection.py`, `tests/test_projection.py`)
  - **Learn:** pinhole camera model; rays; rotation matrices; line-plane intersection.
  - **Build:** all projection functions and their tests. Work one example by hand first.
  - **Done when:** tests pass with `pytest`.

- [ ] **2.2 Fit the snow** (`geometry/ground.py`)
  - **Learn:** planes and normals; RANSAC; dot products and projections.
  - **Build:** `depth_to_points`, `fit_ground_plane`, `downhill_from_gravity`. Test RANSAC first on synthetic points with outliers.
  - **Done when:** synthetic planes are recovered accurately, and on real clips, the downhill arrow is plausible.

- [ ] **2.3 Scale** (`geometry/scale.py`)
  - **Learn:** scale ambiguity; robust statistics such as the median.
  - **Build:** `scale_from_camera_height`, `combine_scale`.
  - **Done when:** a known object or distance in a clip measures roughly correctly.

- [ ] **2.4 Camera motion** (`geometry/camera_motion.py`)
  - **Learn:** corner features; optical flow; PnP; drift.
  - **Build:** all three functions. Draw tracked points to debug.
  - **Done when:** tracked points stay on stationary things and the camera path looks like a ski run from above.

- [ ] **2.5 Stick a grid to the snow** (`rendering/debug.py`, `geometry/ground.py`, `pipeline.py`)
  - **Learn:** temporal filtering; the tradeoff between lag and smoothness.
  - **Build:** `smooth_ground`, `draw_ground_grid`, `build_geometry`.
  - **Done when:** the grid appears attached to the snow on dev clips, with minimal sliding or shaking.

- [ ] **2.6 First confidence score** (`confidence.py`)
  - **Learn:** combining weak signals; thresholds and hysteresis.
  - **Build:** `score_frame`, `overlay_opacity`.
  - **Done when:** **Checkpoint:** the grid fades on bad stretches of stress clips and stays solid on good ones.

---

## Milestone 3: Plan a path

Build this on synthetic grids first, because it needs no video and is much faster to debug.

- [ ] **3.1 Bird's-eye grid** (`planning/grid.py`)
  - **Learn:** occupancy grids; distance transforms.
  - **Build:** `build_local_grid`.
  - **Done when:** a debug top-down picture matches the trees and open snow in the frame.

- [ ] **3.2 Physics** (`planning/physics.py`)
  - **Learn:** forces on a slope; drag; turning acceleration.
  - **Build:** all three functions and the physics test in `tests/test_planning.py`.
  - **Done when:** terminal speed gives sensible values on typical slope angles.

- [ ] **3.3 Style costs** (`planning/costs.py`, `configs/styles.yaml`)
  - **Learn:** cost functions; how weights encode preferences.
  - **Build:** `move_cost`, `rhythm_cost`.
  - **Done when:** you can explain, per style, why each weight has its value.

- [ ] **3.4 A\* search** (`planning/search.py`)
  - **Learn:** Dijkstra and A*; priority queues; admissible heuristics; state lattices.
  - **Build:** first a plain 2D A*, then add heading. Add time later. Complete the remaining planning tests.
  - **Done when:** tests pass and paths differ clearly by style on synthetic slopes.

- [ ] **3.5 Smooth the path** (`planning/smoothing.py`)
  - **Learn:** splines; curvature; forward-backward speed profiles.
  - **Build:** `smooth_path`, `add_speed_profile`.
  - **Done when:** curves are smooth, avoid obstacles, and respect the turn radius limit.

- [ ] **3.6 Draw the HUD** (`planning/planner.py`, `rendering/hud.py`, `pipeline.py`)
  - **Learn:** perspective rendering; occlusion masks; hysteresis against flip-flopping.
  - **Build:** `Planner`, `draw_path`, `draw_turn_arrows`, `compose_overlay`, `stabilize_path_in_time`.
  - **Done when:** a clip renders all three styles, with a steady path sitting on the snow.

- [ ] **3.7 Default terrain view** (`geometry/ground.py`, `terrain/difficulty.py`, `rendering/terrain.py`, `rendering/hud.py`, `pipeline.py`, `scripts/run_pipeline.py`, `tests/test_terrain.py`)
  - **Learn:** local plane fitting; slope from a surface normal; roughness as spread around a plane; rule-based classification; why caution should change faster than reassurance.
  - **Build:** `fit_local_slopes`, `rate_beginner_difficulty`, `smooth_difficulty_in_time`, `draw_difficulty_layers`, `draw_difficulty_legend`, `terrain_view`, and making `--style` optional. Write the terrain tests first: they use synthetic grids. Only steps 2.5 and 3.1 are needed, so you can do this step right after 3.1 if you prefer.
  - **Done when:** **Checkpoint:** running with no style colors the snow in steady layers that sit on the ground, gentle runs look mostly green, and steep or tree-lined areas look red. Running with a style still gives the path view. Save both videos: they're your first shareable results.

---

## Milestone 4: See other skiers

- [ ] **4.1 Detection** (`perception/detection.py`)
  - **Learn:** object detection; confidence thresholds; non-maximum suppression; IoU.
  - **Build:** `SkierDetector` with pre-trained weights.
  - **Done when:** the debug video boxes most nearby skiers.

- [ ] **4.2 Label and fine-tune** (`scripts/fine_tune.py`, `evaluation/perception_metrics.py`)
  - **Learn:** transfer learning; annotation; precision, recall and mAP.
  - **Build:** label a modest set of frames, measure the pre-trained model first, fine-tune, and measure again. Repeat for segmentation only if Milestone 1 showed it needs it.
  - **Done when:** you have a before-and-after score on held-out labels.

- [ ] **4.3 Tracking** (`tracking/tracker.py`, `evaluation/perception_metrics.py`)
  - **Learn:** Kalman filters; the Hungarian algorithm; re-identification; camera motion compensation. Ultralytics includes a BoT-SORT option, a good starting point.
  - **Build:** `SkierTracker`, `tracking_idf1`.
  - **Done when:** IDs stay mostly stable while the camera shakes.

- [ ] **4.4 Skier movement in meters** (`tracking/ground_tracks.py`, `geometry/scale.py`)
  - **Learn:** why foot position is the point that touches the ground; resampling and smoothing time series.
  - **Build:** `foot_pixel`, `tracks_to_ground_trajectories`, `scale_from_skiers`.
  - **Done when:** top-down plots show smooth, ski-like paths.

- [ ] **4.5 Highlight skiers** (`rendering/hud.py`, `pipeline.py`)
  - **Build:** `draw_skiers`, `follow_skiers`.
  - **Done when:** highlights are stable and do not cover the filming skier's own body.

- [ ] **4.6 Build the dataset** (`scripts/build_trajectories.py`)
  - **Learn:** data quality filtering; exploratory data analysis.
  - **Build:** the script, then a notebook of track lengths, speeds and turn patterns.
  - **Done when:** **Checkpoint:** you know how many usable seconds of trajectories you have. If it's too few, collect more video before continuing.

---

## Milestone 5: Predict and avoid

- [ ] **5.1 Baseline and metrics** (`prediction/baseline.py`, `evaluation/prediction_metrics.py`)
  - **Learn:** why every model needs a baseline; ADE and FDE.
  - **Build:** `ConstantVelocityPredictor`, `average_displacement_error`, `final_displacement_error`, and related tests.
  - **Done when:** you have baseline scores on validation data.

- [ ] **5.2 Dataset** (`prediction/dataset.py`)
  - **Learn:** sliding windows; normalization; leakage; PyTorch `Dataset` and `DataLoader`.
  - **Build:** every function in the file and related tests.
  - **Done when:** tests pass and plotted normalized windows look right.

- [ ] **5.3 Model** (`prediction/model.py`)
  - **Learn:** attention; transformer encoders; positional encoding. Start with the original transformer paper and an annotated walkthrough.
  - **Build:** `TrajectoryTransformer`.
  - **Done when:** a random input batch produces outputs of the expected shape.

- [ ] **5.4 Train** (`prediction/train.py`, `scripts/train_predictor.py`)
  - **Learn:** training loops; overfitting; early stopping; Gaussian negative log-likelihood.
  - **Build:** first overfit a tiny batch, then train on the full dataset.
  - **Done when:** training and validation curves are logged and a best checkpoint is saved.

- [ ] **5.5 Compare honestly** (`prediction/model.py`, `evaluation/prediction_metrics.py`)
  - **Learn:** calibration; error analysis by situation (for example straight running vs. turning).
  - **Build:** `LearnedPredictor`, `uncertainty_coverage`.
  - **Done when:** you have a results table against the baseline. A small or negative gain is still a valid result, so analyze why rather than hiding it.

- [ ] **5.6 Avoid predicted skiers** (`planning/dynamic_obstacles.py`, `planning/search.py`, `planning/planner.py`, `rendering/hud.py`, `pipeline.py`)
  - **Learn:** time-expanded search; planning under uncertainty.
  - **Build:** `MovingObstacles`, time in the search state, `draw_predictions`, and replanning in the pipeline.
  - **Done when:** **Checkpoint:** paths visibly bend around skiers ahead, and predicted routes widen with uncertainty.

---

## Milestone 6: Finish and share

- [ ] **6.1 Robustness** (`confidence.py`, `pipeline.py`, `tests/test_robustness.py`)
  - **Learn:** graceful degradation; error boundaries.
  - **Build:** the final confidence score, per-shot failure handling and robustness tests.
  - **Done when:** every stress clip finishes with all boosts off, in both the terrain view and a style.

- [ ] **6.2 Optional boosts** (`ingest/telemetry.py`)
  - **Learn:** GoPro GPMF metadata; aligning sensor data with video.
  - **Build:** telemetry reading, with IMU gravity as the first boost. Use clips with telemetry to measure GeoCalib's error.
  - **Done when:** a boost measurably helps when present and changes nothing when absent.

- [ ] **6.3 Final evaluation** (`evaluation/path_metrics.py`, `scripts/evaluate.py`)
  - **Learn:** reporting limitations; why held-out data must stay untouched until the end.
  - **Build:** path metrics and the evaluation script. Run on held-out clips.
  - **Done when:** a results table exists, including failures.

- [ ] **6.4 Portfolio** (`scripts/make_demo.py`, `README.md`)
  - **Build:** a short side-by-side demo of the terrain view and all three styles, a results section, limitations, the safety note and a clear architecture summary. Check model licenses and footage permissions before publishing.
  - **Done when:** someone unfamiliar with the project can understand it from the first 10 seconds of the video and the top of the `README`.

---

## Stretch goals

Only after Milestone 6: real-time speed, learned style preferences from real runs, a trained difficulty model to replace the terrain view's rules, or difficulty levels for skill levels beyond beginner.
