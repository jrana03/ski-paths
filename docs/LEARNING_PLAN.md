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
  - **Done when:** you can load the config file, and can explain each coordinate frame without looking.

---

## Milestone 1: See the scene

- [x] **1.1 Read video** (`ingest/video.py`)
  - **Learn:** frames, frame rate, resolution; BGR vs. RGB; video codecs.
  - **Build:** `probe_video`, `iter_frames`.
  - **Done when:** every clip loads, and timestamps increase steadily at your chosen rate.

- [x] **1.2 Find cuts** (`ingest/shots.py`)
  - **Learn:** content-based scene detection.
  - **Build:** `split_into_shots`.
  - **Done when:** an edited clip splits correctly at its cuts, and an unedited one remains one shot.

- [x] **1.3 Debug video** (`rendering/debug.py`)
  - **Learn:** OpenCV drawing; alpha blending.
  - **Build:** `write_debug_video`, `draw_scene_mask`, `draw_depth`. Test them with fake masks.
  - **Done when:** you can export a video with an overlay and play it.

- [x] **1.4 Segmentation** (`perception/segmentation.py`)
  - **Learn:** semantic segmentation; encoder and decoder networks; label sets; Hugging Face model loading.
  - **Build:** `SceneSegmenter`, `map_model_labels`, then `mark_own_body`. Compare a few pre-trained label sets and pick one that has snow.
  - **Done when:** the mask video separates snow, trees, sky and people on dev clips. Write down where it fails.

- [x] **1.5 Depth** (`perception/depth.py`)
  - **Learn:** monocular depth; relative vs. metric depth; why one image cannot truly determine scale.
  - **Build:** `DepthEstimator`.
  - **Done when:** the depth video looks sensible, with low flicker on well-lit clips. Try a flat-light clip and record what happens.

- [x] **1.6 Gravity and lens** (`perception/calibration.py`)
  - **Learn:** focal length; lens distortion; gravity from visual clues. Read the GeoCalib project page and paper summary.
  - **Build:** `CameraCalibrator`, `combine_intrinsics`, `smooth_gravity`, `draw_gravity`.
  - **Done when:** the drawn horizon broadly follows the real one, including when the skier leans.

- [x] **1.7 Cache** (`cache.py`)
  - **Learn:** hashing settings for cache keys; disk formats for arrays.
  - **Build:** `cached_stage`.
  - **Done when:** a second run skips the models and is dramatically faster.

- [x] **1.8 Connect it** (`pipeline.py`, `scripts/run_pipeline.py`)
  - **Build:** `run_perception`, a first version of `run_pipeline`, and the command-line script.
  - **Done when:** **Checkpoint:** one command turns any dev clip into a debug video showing masks, depth and horizon.

---

## Milestone 2: Understand the slope

This is the hardest conceptual milestone and the one that decides how convincing the final demo looks.

- [x] **2.1 Camera math** (`geometry/projection.py`, `tests/test_projection.py`)
  - **Learn:** pinhole camera model; rays; rotation matrices; line-plane intersection.
  - **Build:** all projection functions and their tests. Work one example by hand first.
  - **Done when:** tests pass with `pytest`.

- [x] **2.2 Fit the snow** (`geometry/ground.py`)
  - **Learn:** planes and normals; RANSAC; dot products and projections.
  - **Build:** `depth_to_points`, `fit_ground_plane`, `downhill_from_gravity`. Test RANSAC first on synthetic points with outliers.
  - **Done when:** synthetic planes are recovered accurately, and on real clips, the downhill arrow is plausible.

- [x] **2.3 Scale** (`geometry/scale.py`)
  - **Learn:** scale ambiguity; robust statistics such as the median.
  - **Build:** `scale_from_camera_height`, `combine_scale`.
  - **Done when:** a known object or distance in a clip measures roughly correctly.

- [x] **2.4 Camera motion** (`geometry/camera_motion.py`)
  - **Learn:** corner features; optical flow; PnP; drift.
  - **Build:** all three functions. Draw tracked points to debug.
  - **Done when:** tracked points stay on stationary things and the camera path looks like a ski run from above.

- [x] **2.5 Stick a grid to the snow** (`rendering/debug.py`, `geometry/ground.py`, `pipeline.py`)
  - **Learn:** temporal filtering; the tradeoff between lag and smoothness.
  - **Build:** `smooth_ground`, `draw_ground_grid`, `build_geometry`.
  - **Done when:** the grid appears attached to the snow on dev clips, with minimal sliding or shaking.

- [x] **2.6 First confidence score** (`confidence.py`)
  - **Learn:** combining weak signals; thresholds and hysteresis.
  - **Build:** `score_frame`, `overlay_opacity`.
  - **Done when:** **Checkpoint:** the grid fades on bad stretches of stress clips and stays solid on good ones.

---

## Milestone 3: Map the terrain

The first shareable result: the snow ahead colored by difficulty. Write the terrain tests first, because they use synthetic grids and need no video.

- [x] **3.1 Bird's-eye grid** (`terrain/grid.py`)
  - **Learn:** occupancy grids; distance transforms.
  - **Build:** `build_local_grid`.
  - **Done when:** a top-down debug picture matches the trees and open snow in the frame, and unseen ground is marked unseen.

- [x] **3.2 Local slope and roughness** (`geometry/ground.py`)
  - **Learn:** local plane fitting; slope from a surface normal; roughness as spread around a plane.
  - **Build:** `fit_local_slopes`.
  - **Done when:** on a synthetic two-slope surface, each half gets its own slope, and real clips give plausible values. Note how noisy far cells are.

- [x] **3.3 Difficulty rules** (`terrain/difficulty.py`, `tests/test_terrain.py`)
  - **Learn:** rule-based classification; why unknown must never look safe.
  - **Build:** `rate_beginner_difficulty` and the terrain tests.
  - **Done when:** the tests pass, and you can explain every color in a frame from its slope, roughness and obstacle distance.

- [x] **3.4 Steady colors** (`terrain/difficulty.py`)
  - **Learn:** temporal smoothing on a moving map; why caution should change faster than reassurance.
  - **Build:** `smooth_difficulty_in_time`.
  - **Done when:** colors stop flickering, and a newly seen hazard still turns red immediately.

- [x] **3.5 Draw the colors** (`rendering/terrain.py`, `rendering/hud.py`, `pipeline.py`)
  - **Learn:** projecting polygons; occlusion masks.
  - **Build:** `draw_difficulty_layers`, `draw_difficulty_legend`, `map_terrain`, the terrain part of `compose_overlay`, and a first `process_shot`.
  - **Done when:** **Checkpoint:** the colors sit on the snow in steady layers, gentle runs look mostly green, and steep or tree-lined areas look red. Save the video: it's your first shareable result.

---

## Milestone 4: See other skiers

- [x] **4.1 Detection** (`perception/detection.py`)
  - **Learn:** object detection; confidence thresholds; non-maximum suppression; IoU.
  - **Build:** `SkierDetector` with pre-trained weights.
  - **Done when:** the debug video boxes most nearby skiers.

- [x] **4.2 Label and fine-tune** (`scripts/fine_tune.py`, `evaluation/perception_metrics.py`)
  - **Learn:** transfer learning; annotation; precision, recall and mAP.
  - **Build:** label a modest set of frames, measure the pre-trained model first, fine-tune, and measure again. Repeat for segmentation only if Milestone 1 showed it needs it.
  - **Done when:** you have a before-and-after score on held-out labels.
  - **Result:** 57 train frames (dev clip4, clip5) and 23 val frames (heldout clip1). AP@0.5 went from 0.842 to 0.976 (precision 1.00, recall 0.87 at score 0.5). Lesson: declaring a new 1-class dataset makes Ultralytics re-initialize the classification head, and AP collapsed to 0.04. Keeping COCO's 80 class names and a small learning rate fixed it. The val set also chose the best epoch, so 0.976 is a little optimistic.

- [ ] **4.3 Tracking** (`tracking/tracker.py`, `evaluation/perception_metrics.py`)
  - **Learn:** Kalman filters; the Hungarian algorithm; re-identification; camera motion compensation. The tracker here is a small SORT/ByteTrack-style one written out in full; Ultralytics' BoT-SORT (which adds re-identification) is a good comparison.
  - **Build:** `SkierTracker`, `tracking_idf1`. Label a few short clips with box IDs to measure IDF1.
  - **Done when:** IDs stay mostly stable while the camera shakes.

- [ ] **4.4 Skier movement in meters** (`tracking/ground_tracks.py`, `geometry/scale.py`)
  - **Learn:** why foot position is the point that touches the ground; resampling and smoothing time series.
  - **Build:** `foot_pixel`, `tracks_to_ground_trajectories`, `scale_from_skiers`.
  - **Done when:** top-down plots show smooth, ski-like paths.

- [ ] **4.5 Highlight skiers** (`rendering/hud.py`, `pipeline.py`)
  - **Build:** `draw_skiers`, `follow_skiers`, and add skiers to `process_shot` and `compose_overlay`.
  - **Done when:** highlights are stable, do not cover the filming skier's own body, and sit on top of the terrain colors.

- [x] **4.6 Build the dataset** (`scripts/build_trajectories.py`)
  - **Learn:** data quality filtering; exploratory data analysis.
  - **Build:** the script, then a notebook of track lengths, speeds and turn patterns.
  - **Done when:** **Checkpoint:** you know how many usable seconds of trajectories you have. If it's too few, collect more video before continuing.
  - **Result** (`notebooks/04_trajectories.ipynb`, 15 dev and heldout clips): 8 trajectories, 53 s in total, 47 s long enough for a 5 s window (140 overlapping windows, almost all from dev-clip5 and heldout-clip1). That is far too little for Milestone 5: collect more video with other skiers in view.

---

## Milestone 5: Predict where skiers go

- [x] **5.1 Baseline and metrics** (`prediction/baseline.py`, `evaluation/prediction_metrics.py`)
  - **Learn:** why every model needs a baseline; ADE and FDE.
  - **Build:** `ConstantVelocityPredictor`, `average_displacement_error`, `final_displacement_error`, and related tests.
  - **Done when:** you have baseline scores on validation data.

- [x] **5.2 Dataset** (`prediction/dataset.py`)
  - **Learn:** sliding windows; normalization; leakage; PyTorch `Dataset` and `DataLoader`.
  - **Build:** every function in the file and related tests.
  - **Done when:** tests pass and plotted normalized windows look right.

- [x] **5.3 Model** (`prediction/model.py`)
  - **Learn:** attention; transformer encoders; positional encoding. Start with the original transformer paper and an annotated walkthrough.
  - **Build:** `TrajectoryTransformer`.
  - **Done when:** a random input batch produces outputs of the expected shape.

- [x] **5.4 Train** (`prediction/train.py`, `scripts/train_predictor.py`)
  - **Learn:** training loops; overfitting; early stopping; Gaussian negative log-likelihood.
  - **Build:** first overfit a tiny batch, then train on the full dataset.
  - **Done when:** training and validation curves are logged and a best checkpoint is saved.

- [x] **5.5 Compare honestly** (`prediction/model.py`, `evaluation/prediction_metrics.py`)
  - **Learn:** calibration; error analysis by situation (for example straight running vs. turning).
  - **Build:** `LearnedPredictor`, `uncertainty_coverage`.
  - **Done when:** you have a results table against the baseline. A small or negative gain is still a valid result, so analyze why rather than hiding it.
  - **Result** (`python scripts/train_predictor.py --val-videos heldout-clip1`; trained on dev-clip5's 91 windows, validated on heldout-clip1's 53):

    | predictor | situation | ADE m | FDE m | 90% coverage |
    |---|---|---|---|---|
    | constant velocity | all | 14.03 | 26.61 | 0.25 |
    | transformer | all | 8.39 | 15.91 | 0.78 |
    | transformer | straight / turning | 7.39 / 9.23 | 13.69 / 17.75 | 0.96 / 0.63 |

    Read with care: both errors are far too large for real use. Trajectories are noisy (step 4.4), so velocity from the last few points is unreliable and extrapolating it overshoots; the transformer mostly wins by learning to damp that velocity. One training video, and the validation video also picked the best epoch, so the gain is optimistic. Next: more video, and smoother trajectories, before tuning the model.

- [ ] **5.6 Show predicted routes** (`rendering/hud.py`, `pipeline.py`)
  - **Learn:** drawing uncertainty: ellipses and fading trails.
  - **Build:** `draw_predictions`, `predict_skiers`, and add predictions to `process_shot`.
  - **Done when:** **Checkpoint:** each skier shows a route that lies on the snow, widens with uncertainty, and mostly matches where they actually go a few seconds later.

---

## Milestone 6: Go-around arrows

Build on synthetic grids and predictions first: `tests/test_avoidance.py` needs no video.

- [x] **6.1 Where am I going?** (`avoidance/corridor.py`)
  - **Learn:** velocity from noisy positions (a line fit over a short window); time-to-contact.
  - **Build:** `estimate_own_motion`, `build_corridor`, and the corridor tests.
  - **Done when:** drawn on the snow, the corridor points where the skier actually goes over the next few seconds.
  - **Result:** `estimate_own_motion(geometry, times_s, index, config)` fits a line through the last 0.6 s of camera positions. On real clips the camera-motion estimate (step 2.4) barely registers forward travel on textureless snow (heldout-clip1: 2.3 m in 22 s), so the fallback is used most of the time: a typical speed (`assumed_speed_ms`, 6 m/s) along the camera's heading. Downhill was tried first but sent the corridor sideways out of the grid. Arrows fade when the heading is guessed.

- [x] **6.2 What is in the way?** (`avoidance/hazards.py`)
  - **Learn:** connected components; comparing positions at matching times; safety margins under uncertainty.
  - **Build:** `static_hazards`, `skier_hazards`, `most_urgent`, and the hazard tests.
  - **Done when:** tests pass, and on real clips the hazards you'd worry about are flagged while skiers who have already passed are not.
  - **Result:** an uncapped uncertainty margin made every skier a ~40 m circle (the predictor's 3 s spread reaches 20 m), so every frame said "slow down". `max_uncertainty_m` caps the widening at 2 m.

- [x] **6.3 Which way around?** (`avoidance/detour.py`)
  - **Learn:** scoring alternatives; passing behind moving objects; smooth curves (splines).
  - **Build:** `choose_side`, `detour_arrow`, and the side-choice tests.
  - **Done when:** tests pass, including "both sides blocked gives no arrow".
  - **Result:** `side_scores` marches outward beside the hazard; a side is blocked by obstacles, other skiers, mostly-unseen snow, or an arrow whose way in or out crosses another obstacle (added after the evaluation found arrows passing 0 m from rocks).

- [x] **6.4 Steady arrows on screen** (`avoidance/detour.py`, `rendering/hud.py`, `pipeline.py`)
  - **Learn:** hysteresis against flip-flopping; drawing on the ground with occlusion.
  - **Build:** `stabilize_detour`, `draw_detour_arrow`, `draw_blocked_warning`, `find_detours`, and the full `compose_overlay`.
  - **Done when:** **Checkpoint:** arrows appear early enough to be useful, point to the open side, don't flip on noisy frames, and stay away from where skiers actually went.
  - **Result:** `stabilize_detour` became the `DetourStabilizer` class (it needs memory between updates). No left-right flips on any held-out clip. Arrows are chevrons in ground meters, hidden behind trees, rocks and people.

---

## Milestone 7: Finish and share

- [x] **7.1 Robustness** (`confidence.py`, `pipeline.py`, `tests/test_robustness.py`)
  - **Learn:** graceful degradation; error boundaries.
  - **Build:** the final confidence score (including arrow confidence), per-shot failure handling and robustness tests.
  - **Done when:** every stress clip finishes with all boosts off.
  - **Result:** each optional layer (skiers, predictions, arrows) runs inside its own error boundary, so one failure loses one layer, not the shot. Arrow opacity also drops when the heading is guessed (`confidence.arrow_opacity`). Stress clips: see `outputs/results.md`.

- [x] **7.2 Optional boosts** (`ingest/telemetry.py`)
  - **Learn:** GoPro GPMF metadata; aligning sensor data with video.
  - **Build:** telemetry reading, with IMU gravity as the first boost. Use clips with telemetry to measure GeoCalib's error.
  - **Done when:** a boost measurably helps when present and changes nothing when absent.
  - **Result:** GPMF reader written and tested on hand-built bytes, but none of the clips contain GoPro telemetry, so the "measurably helps" half is untested, and the accelerometer axis order still needs checking on a real GoPro clip.

- [x] **7.3 Final evaluation** (`evaluation/avoidance_metrics.py`, `scripts/evaluate.py`)
  - **Learn:** reporting limitations; labeling events; why held-out data must stay untouched until the end.
  - **Build:** label hazard events on a few held-out clips, then the avoidance metrics and the evaluation script.
  - **Done when:** a results table exists, including misses and false alarms.
  - **Result:** `outputs/results.md`. Hazard events are not labeled yet, so lead time and false alarms are blank; label-free numbers (warnings per minute, flips, clearance) are reported.

- [x] **7.4 Portfolio** (`scripts/make_demo.py`, `README.md`)
  - **Build:** a short demo showing all three layers, a results section, limitations, the safety note and a clear architecture summary. Check model licenses and footage permissions before publishing.
  - **Done when:** someone unfamiliar with the project can understand it from the first 10 seconds of the video and the top of the `README`.
  - **Result:** `outputs/demo.mp4` from heldout-clip1 and dev-clip5. dev-clip5 trained the predictor, so its routes are as good as they will look anywhere.

---

## Stretch goals

Only after Milestone 7: real-time speed, difficulty levels for skill levels beyond beginner, a trained difficulty model to replace the rules, or a corridor that bends with the skier's current turn.
