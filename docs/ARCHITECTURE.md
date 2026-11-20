# Architecture

## What the system does

**Input:** one ordinary ski POV video.
**Output:** the same video with three layers:

| Layer | Shows | Built in |
|---|---|---|
| Terrain difficulty | Visible snow colored green, yellow, orange or red for a beginner | Milestone 3 |
| Other skiers | A highlight on each skier and their predicted route for the next few seconds | Milestones 4 and 5 |
| Go-around arrows | Arrows on the snow around whatever is in the filming skier's way | Milestone 6 |

Each layer is optional at render time, so the output keeps working while later layers are unbuilt, and a layer that can't be estimated well on a frame is simply left out.

## Design rules

1. **Video is the only requirement.** IMU, GPS, elevation maps and known camera details are optional boosts. Core code must work when they are absent.
2. **Fail softly.** Hard footage produces a faded or missing overlay, never a crash, confidently wrong colors or an arrow into danger.
3. **Use learning only where it helps.** Pre-trained models interpret images, one custom model predicts skier movement, and transparent math handles geometry, difficulty and avoidance.
4. **Stages communicate through `schemas.py`.** A stage can be rewritten or a model swapped without changing the others.
5. **Validate visually before building upward.** If the ground grid slides, the colors and arrows will slide too.

## Data flow

```
                     ski POV video
                          |
                 INGEST: frames and shots
                          |
          +---------------+-------------------+
          |               |                   |
    segmentation        depth         gravity and lens
    (what is it?)  (how far away?)    (which way is down?)
          |               |                   |
          +---------------+-------------------+
                          |
            GEOMETRY: ground, scale, camera pose
                          |
          +---------------+--------------------+
          |                                    |
   TERRAIN GRID: snow, obstacles,       DETECT other skiers
   unseen cells                                |
          |                             TRACK identities
   local slope and roughness                   |
          |                             convert to ground meters
   DIFFICULTY per cell                         |
          |                             PREDICT next 1-3 seconds
          |                                    |
          +-----------------+------------------+
                            |
     AVOIDANCE: own heading -> travel corridor -> hazards
                (trees, rocks, fences, predicted skiers)
                -> choose a side -> go-around arrow
                            |
              CONFIDENCE: how much to show
                            |
      RENDER: difficulty colors, skiers and routes, arrows
```

## Stages

| Stage | Folder | Key output | Method |
|---|---|---|---|
| Ingest | `ingest/` | `Frame`, `Shot` | OpenCV, PySceneDetect |
| Perception | `perception/` | `SceneMask`, `DepthMap`, `GravityEstimate`, `CameraIntrinsics`, `Detection` | Pre-trained models |
| Geometry | `geometry/` | `GeometryFrame` | Math on perception outputs |
| Terrain | `terrain/` | `TerrainGrid`, `TerrainDifficulty` | Projection, local plane fits, rules |
| Tracking | `tracking/` | `Track`, `GroundTrajectory` | BoT-SORT plus geometry |
| Prediction | `prediction/` | `MotionPrediction` | Baseline and your trained transformer |
| Avoidance | `avoidance/` | `TravelCorridor`, `Hazard`, `DetourArrow` | Geometry on the grid and predictions |
| Confidence | `confidence.py` | `ConfidenceReport` | Rules combining warning signs |
| Rendering | `rendering/` | Finished frames | Projection and drawing |
| Evaluation | `evaluation/` | Metrics | Comparison with labels and baselines |

## Where AI is used

| Component | Model | Status |
|---|---|---|
| Scene labels | Mask2Former (COCO panoptic) | Pre-trained, fine-tuned if needed |
| Distance | Depth Anything V2 (metric, outdoor) | Pre-trained |
| Gravity and lens | GeoCalib | Pre-trained |
| Skier detection | YOLO | Pre-trained, fine-tuned |
| Tracking identity | BoT-SORT's re-identification | Pre-trained |
| **Movement prediction** | **Your transformer** | **Trained by you** |

Fine-tuning and training happen once during development. Someone running the finished tool only supplies a video.

## Coordinate frames

Each frame has a job. Most geometry bugs come from mixing them.

| Frame | Units | Axes | Used for |
|---|---|---|---|
| Image | Pixels | u right, v down | Model inputs and drawing |
| Camera | Meters | x right, y down, z forward (OpenCV convention) | Depth, ground fitting |
| Ground | Meters | x across the hill (right when facing downhill), y downhill, z up from snow | Terrain grid, trajectories, avoidance |

The ground frame's origin is the point on the snow beneath the camera at the first frame of a shot. It resets at each cut.

```
image pixel  --pixel_to_ray + intersect_ground-->  camera point
camera point --camera_to_ground-------------------> ground point
ground point --ground_to_camera + camera_to_pixel-> image pixel
```

## Key geometric ideas

- **Downhill:** the depth map gives the plane of the snow, but a plane alone does not say which way is down. Gravity projected onto that plane is the fall line.
- **Scale:** monocular depth is not reliably in true meters. It is corrected using typical camera height and later typical skier height. Speeds and distances remain approximate.
- **Looking ahead:** everything is local, only as far as the camera sees. The map and arrows are rebuilt several times per second.

## Terrain difficulty rules

Each visible grid cell gets a beginner difficulty level:

1. **No color** if the camera did not see it clearly. Unknown ground is never shown as green.
2. **Red** if it is an obstacle or within `obstacle_buffer_m` of one.
3. Otherwise **green, yellow, orange or red** by local slope, using `beginner_slope_bands_deg`.
4. **One level harder** if the snow is rough, such as moguls.

This uses rules rather than a trained model, so every color can be explained. Per-cell slope from monocular depth is noisy, so it is smoothed over an area and over time. Colors change toward harder levels immediately, but toward easier ones only after a few frames.

Other skiers are not terrain: they move, so the avoidance stage handles them using predictions. The snow they hide stays uncolored until the camera sees it.

## Go-around arrows

The avoidance stage answers three questions several times per second:

1. **Where am I going?** Recent camera motion gives the filming skier's heading and speed. Projected forward for `lookahead_seconds`, it becomes a **travel corridor**: a strip of snow about a skier wide, with an arrival time at each point. If the skier is barely moving, the corridor points downhill.
2. **What is in the way?** Two kinds of **hazard**:
   - **Static:** groups of tree, rock or fence cells in or near the corridor.
   - **Skiers:** a skier counts only if their *predicted* position is in the corridor at the time the filming skier gets there. Their safety margin grows with the prediction's uncertainty.
   The most urgent hazard is the one reached soonest, within `warn_within_seconds`.
3. **Which way around?** Each side of the hazard is scored by free width and difficulty. For a moving skier, passing behind them is preferred. The arrow curves from the skier, around the hazard with a margin, and back. If neither side is safe, no arrow is drawn; the hazard is marked with a slow-down warning instead.

**Hysteresis** keeps the arrow steady: it switches sides only if the other side stays better for `side_hold_seconds`, or the current side becomes blocked.

## Running at different rates

| Work | Rate | Reason |
|---|---|---|
| Perception, geometry, tracking | `processing_fps` | Motion must be followed closely |
| Terrain difficulty | `processing_fps` | Colors must stay attached to the snow |
| Prediction | `prediction.update_hz` | Predictions do not need to change every frame |
| Avoidance | `avoidance.update_hz` | Arrows should be steady, not jittery |
| Rendering | Output frame rate | Results are carried between updates |

Slow model outputs are cached by `cache.py`, so tuning difficulty or avoidance rules does not rerun the models.

## Optional boosts

Each boost has a default that uses only video.

| Value | Default | Boost |
|---|---|---|
| Gravity | GeoCalib | IMU telemetry |
| Lens | GeoCalib | Known calibration |
| Scale | Depth with typical heights | Known mount height or GPS speed |
| Camera motion | Tracked image points | IMU rotation or VGGT |
| Slope | Fitted ground plane | Elevation map |

Boosts are off in `configs/default.yaml`. A boost that is enabled but unavailable must fall back to the default.

## Confidence

`confidence.py` combines visible snow, ground-fit quality, camera-tracking quality, frame-to-frame stability and gravity confidence. Above `fade_start` the overlay is fully visible, below `hide_below` it is hidden, and between them it fades.

## Evaluation

- **Perception:** mAP and IDF1 on labeled clips.
- **Prediction:** ADE and FDE against constant velocity, plus uncertainty coverage.
- **Terrain:** colors broadly match trail ratings (green runs mostly green) and stay steady between frames.
- **Avoidance:** on clips with hand-labeled hazards, warning lead time, missed hazards, false alarms, arrow clearance from obstacles and from skiers' *actual* positions, and how often arrows flip sides.
- **Robustness:** stress clips finish with every boost off.

Final results use clips from cameras and resorts not used during development.

## Before publishing

Check the license of each model and its weights, because some are restricted for commercial use or impose obligations on projects built with them. Only show footage you have permission to use.
