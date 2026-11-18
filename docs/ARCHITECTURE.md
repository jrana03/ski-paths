# Architecture

## What the system does

**Input:** one ordinary ski POV video and, optionally, a skiing style.
**Output:** the same video with one of two views:

| View | When | Shows | Other skiers |
|---|---|---|---|
| Terrain view | Default, no style selected | Ground colored green, yellow, orange or red by beginner difficulty | Ignored |
| Optimal path view | A style is selected | Path, turn arrows, highlighted skiers and their predicted movement | Highlighted and avoided |

Both views share ingest, perception, geometry and the terrain grid. They split only at the end.

## Design rules

1. **Video is the only requirement.** IMU, GPS, elevation maps and known camera details are optional boosts. Core code must work when they are absent.
2. **Fail softly.** Hard footage produces a faded or missing overlay, never a crash or a confidently wrong path.
3. **Use learning only where it helps.** Pre-trained models interpret images, one custom model predicts skier movement, and transparent math handles geometry and planning.
4. **Stages communicate through `schemas.py`.** A stage can be rewritten or a model swapped without changing the others.
5. **Validate visually before building upward.** If the ground grid slides, the path will slide too.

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
         TERRAIN GRID: snow, obstacles, unseen
                          |
            style selected?
          |                         |
          no (default)              yes
          |                         |
   TERRAIN VIEW              OPTIMAL PATH VIEW
   local slope and           detect other skiers
   roughness per cell               |
          |                  TRACK identities
   rate beginner                    |
   difficulty per cell       convert to ground meters
          |                         |
          |                  PREDICT next 1-3 seconds
          |                         |
          |                  PLAN: A* + style weights + physics
          |                         |
          +------------+------------+
                       |
          CONFIDENCE: how much to show
                       |
     RENDER: colored layers, or path, arrows and skiers
```

## Stages

| Stage | Folder | Key output | Method |
|---|---|---|---|
| Ingest | `ingest/` | `Frame`, `Shot` | OpenCV, PySceneDetect |
| Perception | `perception/` | `SceneMask`, `DepthMap`, `GravityEstimate`, `CameraIntrinsics`, `Detection` | Pre-trained models |
| Geometry | `geometry/` | `GeometryFrame` | Math on perception outputs |
| Tracking | `tracking/` | `Track`, `GroundTrajectory` | BoT-SORT plus geometry |
| Prediction | `prediction/` | `MotionPrediction` | Baseline and your trained transformer |
| Terrain view | `terrain/` | `TerrainDifficulty` | Rules on local slope, roughness and obstacles |
| Planning | `planning/` | `TerrainGrid`, `PlannedPath` | A*, cost weights, physics |
| Confidence | `confidence.py` | `ConfidenceReport` | Rules combining warning signs |
| Rendering | `rendering/` | Finished frames | Projection and drawing |
| Evaluation | `evaluation/` | Metrics | Comparison with labels and baselines |

## Where AI is used

| Component | Model | Status |
|---|---|---|
| Scene labels | SegFormer | Pre-trained, fine-tuned if needed |
| Distance | Depth Anything V2 | Pre-trained |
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
| Ground | Meters | x across the hill (right when facing downhill), y downhill, z up from snow | Trajectories and planning |

The ground frame's origin is the point on the snow beneath the camera at the first frame of a shot. It resets at each cut.

```
image pixel  --pixel_to_ray + intersect_ground-->  camera point
camera point --camera_to_ground-------------------> ground point
ground point --ground_to_camera + camera_to_pixel-> image pixel
```

## Key geometric ideas

- **Downhill:** the depth map gives the plane of the snow, but a plane alone does not say which way is down. Gravity projected onto that plane is the fall line.
- **Scale:** monocular depth is not reliably in true meters. It is corrected using typical camera height and later typical skier height. Speeds and distances remain approximate.
- **Horizon:** the plan is local, looking only as far ahead as the camera sees. It is rebuilt several times per second.

## Terrain view rules

Each visible grid cell gets a beginner difficulty level:

1. **No color** if the camera did not see it clearly. Unknown ground is never shown as green.
2. **Red** if it is an obstacle or within `obstacle_buffer_m` of one.
3. Otherwise **green, yellow, orange or red** by local slope, using `beginner_slope_bands_deg`.
4. **One level harder** if the snow is rough, such as moguls.

This uses rules rather than a trained model, so every color can be explained. The cost is that per-cell slope from monocular depth is noisy: it is smoothed over an area and over time, and colors change toward harder levels immediately but toward easier ones only after a few frames.

## Running at different rates

| Work | Rate | Reason |
|---|---|---|
| Perception, geometry, tracking | `processing_fps` | Motion must be followed closely |
| Terrain view | `processing_fps` | Colors must stay attached to the snow |
| Prediction and planning | `replan_hz` | Paths do not need to change every frame |
| Rendering | Output frame rate | Results are interpolated between planning updates |

Slow model outputs are cached by `cache.py`, so tuning a planner does not rerun depth estimation.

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

- Prediction: ADE and FDE against constant velocity, plus uncertainty coverage.
- Perception: mAP and IDF1 on labeled clips.
- Paths: clearance, physical feasibility and differences between styles.
- Terrain view: colors match trail ratings broadly (green runs mostly green), and stay steady between frames.
- Robustness: stress clips finish with every boost off.

Final results use clips from cameras and resorts not used during development.

## Before publishing

Check the license of each model and its weights, because some are restricted for commercial use or impose obligations on projects built with them. Only show footage you have permission to use.
