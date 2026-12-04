# Ski Paths

Give it an ordinary ski point-of-view (POV) video and it overlays three layers on the snow ahead:

1. **Terrain difficulty:** the visible snow is colored by how difficult it is for a beginner skier.
2. **Other skiers:** each one is highlighted, with a predicted route for the next 3 seconds that widens with uncertainty.
3. **Go-around arrows:** when a tree, rock, fence or another skier is in the way, chevrons on the snow show which side to pass it on. When neither side is open, a "slow down" warning replaces them.

| Color | Meaning for a beginner |
|---|---|
| Green | Comfortable: gentle and smooth |
| Yellow | Manageable with care |
| Orange | Challenging |
| Red | Avoid: too steep, too rough, or close to obstacles |
| No color | The camera can't see it well enough to judge |

When the system is unsure of a frame, the overlay fades or disappears instead of guessing.

> **Safety:** this is an offline visualization of recorded video. It cannot see hazards out of frame, and its distances and speeds are estimates. It must never be used as on-slope guidance.

**Demo:** `python scripts/make_demo.py` writes `outputs/demo.mp4` (about 35 s).

## How it works

```
video ─► shots ─► pre-trained scene models ─► ground geometry ─► terrain grid ─► difficulty colors
                  (segmentation, depth,        (ground plane,                      │
                   lens + gravity, skier        camera motion,                     ▼
                   detector)                    scale in meters)          go-around arrows ◄─ predicted routes
                        │                                                                        ▲
                        └──► skier tracking ─► skier paths in meters ─► trained transformer ─────┘
```

- **Scene models (pre-trained):** Mask2Former segmentation (snow, trees, rocks, people), Depth Anything V2 metric depth, GeoCalib lens and gravity, and a YOLO11 detector fine-tuned on 57 labeled frames (AP@0.5: 0.84 → 0.98).
- **Geometry:** a ground plane fitted to the snow with RANSAC (random sample consensus), camera motion from optical flow, and a scale in meters from the camera's height above the snow.
- **Terrain:** a 0.5 m bird's-eye grid of the slope ahead. Each cell is rated by its slope, its roughness and how close it is to obstacles, with rules for a beginner.
- **Skiers:** a SORT/ByteTrack-style tracker that compensates for camera motion. Each skier's foot point is placed on the snow to give a path in meters.
- **Prediction (custom-trained):** a small transformer predicts a correction to a constant-velocity guess. It outputs a mean and a variance for each future step, trained with Gaussian negative log-likelihood.
- **Avoidance:** your own travel corridor is compared with fixed obstacles and with where other skiers will be at the moment you arrive. The open side is scored, and hysteresis stops the arrow flipping from side to side.
- **Confidence:** every frame gets a score built from snow visibility, plane fit, camera tracking and stability. The overlay fades with it. Arrows fade further when your own heading had to be guessed.

## Results

Run `python scripts/evaluate.py --stress`; the full tables are written to `outputs/results.md`. All numbers below are with every optional boost switched off.

| Check | Result |
|---|---|
| Robustness | All 7 held-out and all 7 stress clips finish; no crashes |
| Skier detection (heldout-clip1, AP@0.5) | 0.976 fine-tuned, vs. 0.842 pre-trained |
| Route prediction, 3 s ahead (heldout-clip1) | Transformer ADE 8.4 m / FDE 15.9 m, vs. constant velocity 14.0 / 26.6 m |
| Prediction uncertainty (90% ellipses) | Hold the real position 78% of the time (transformer) vs. 25% (baseline) |
| Arrow steadiness | 0 left-right flips per minute on every held-out clip |
| Arrows crossing a mapped obstacle | None. Each drawn arrow is checked against its frame's own map, so this is a consistency check, not ground truth |

(ADE and FDE are the average and final distance between the predicted and actual positions.)

## Limitations

- **Very little data.** The trajectories total 53 s from 2 videos. The predictor was trained on one video, and its best epoch was chosen on heldout-clip1, so the prediction numbers are optimistic.
- **Own speed is mostly guessed.** On textureless powder the camera-motion estimate barely registers forward travel, so most frames assume 6 m/s along the camera's heading.
- **Distances look compressed.** Scale comes from an assumed 1.5 m camera height, and the wide-angle lens makes far things look further than the estimate.
- **Too much red, and many warnings.** Rock walls, trees and areas hidden behind them are treated cautiously, so some clips warn 15–45 times a minute and are mostly red.
- **One arrow led toward a real skier.** On heldout-clip1, an arrow passed 0.3 m from where a skier actually went, because the route prediction was wrong. Better prediction (more footage) is the fix.
- **No labeled hazard events yet.** Warning lead time and the false-alarm rate are implemented but unmeasured. Label events in `data/labels/hazard_events/<clip>.json`.
- **Telemetry boost untested on real data.** The GoPro GPMF reader works on synthetic files, but none of the clips carry telemetry.

## Run it

```powershell
.venv\Scripts\python.exe scripts/run_pipeline.py data/raw/dev/clip1.mp4 outputs/clip1.mp4
.venv\Scripts\python.exe scripts/evaluate.py
.venv\Scripts\python.exe scripts/make_demo.py
```

Other scripts:

- `scripts/fine_tune.py`: the skier detector (Milestone 4).
- `scripts/build_trajectories.py` and `scripts/train_predictor.py`: the route predictor (Milestone 5).

## Licenses to check before publishing

Check each model's card or license before sharing the demo or the code publicly:

- **Ultralytics YOLO11:** AGPL-3.0.
- **Depth Anything V2 Small and GeoCalib:** Apache-2.0.
- **Mask2Former COCO weights:** check the model card on Hugging Face.

Only publish footage you filmed yourself or have permission to use.

## Learn it

1. Read [the architecture](docs/ARCHITECTURE.md).
2. Work through [the learning plan](docs/LEARNING_PLAN.md); every step lists what it teaches and its result.
3. Look up unfamiliar terms in [the glossary](docs/GLOSSARY.md).

## Repository map

```
configs/      Tunable settings
data/         Video, labels, trajectories and the model-output cache (ignored by Git)
docs/         Architecture, learning plan and glossary
models/       Downloaded and trained weights (ignored by Git)
notebooks/    Experiments
outputs/      Rendered videos and results (ignored by Git)
scripts/      Command-line programs
src/ski_paths/
  schemas.py    Data passed between stages
  pipeline.py   Runs stages in order
  confidence.py How much to trust each frame
  ingest/       Video reading, cut detection, optional GoPro telemetry
  perception/   Pre-trained scene models
  geometry/     Camera, ground and coordinate math
  terrain/      Map of the snow ahead and beginner difficulty rules
  tracking/     Following other skiers
  prediction/   Custom-trained movement model
  avoidance/    What is in the way, and which side to pass it on
  rendering/    Debug views and the final overlay
  evaluation/   Metrics
tests/        Tests (CPU only, no footage needed)
```
