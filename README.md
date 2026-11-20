# Ski Paths

Give it an ordinary ski point-of-view (POV) video and it overlays three layers, so whatever the filming skier is approaching is mapped for them:

1. **Terrain difficulty:** the visible snow is colored by how difficult it is for a beginner skier.
2. **Other skiers:** each one is highlighted, with a predicted route for the next few seconds that widens with uncertainty.
3. **Go-around arrows:** when a tree, rock, fence or another skier is in the way, arrows on the snow show which side to pass it on.

| Color | Meaning for a beginner |
|---|---|
| Green | Comfortable: gentle and smooth |
| Yellow | Manageable with care |
| Orange | Challenging |
| Red | Avoid: too steep, too rough, or close to obstacles |
| No color | The camera can't see it well enough to judge |

> **Status:** Milestones 1 and 2 (video, scene models, ground geometry) are built. Later stages contain pseudocode and raise `NotImplementedError` until implemented.

> **Safety:** this is an offline visualization of recorded video. It cannot see hazards out of frame, and its distances are estimates. It must never be used as on-slope guidance.

## Start here

1. Read [the architecture](docs/ARCHITECTURE.md).
2. Work through [the learning plan](docs/LEARNING_PLAN.md) in order.
3. Look up unfamiliar terms in [the glossary](docs/GLOSSARY.md).

## Run it

```powershell
.venv\Scripts\python.exe scripts/run_pipeline.py data/raw/dev/clip1.mp4 outputs/debug.mp4
```

## Repository map

```
configs/      Tunable settings
data/         Video, labels, trajectories and the model-output cache (ignored by Git)
docs/         Architecture, learning plan and glossary
models/       Downloaded and trained weights (ignored by Git)
notebooks/    Your experiments
outputs/      Rendered videos and results (ignored by Git)
scripts/      Command-line programs
src/ski_paths/
  schemas.py    Data passed between stages
  pipeline.py   Runs stages in order
  ingest/       Video reading and cut detection
  perception/   Pre-trained scene models
  geometry/     Camera, ground and coordinate math
  terrain/      Map of the snow ahead and beginner difficulty rules
  tracking/     Following other skiers
  prediction/   Custom-trained movement model
  avoidance/    What is in the way, and which side to pass it on
  rendering/    Debug views and the final overlay
  evaluation/   Metrics
tests/        Tests, plus outlines to complete as you build
```
