# Ski Paths

Give it an ordinary ski point-of-view (POV) video and it overlays one of two views.

**Terrain view (default, when no style is selected):** the visible ground is colored in layers by how difficult it is for a beginner skier. Other skiers are ignored.

| Color | Meaning for a beginner |
|---|---|
| Green | Comfortable: gentle and smooth |
| Yellow | Manageable with care |
| Orange | Challenging |
| Red | Avoid: too steep, too rough, or close to obstacles |
| No color | The camera can't see it well enough to judge |

**Optimal path view (when a style is selected):** a heads-up-display path is drawn on the snow. Other skiers are highlighted, their movement is predicted, and the path avoids them.

| Style | Path character |
|---|---|
| Max speed | Close to straight downhill, minimal turning, wide margin around people |
| Learn to carve | Regular S-turns at a target radius |
| Beginner | Gentler lines, more speed-controlling turns, away from crowds |

> **Status:** project template. Every function contains pseudocode and raises `NotImplementedError` until it is implemented.

> **Safety:** this is an offline visualization of recorded video. It cannot see hazards out of frame and must never be used as on-slope guidance.

## Start here

1. Read [the architecture](docs/ARCHITECTURE.md).
2. Work through [the learning plan](docs/LEARNING_PLAN.md) in order.
3. Look up unfamiliar terms in [the glossary](docs/GLOSSARY.md).

## Repository map

```
configs/      Tunable settings and skiing-style preferences
data/         Video, labels and trajectories (ignored by Git)
docs/         Architecture, learning plan and glossary
models/       Downloaded and trained weights (ignored by Git)
notebooks/    Your experiments
outputs/      Rendered videos, cache and results (ignored by Git)
scripts/      Command-line programs
src/ski_paths/
  schemas.py    Data passed between stages
  pipeline.py   Runs stages in order
  ingest/       Video reading and cut detection
  perception/   Pre-trained scene models
  geometry/     Camera, ground and coordinate math
  tracking/     Following other skiers
  prediction/   Custom-trained movement model
  terrain/      Beginner difficulty rating for the terrain view
  planning/     Physics, costs and path search
  rendering/    Debug views and final overlay
  evaluation/   Metrics
tests/        Test outlines to complete as you build
```
