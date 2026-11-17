# Data

Video and model files are ignored by Git. See learning plan steps 0.2 and 0.3.

| Folder | Contents |
|---|---|
| `raw/dev/` | Clips you look at and tune against while building |
| `raw/heldout/` | Clips from other cameras and resorts, used only to measure results |
| `raw/stress/` | Deliberately hard clips: flat light, cuts, no skiers, re-encoded web video, unusual mounts |
| `labels/` | Hand-labeled images for fine-tuning and evaluation |
| `trajectories/` | Skier movement data generated in step 4.6 |

Split clips by source video, never by frame. Neighboring frames are almost identical, so splitting by frame leaks test data into training and inflates your scores.

Only use public footage you have permission to use, especially in anything you publish.
