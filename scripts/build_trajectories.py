"""Create the skier movement dataset from videos. Learning step 4.6.

    python scripts/build_trajectories.py data/raw/dev/*.mp4

For each usable shot: perception (from the cache when possible), geometry,
detection and tracking, then keep only trajectories that look physically
plausible. Each shot is saved as one JSON file in data/trajectories/, named
after its source video so Milestone 5 can split by video without leakage.

Afterwards, explore the data in a notebook: track lengths, speeds, how often
skiers turn. That tells you whether there is enough to train on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.ingest.shots import split_into_shots  # noqa: E402
from ski_paths.ingest.video import iter_frames  # noqa: E402
from ski_paths.pipeline import build_geometry, follow_skiers, load_perception_models, run_perception, video_name  # noqa: E402

OUTPUT_DIR = Path("data/trajectories")
MAX_MEDIAN_SPEED_MS = 25.0  # About 90 km/h: faster than nearly all recreational skiing
MAX_STEP_SPEED_MS = 40.0  # A single jump faster than this is a tracking or geometry error


def check_trajectory(trajectory) -> str | None:
    """Return why a trajectory should be rejected, or None if it looks plausible."""
    steps = np.diff(trajectory.xy_m, axis=0)
    dt = np.diff(trajectory.times_s)
    speeds = np.linalg.norm(steps, axis=1) / dt
    if np.median(speeds) > MAX_MEDIAN_SPEED_MS:
        return "too fast overall"
    if speeds.max() > MAX_STEP_SPEED_MS:
        return "sudden jump"
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    window_seconds = float(config["prediction"]["observed_seconds"]) + float(config["prediction"]["future_seconds"])
    models = load_perception_models(config)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kept_count = kept_seconds = trainable_seconds = 0.0
    rejected: dict = {}

    for video in args.videos:
        name = video_name(video)
        for shot in split_into_shots(video, config):
            if not shot.usable:
                continue
            frames = list(iter_frames(video, config, shot.start_frame, shot.end_frame))
            perception = run_perception(frames, {}, config, models, f"{name}-shot{shot.shot_id}")
            try:
                geometry = build_geometry(frames, perception, {}, config)
            except ValueError as error:  # No ground plane: skiers cannot be placed on the snow
                rejected["no ground plane (shots)"] = rejected.get("no ground plane (shots)", 0) + 1
                print(f"{name} shot {shot.shot_id}: skipped ({error})")
                continue
            _, trajectories = follow_skiers(frames, perception, geometry, config)

            kept = []
            for trajectory in trajectories:
                reason = check_trajectory(trajectory)
                if reason:
                    rejected[reason] = rejected.get(reason, 0) + 1
                    continue
                kept.append(trajectory)
                duration = float(trajectory.times_s[-1] - trajectory.times_s[0])
                kept_seconds += duration
                # Only trajectories at least one full window long can become training examples.
                trainable_seconds += duration if duration >= window_seconds else 0.0
            kept_count += len(kept)

            record = {
                "video": name,
                "shot": shot.shot_id,
                "sample_hz": config["prediction"]["sample_hz"],
                "trajectories": [
                    {"track_id": t.track_id, "times_s": t.times_s.tolist(), "xy_m": t.xy_m.tolist()} for t in kept
                ],
            }
            (OUTPUT_DIR / f"{name}-shot{shot.shot_id}.json").write_text(json.dumps(record))
            print(f"{name} shot {shot.shot_id}: {len(trajectories)} trajectories, kept {len(kept)}")

    print(f"\nKept {int(kept_count)} trajectories, {kept_seconds:.0f} s in total; "
          f"{trainable_seconds:.0f} s in trajectories of at least {window_seconds:.0f} s (usable for training).")
    print("Rejected:", rejected or "none")


if __name__ == "__main__":
    main()
