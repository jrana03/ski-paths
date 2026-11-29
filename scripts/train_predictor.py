"""Train the skier movement predictor and compare it with the baseline. Steps 5.1, 5.4 and 5.5.

    python scripts/train_predictor.py
    python scripts/train_predictor.py --val-videos heldout-clip1      # choose the validation videos
    python scripts/train_predictor.py --baseline-only                 # step 5.1: baseline scores only

Reads data/trajectories/*.json (from scripts/build_trajectories.py), cuts
windows, splits by video, trains, then prints a results table:
constant velocity vs. transformer, overall and for straight vs. turning
windows, with the calibration of each one's 90% uncertainty ellipses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.evaluation.prediction_metrics import (  # noqa: E402
    average_displacement_error, final_displacement_error, heading_change_degrees, uncertainty_coverage,
)
from ski_paths.prediction.baseline import ConstantVelocityPredictor  # noqa: E402
from ski_paths.prediction.dataset import TrajectoryDataset, make_windows, split_by_source_video  # noqa: E402
from ski_paths.schemas import GroundTrajectory  # noqa: E402

TRAJECTORY_DIR = Path("data/trajectories")
LOG_PATH = Path("outputs/predictor_training.csv")


def load_trajectories(folder: Path) -> list:
    """Return [(source video, GroundTrajectory)] from every JSON file build_trajectories.py wrote."""
    pairs = []
    for path in sorted(folder.glob("*.json")):
        shot = json.loads(path.read_text())
        for t in shot["trajectories"]:
            pairs.append((shot["video"], GroundTrajectory(t["track_id"], np.array(t["times_s"]), np.array(t["xy_m"]))))
    return pairs


def score(predictor, windows: list, level: float) -> dict:
    """ADE, FDE and ellipse coverage of a predictor (anything with predict_points) on raw windows."""
    outputs = [predictor.predict_points(w.past) for w in windows]
    means = np.array([m for m, _ in outputs])
    covariances = np.array([c for _, c in outputs])
    actual = np.array([w.future for w in windows])
    return {
        "ADE": average_displacement_error(means, actual),
        "FDE": final_displacement_error(means, actual),
        "coverage": uncertainty_coverage(means, covariances, actual, level),
    }


def results_table(predictors: dict, windows: list, config: dict) -> None:
    """Print one row per predictor and situation. Lower ADE/FDE is better; coverage should be near the level."""
    level = float(config["prediction"].get("coverage_level", 0.9))
    threshold = float(config["prediction"].get("turning_threshold_deg", 20.0))
    turns = heading_change_degrees(np.array([w.past for w in windows]), np.array([w.future for w in windows]))
    groups = {"all": windows,
              f"straight (<{threshold:.0f} deg)": [w for w, t in zip(windows, turns) if t < threshold],
              f"turning (>={threshold:.0f} deg)": [w for w, t in zip(windows, turns) if t >= threshold]}
    print(f"\n{'predictor':22s} {'situation':20s} {'windows':>7s} {'ADE m':>7s} {'FDE m':>7s} {f'cover@{level:.0%}':>10s}")
    for name, predictor in predictors.items():
        for group, items in groups.items():
            if not items:
                continue
            s = score(predictor, items, level)
            print(f"{name:22s} {group:20s} {len(items):7d} {s['ADE']:7.2f} {s['FDE']:7.2f} {s['coverage']:10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--val-videos", nargs="*", help="video names (as in the JSON files) to validate on")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    settings = config["prediction"]

    trajectories = load_trajectories(TRAJECTORY_DIR)
    windows = make_windows(trajectories, config)
    if not windows:
        raise SystemExit(f"No windows: run scripts/build_trajectories.py first, or record longer trajectories")
    train, validation = split_by_source_video(windows, float(settings.get("validation_fraction", 0.3)),
                                              int(settings.get("seed", 0)), args.val_videos)
    print(f"{len(windows)} windows from {len({w.source_video for w in windows})} videos: "
          f"{len(train)} train ({sorted({w.source_video for w in train})}), "
          f"{len(validation)} validation ({sorted({w.source_video for w in validation})})")

    predictors = {"constant velocity": ConstantVelocityPredictor(config)}
    if not args.baseline_only:
        from ski_paths.prediction.model import LearnedPredictor
        from ski_paths.prediction.train import train_model

        checkpoint = config["models"]["predictor_checkpoint"]
        train_model(
            TrajectoryDataset(train, augment=True, seed=int(settings.get("seed", 0))),
            TrajectoryDataset(validation), config, checkpoint, LOG_PATH,
        )
        predictors["transformer"] = LearnedPredictor(config, checkpoint)
        print(f"Training curves: {LOG_PATH}")
    results_table(predictors, validation, config)


if __name__ == "__main__":
    main()
