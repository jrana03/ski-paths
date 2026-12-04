"""Run the final evaluation with every boost off. Learning step 7.3.

    python scripts/evaluate.py                    # all held-out clips
    python scripts/evaluate.py --stress           # also run the stress clips (slow: real models, no cache)
    python scripts/evaluate.py --clips data/raw/heldout/clip1.mp4

For each held-out clip: render it, keep a record of what every frame showed,
then score each layer. Writes outputs/eval/<clip>.mp4 and .json, and
outputs/results.md with one table per layer.

Hazard events must be labeled by hand to measure lead time and false
alarms (format in src/ski_paths/evaluation/avoidance_metrics.py). Clips
without labels still get the label-free numbers: how often warnings appear,
how steady they are, and how close arrows pass to obstacles and to where
skiers really went.

Held-out clips should be watched as little as possible before this runs:
every look at them while tuning makes the final numbers more optimistic.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ski_paths.evaluation.avoidance_metrics import (  # noqa: E402
    detour_clearance, false_alarm_rate, side_flip_rate, warning_episodes, warning_lead_time,
)
from ski_paths.pipeline import run_pipeline, video_name  # noqa: E402
from ski_paths.schemas import GroundTrajectory  # noqa: E402

EVAL_DIR = Path("outputs/eval")
EVENT_DIR = Path("data/labels/hazard_events")
TRAJECTORY_DIR = Path("data/trajectories")


def boosts_off(config: dict) -> dict:
    """A copy of config with every optional boost disabled: the honest, no-extras setting."""
    config = copy.deepcopy(config)
    config["boosts"] = {key: (False if isinstance(value, bool) else None)
                        for key, value in (config.get("boosts") or {}).items()}
    return config


def render(clip: Path, config: dict, reuse: bool) -> tuple:
    """Render one clip to outputs/eval; return (records, notes, seconds). Reuses saved records if asked."""
    name = video_name(clip)
    video, saved = EVAL_DIR / f"{name}.mp4", EVAL_DIR / f"{name}.json"
    if reuse and saved.exists() and video.exists():
        data = json.loads(saved.read_text())
        return data["records"], data["notes"], data["seconds"]
    records, start = [], time.time()
    notes = run_pipeline(str(clip), str(video), config, records)
    seconds = time.time() - start
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"records": records, "notes": notes, "seconds": seconds}))
    return records, notes, seconds


def shot_trajectories(name: str) -> list:
    """[(shot id, GroundTrajectory)] for a clip, from scripts/build_trajectories.py output."""
    pairs = []
    for path in sorted(TRAJECTORY_DIR.glob(f"{name}-shot*.json")):
        shot = json.loads(path.read_text())
        for t in shot["trajectories"]:
            pairs.append((shot["shot"], GroundTrajectory(t["track_id"], np.array(t["times_s"]), np.array(t["xy_m"]))))
    return pairs


def layer_summary(records: list) -> dict:
    """Label-free numbers about what was drawn."""
    shown = [r for r in records if not r.get("plain")]
    n = max(len(records), 1)
    colored = sum(1 for r in shown if r["colored_cells"] > 0 and r["opacity"] > 0)
    levels = np.sum([[r["level_counts"].get(str(k), r["level_counts"].get(k, 0)) for k in range(1, 5)]
                     for r in shown], axis=0) if shown else np.zeros(4)
    episodes = warning_episodes(records)
    duration = (records[-1]["time_s"] - records[0]["time_s"]) if len(records) > 1 else 0.0
    return {
        "frames": len(records),
        "overlay_frames_share": len(shown) / n,
        "mean_opacity": float(np.mean([r["opacity"] for r in shown])) if shown else 0.0,
        "terrain_visible_share": colored / n,
        "level_share": (levels / max(levels.sum(), 1)).round(2).tolist(),  # green, yellow, orange, red
        "skier_frames_share": sum(1 for r in shown if r["skiers"]) / n,
        "route_frames_share": sum(1 for r in shown if r["predictions"]) / n,
        "arrow_frames_share": sum(1 for r in shown if r["detour_side"]) / n,
        "blocked_frames_share": sum(1 for r in shown if r["blocked"]) / n,
        "heading_measured_share": sum(1 for r in shown if r["heading_measured"]) / max(len(shown), 1),
        "warnings_per_minute": len(episodes) / (duration / 60) if duration > 0 else 0.0,
        "flips_per_minute": side_flip_rate(records),
    }


def prediction_table(names: list, config: dict) -> list:
    """Constant velocity vs. transformer on these clips' trajectories (scripts/train_predictor.py scoring)."""
    from train_predictor import load_trajectories, score  # noqa: E402

    from ski_paths.prediction.baseline import ConstantVelocityPredictor
    from ski_paths.prediction.dataset import make_windows

    pairs = [p for p in load_trajectories(TRAJECTORY_DIR) if p[0] in names]
    windows = make_windows(pairs, config)
    if not windows:
        return []
    level = float(config["prediction"].get("coverage_level", 0.9))
    predictors = {"constant velocity": ConstantVelocityPredictor(config)}
    checkpoint = config["models"].get("predictor_checkpoint")
    if checkpoint and Path(checkpoint).exists():
        from ski_paths.prediction.model import LearnedPredictor

        predictors["transformer"] = LearnedPredictor(config, checkpoint)
    return [(name, len(windows), score(p, windows, level)) for name, p in predictors.items()]


def fmt(value, digits=2) -> str:
    """A table cell: numbers rounded, missing values as a dash."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def run_stress(config: dict) -> list:
    """Run every stress clip; record whether it finished, how long it took, and how confident it was."""
    rows = []
    for clip in sorted(Path("data/raw/stress").glob("*.mp4")):
        records, start = [], time.time()
        try:
            notes = run_pipeline(str(clip), str(EVAL_DIR / f"stress-{clip.stem}.mp4"), config, records)
            shown = [r for r in records if not r.get("plain")]
            rows.append((clip.name, "finished", time.time() - start,
                         float(np.mean([r["opacity"] for r in shown])) if shown else 0.0, "; ".join(notes)))
        except Exception as error:  # This is exactly what the stress test is looking for
            rows.append((clip.name, f"CRASHED: {error}", time.time() - start, 0.0, ""))
        print(rows[-1][:4])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--clips", nargs="*", help="default: every clip in data/raw/heldout")
    parser.add_argument("--stress", action="store_true", help="also run data/raw/stress (slow)")
    parser.add_argument("--reuse", action="store_true", help="reuse renders already in outputs/eval")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = boosts_off(yaml.safe_load(file))

    clips = [Path(c) for c in args.clips] if args.clips else sorted(Path("data/raw/heldout").glob("*.mp4"))
    lines = ["# Final evaluation", "", "All boosts off. Generated by `scripts/evaluate.py`.", ""]
    layer_rows, avoidance_rows, labeled_any = [], [], False
    for clip in clips:
        name = video_name(clip)
        records, notes, seconds = render(clip, config, args.reuse)
        print(f"{name}: {len(records)} frames in {seconds:.0f} s {notes or ''}")
        summary = layer_summary(records)
        layer_rows.append((name, seconds, summary))

        clearance = detour_clearance(records, shot_trajectories(name))
        events_path = EVENT_DIR / f"{name}.json"
        lead, false_alarms = None, None
        if events_path.exists():
            labeled_any = True
            events = json.loads(events_path.read_text())
            leads = warning_lead_time(records, events)
            lead = (float(np.median([x["lead_s"] for x in leads])) if leads else None,
                    sum(1 for x in leads if x["lead_s"] == 0), len(leads))
            false_alarms = false_alarm_rate(records, events)
        avoidance_rows.append((name, summary, clearance, lead, false_alarms))

    lines += ["## Terrain and skiers", "",
              "| clip | frames | render s | overlay shown | mean opacity | colors visible | green/yellow/orange/red "
              "| skiers seen | routes shown |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, seconds, s in layer_rows:
        lines.append(f"| {name} | {s['frames']} | {seconds:.0f} | {s['overlay_frames_share']:.0%} | "
                     f"{s['mean_opacity']:.2f} | {s['terrain_visible_share']:.0%} | "
                     f"{' / '.join(f'{v:.0%}' for v in s['level_share'])} | {s['skier_frames_share']:.0%} | "
                     f"{s['route_frames_share']:.0%} |")

    lines += ["", "## Go-around arrows", "",
              "| clip | arrows | slow down | warnings/min | side flips/min | heading measured "
              "| closest to obstacle m | closest to a real skier m | median lead s (missed/events) | false alarms |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s, clearance, lead, false_alarms in avoidance_rows:
        lead_text = f"{fmt(lead[0], 1)} ({lead[1]}/{lead[2]})" if lead else "no labels"
        lines.append(f"| {name} | {s['arrow_frames_share']:.0%} | {s['blocked_frames_share']:.0%} | "
                     f"{s['warnings_per_minute']:.1f} | {fmt(s['flips_per_minute'], 1)} | "
                     f"{s['heading_measured_share']:.0%} | {fmt(clearance['static_m'], 1)} | "
                     f"{fmt(clearance['skier_m'], 1)} | {lead_text} | "
                     f"{fmt(false_alarms) if false_alarms is not None else 'no labels'} |")
    if not labeled_any:
        lines += ["", f"No hazard events labeled yet: add {EVENT_DIR}/<clip>.json to measure lead time "
                      "and false alarms."]

    rows = prediction_table([video_name(c) for c in clips], config)
    if rows:
        lines += ["", "## Skier movement prediction (these clips' trajectories)", "",
                  "| predictor | windows | ADE m | FDE m | 90% coverage |", "|---|---|---|---|---|"]
        for name, count, s in rows:
            lines.append(f"| {name} | {count} | {s['ADE']:.2f} | {s['FDE']:.2f} | {s['coverage']:.2f} |")
        lines += ["", "The transformer was trained on dev clips and validated (epoch picked) on heldout-clip1, "
                      "so heldout-clip1's numbers are optimistic."]

    if args.stress:
        lines += ["", "## Stress clips", "", "| clip | result | seconds | mean opacity | notes |", "|---|---|---|---|---|"]
        for clip, result, seconds, opacity, notes in run_stress(config):
            lines.append(f"| {clip} | {result} | {seconds:.0f} | {opacity:.2f} | {notes} |")

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
