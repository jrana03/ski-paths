"""Command line entry point: render one video.

    python scripts/run_pipeline.py clip.mp4 terrain.mp4                   # Default terrain view
    python scripts/run_pipeline.py clip.mp4 carving.mp4 --style carving   # Optimal path view

Until Milestone 2, every run produces the step 1.8 debug video
(segmentation mask, horizon and a depth panel); --style is accepted but unused.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.pipeline import run_pipeline  # noqa: E402
from ski_paths.schemas import SkiStyle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--style", choices=[s.value for s in SkiStyle], default=None)
    args = parser.parse_args()

    style = SkiStyle(args.style) if args.style else None
    # Replace with load_config once you finish step 0.4.
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    summary = run_pipeline(args.input, args.output, config, style)
    print(f"Wrote {args.output}")
    for line in summary or []:
        print("  " + line)


if __name__ == "__main__":
    main()
