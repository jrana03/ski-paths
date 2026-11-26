"""Command line entry point: render one video.

    python scripts/run_pipeline.py clip.mp4 output.mp4

The finished output colors the snow by beginner difficulty, highlights other
skiers with their predicted movement, and draws arrows around anything in the
way. Until Milestone 3 is built, it produces the Milestone 2 debug video
(scene mask, horizon, ground grid and a depth panel).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Make the src/ package importable without installing it; parents[1] is the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    """Parse arguments, load the config and render one video."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    # Replace with load_config once you finish step 0.4.
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    summary = run_pipeline(args.input, args.output, config)
    print(f"Wrote {args.output}")
    for line in summary or []:
        print("  " + line)


if __name__ == "__main__":
    main()
