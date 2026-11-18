"""Command line entry point: render one video.

Examples once built:
    python scripts/run_pipeline.py clip.mp4 terrain.mp4                   # Default terrain view
    python scripts/run_pipeline.py clip.mp4 carving.mp4 --style carving   # Optimal path view
"""

from __future__ import annotations


def main() -> None:
    """Pseudocode:
        parse input path, output path, config path and an optional --style
        style = SkiStyle(--style) if given, otherwise None for the terrain view
        config = load_config(config path)
        run_pipeline(input, output, config, style)
        print the output location and a summary of low-confidence shots
    """
    raise NotImplementedError("Step 1.8")


if __name__ == "__main__":
    main()
