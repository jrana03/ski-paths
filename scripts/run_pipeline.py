"""Command line entry point: render one video in one style.

Example once built:
    python scripts/run_pipeline.py clip.mp4 output.mp4 --style carving
"""

from __future__ import annotations


def main() -> None:
    """Pseudocode:
        parse input path, output path, style and config path
        config = load_config(config path)
        run_pipeline(input, output, style, config)
        print the output location and a summary of low-confidence shots
    """
    raise NotImplementedError("Step 1.8")


if __name__ == "__main__":
    main()
