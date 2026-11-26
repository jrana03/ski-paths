"""Step 1.3 checkpoint: export a real clip with a fake overlay and watch it.

    python scripts/export_debug_video.py data/raw/dev/clip1.mp4

The mask is fake (top third sky, bottom two thirds snow) because the real
segmentation model arrives in step 1.4. Writes outputs/debug_overlay.mp4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

# Make the src/ package importable without installing it; parents[1] is the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.ingest.shots import split_into_shots  # noqa: E402
from ski_paths.ingest.video import iter_frames  # noqa: E402
from ski_paths.rendering.debug import draw_scene_mask, write_debug_video  # noqa: E402
from ski_paths.schemas import SceneClass, SceneMask  # noqa: E402


def fake_mask(height: int, width: int) -> SceneMask:
    """Return a placeholder SceneMask: sky in the top third, snow below."""
    labels = np.full((height, width), SceneClass.SNOW, dtype=np.uint8)
    labels[: height // 3] = SceneClass.SKY
    return SceneMask(labels=labels)


def main() -> None:
    """Parse arguments, list the shots, and write the first few seconds with a fake mask overlay."""
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--output", default="outputs/debug_overlay.mp4")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    # Replace with load_config once you finish step 0.4.
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    shots = split_into_shots(args.video, config)
    print(f"Found {len(shots)} shot(s): " + ", ".join(f"{s.start_frame}-{s.end_frame}" for s in shots))

    fps = float(config["video"]["processing_fps"])
    max_frames = int(args.seconds * fps)

    # A generator, so frames stream to the writer one at a time instead of all being held in memory.
    def overlaid_frames():
        for count, frame in enumerate(iter_frames(args.video, config)):
            if count >= max_frames:
                return
            height, width = frame.image.shape[:2]
            yield draw_scene_mask(frame.image, fake_mask(height, width))

    written = write_debug_video(overlaid_frames(), args.output, fps)
    print(f"Wrote {written} frames to {args.output}. Open it and check it plays with sensible colors.")


if __name__ == "__main__":
    main()
