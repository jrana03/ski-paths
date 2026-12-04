"""Render the final overlay for whole clips, with and without go-around arrows.

    python scripts/render_final.py data/raw/heldout/clip1.mp4 data/raw/dev/clip5.mp4

For each clip, one pipeline pass writes two smaller "share" copies (no
captions, title cards or cuts, unlike scripts/make_demo.py):
    outputs/final/<clip>_arrows_share.mp4      everything, including arrows and "slow down"
    outputs/final/<clip>_no-arrows_share.mp4   the same frames with the guidance layer off

Both versions come from the same pass, so they are frame-for-frame identical
apart from the arrows. The trick: compose_overlay is wrapped so that every
frame is drawn twice (rendering.show_arrows on and off), and the video writer
is wrapped so the "off" twin of each frame goes to the second file.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ski_paths import pipeline  # noqa: E402
from ski_paths.pipeline import run_pipeline, video_name  # noqa: E402
from ski_paths.rendering.hud import compose_overlay  # noqa: E402

OUTPUT_DIR = Path("outputs/final")


def open_writer(path: Path, fps: float, size: tuple):
    """Basic MPEG-4 writer. (This OpenCV build has no working H.264 encoder.)

    Retried a few times: a folder synced by OneDrive can briefly refuse new files.
    """
    for attempt in range(5):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if writer.isOpened():
            return writer
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not open a video writer for {path}")


def render(clip: Path, config: dict, width: int) -> list:
    """Render one clip to its two share copies; return the pipeline's notes."""
    name = video_name(clip)
    off_config = copy.deepcopy(config)
    off_config.setdefault("rendering", {})["show_arrows"] = False
    # id(arrows-on image) -> (that image, the same frame drawn with arrows off). Keeping the
    # image itself alive in the dict means its id cannot be reused by another frame.
    twins = {}

    def compose_both(overlay, config_used):
        on = compose_overlay(overlay, config_used)
        twins[id(on)] = (on, compose_overlay(overlay, off_config))
        return on

    def write_both(frames, _output_path, fps):
        writers, size = None, None
        for image in frames:
            # Frames without an overlay (short or failed shots) have no twin: they are the same in both.
            off = twins.pop(id(image), (image, image))[1]
            if writers is None:
                height, full_width = image.shape[:2]
                size = (width, int(round(height * width / full_width / 2)) * 2)
                writers = [open_writer(OUTPUT_DIR / f"{name}_{kind}_share.mp4", fps, size)
                           for kind in ("arrows", "no-arrows")]
            for writer, picture in zip(writers, (image, off)):
                small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
                writer.write(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        for writer in writers or []:
            writer.release()

    pipeline.compose_overlay, pipeline.write_debug_video = compose_both, write_both
    return run_pipeline(str(clip), "", config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--width", type=int, default=854, help="width of the share copies")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for clip in map(Path, args.clips):
        notes = render(clip, config, args.width)
        print(f"{video_name(clip)}: done {'; '.join(notes)}", flush=True)


if __name__ == "__main__":
    main()
