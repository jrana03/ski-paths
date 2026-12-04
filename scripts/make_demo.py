"""Create the portfolio video. Learning step 7.4.

    python scripts/make_demo.py
    python scripts/make_demo.py --clips data/raw/heldout/clip1.mp4 --seconds 15

Structure of outputs/demo.mp4:
    1. title card: what the overlay shows
    2. a few seconds of raw footage, then the same moment with the overlay
    3. the best stretch of each clip, with a caption the first time each layer appears
    4. end card: the safety note and the main limitations

"Best stretch" is picked automatically from the per-frame records: the
window with the most frames showing terrain colors, predicted routes and
go-around arrows. Also writes outputs/demo_share.mp4, a smaller copy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ski_paths.pipeline import run_pipeline, video_name  # noqa: E402

PARTS_DIR = Path("outputs/demo_parts")
FONT = cv2.FONT_HERSHEY_DUPLEX
CAPTION_SECONDS = 2.5
CAPTIONS = {  # Layer -> caption shown the first time it appears in the demo
    "terrain": "Snow colored by difficulty for a beginner",
    "routes": "Other skiers, with their predicted route for the next 3 s",
    "arrow": "Something in the way: arrows show which side to pass on",
    "blocked": "No safe side: slow down",
}


def render_clip(clip: Path, config: dict, reuse: bool) -> tuple:
    """Render a clip with the full overlay; return (video path, per-frame records)."""
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    name = video_name(clip)
    video, saved = PARTS_DIR / f"{name}.mp4", PARTS_DIR / f"{name}.json"
    if reuse and video.exists() and saved.exists():
        return video, json.loads(saved.read_text())
    records = []
    run_pipeline(str(clip), str(video), config, records)
    saved.write_text(json.dumps(records))
    return video, records


def layers_in(record) -> set:
    """Which layers a frame visibly shows."""
    if record.get("plain") or record["opacity"] <= 0:
        return set()
    found = set()
    if record["colored_cells"] > 0:
        found.add("terrain")
    if record["predictions"] > 0:
        found.add("routes")
    if record["arrow_opacity"] > 0 and record["detour_side"]:
        found.add("arrow")
    elif record["arrow_opacity"] > 0 and record["blocked"]:
        found.add("blocked")
    return found


def best_window(records: list, frames: int) -> int:
    """Start index of the frames-long window that shows the most (arrows count most, they are rarest)."""
    weights = {"terrain": 1.0, "routes": 2.0, "arrow": 3.0, "blocked": 1.0}
    score = np.array([sum(weights[layer] for layer in layers_in(r)) for r in records])
    if len(score) <= frames:
        return 0
    # A running sum gives every window's total at once: totals[k] = sum of score[k : k + frames].
    totals = np.convolve(score, np.ones(frames), mode="valid")
    return int(np.argmax(totals))


def read_frames(path, start: int, count: int) -> list:
    """count consecutive frames of a video from frame start, as RGB."""
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(count):
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def read_source_frames(clip: Path, indices: list, size: tuple) -> list:
    """The raw source frames with these indices (in order), resized to size (width, height)."""
    wanted = set(indices)
    capture = cv2.VideoCapture(str(clip))
    capture.set(cv2.CAP_PROP_POS_FRAMES, min(indices))
    index, found = min(indices), {}
    while index <= max(indices):
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            found[index] = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_AREA)
        index += 1
    capture.release()
    return [found[i] for i in indices if i in found]


def put_lines(image, lines: list, top: int, scale: float, box: bool = True):
    """Centered lines of text, optionally on a dark translucent box."""
    height, width = image.shape[:2]
    thickness = max(1, int(round(2 * scale)))
    sizes = [cv2.getTextSize(line, FONT, scale, thickness)[0] for line in lines]
    gap = int(16 * scale)
    if box:
        widest = max(w for w, _ in sizes)
        total = sum(h for _, h in sizes) + gap * len(lines)
        shade = image.copy()
        cv2.rectangle(shade, ((width - widest) // 2 - gap, top - gap), ((width + widest) // 2 + gap, top + total),
                      (0, 0, 0), -1)
        image = cv2.addWeighted(shade, 0.55, image, 0.45, 0)
    y = top
    for line, (w, h) in zip(lines, sizes):
        y += h
        cv2.putText(image, line, ((width - w) // 2, y), FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += gap
    return image


def card(size: tuple, title: str, lines: list) -> np.ndarray:
    """A plain dark slide with a title and a few lines."""
    width, height = size
    image = np.full((height, width, 3), (18, 24, 32), np.uint8)
    scale = height / 720
    image = put_lines(image, [title], int(height * 0.28), 1.6 * scale, box=False)
    return put_lines(image, lines, int(height * 0.45), 0.8 * scale, box=False)


def open_writer(path: Path, fps: float, size: tuple):
    """H.264 when this OpenCV build has it (plays in browsers), otherwise basic MPEG-4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Could not open a video writer for {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--clips", nargs="*", default=["data/raw/heldout/clip1.mp4", "data/raw/dev/clip5.mp4"])
    parser.add_argument("--seconds", type=float, default=12.0, help="length of each clip's stretch")
    parser.add_argument("--raw-seconds", type=float, default=2.5, help="raw footage shown before the overlay")
    parser.add_argument("--output", default="outputs/demo.mp4")
    parser.add_argument("--share-width", type=int, default=854, help="width of the smaller shareable copy")
    parser.add_argument("--reuse", action="store_true", help="reuse renders already in outputs/demo_parts")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    fps = float(config["video"]["processing_fps"])

    segments = []  # (clip, overlay frames, their records)
    for clip in map(Path, args.clips):
        video, records = render_clip(clip, config, args.reuse)
        start = best_window(records, int(args.seconds * fps))
        frames = read_frames(video, start, int(args.seconds * fps))
        segments.append((clip, frames, records[start:start + len(frames)]))
        shown = sorted(set().union(*(layers_in(r) for r in segments[-1][2])))
        print(f"{video_name(clip)}: {len(frames)} frames from {records[start]['time_s']:.1f} s, showing {shown}")

    height, width = segments[0][1][0].shape[:2]
    size = (width, height)
    output = []
    title = card(size, "Ski Paths", [
        "A computer vision overlay for ski POV video:",
        "beginner difficulty of the snow ahead,",
        "other skiers and where they are heading,",
        "and which way to go around what is in the way.",
    ])
    output += [title] * int(3.0 * fps)

    # Before and after: the same moment raw, then with the overlay.
    clip, frames, records = segments[0]
    raw_count = int(args.raw_seconds * fps)
    raw = read_source_frames(clip, [r["frame"] for r in records[:raw_count]], size)
    output += [put_lines(image, ["Raw footage"], int(height * 0.06), height / 720) for image in raw]

    # Captions are queued and shown one at a time, CAPTION_SECONDS each, in the
    # order the layers first appear (several often appear on the same frame).
    seen, queue, left = set(), [], 0
    for clip, frames, records in segments:
        for image, record in zip(frames, records):
            for layer in sorted(layers_in(record) - seen):
                seen.add(layer)
                queue.append(CAPTIONS[layer])
            if left == 0 and queue:
                left = int(CAPTION_SECONDS * fps)
            if left > 0:
                image = put_lines(image, [queue[0]], int(height * 0.06), 0.75 * height / 720)
                left -= 1
                if left == 0:
                    queue.pop(0)
            output.append(image)

    output += [card(size, "Limits", [
        "Offline visualization of recorded video, not on-slope guidance.",
        "It cannot see hazards out of frame; distances and speeds are estimates.",
        "Trained and checked on a handful of clips: expect mistakes elsewhere.",
        "When it is unsure, the overlay fades instead of guessing.",
    ])] * int(4.0 * fps)

    share_size = (args.share_width, int(round(height * args.share_width / width / 2)) * 2)
    writers = [(open_writer(Path(args.output), fps, size), size),
               (open_writer(Path(args.output).with_name(Path(args.output).stem + "_share.mp4"), fps, share_size),
                share_size)]
    for image in output:
        for writer, target in writers:
            frame = image if target == size else cv2.resize(image, target, interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    for writer, _ in writers:
        writer.release()
    print(f"Wrote {args.output} ({len(output) / fps:.1f} s) and its _share copy; layers shown: {sorted(seen)}")


if __name__ == "__main__":
    main()
