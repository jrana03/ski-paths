"""Fine-tune the skier detector on your own labeled frames. Step 4.2.

Transfer learning: start from YOLO weights pre-trained on COCO (which already
knows what people look like) and keep training on ski frames, so it learns
ski-specific looks: tiny distant skiers, motion blur, goggles and bulky jackets,
people half hidden in powder.

Workflow (run from the project root):

1. Export frames to label, keeping whole videos in one split (no leakage):
       python scripts/fine_tune.py export-frames data/raw/dev/clip1.mp4 data/raw/dev/clip2.mp4 --split train
       python scripts/fine_tune.py export-frames data/raw/dev/clip3.mp4 --split val
2. Label every skier and snowboarder with a box in a tool that exports YOLO
   format (one class, "skier"), for example CVAT, Label Studio or Roboflow.
   Put each image's .txt file in data/labels/detector/labels/<split>/ next to the images folder.
3. Measure the pre-trained model on the held-out labels:
       python scripts/fine_tune.py evaluate --weights models/yolo11s.pt
4. Fine-tune, then compare on the same labels:
       python scripts/fine_tune.py train --base models/yolo11s.pt --epochs 50
5. If the new score is better, set models.detector in configs/default.yaml to
   models/detector_finetuned.pt and delete the detection cache files.

Folder layout (the standard Ultralytics one):
    data/labels/detector/images/train/*.jpg   data/labels/detector/labels/train/*.txt
    data/labels/detector/images/val/*.jpg     data/labels/detector/labels/val/*.txt
Each .txt line: class center_x center_y width height, all 0-1 fractions of the image size.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ski_paths.evaluation.perception_metrics import detection_map, precision_recall  # noqa: E402
from ski_paths.schemas import Detection  # noqa: E402

DATA_DIR = Path("data/labels/detector")
OUTPUT_WEIGHTS = Path("models/detector_finetuned.pt")


def export_frames(videos: list, split: str, every_seconds: float, config: dict) -> None:
    """Save one frame every every_seconds from each video into images/<split>, ready to label."""
    import cv2

    from ski_paths.ingest.video import iter_frames

    out = DATA_DIR / "images" / split
    out.mkdir(parents=True, exist_ok=True)
    for video in videos:
        last = -np.inf
        saved = 0
        for frame in iter_frames(video, config):
            if frame.time_s - last < every_seconds:
                continue
            last = frame.time_s
            # The video name in the file name lets you check that no video is in both splits.
            path = out / f"{Path(video).stem}_{frame.index:06d}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR))
            saved += 1
        print(f"{video}: saved {saved} frames to {out}")


def load_yolo_labels(split: str) -> dict:
    """Return {image path: N x 4 pixel boxes} for every image in a split, from YOLO-format .txt files.

    An image with no .txt file (or an empty one) has no skiers, which is a valid
    label: it teaches the model what is not a skier.
    """
    import cv2

    labels = {}
    for image_path in sorted((DATA_DIR / "images" / split).glob("*.jpg")):
        height, width = cv2.imread(str(image_path)).shape[:2]
        label_path = DATA_DIR / "labels" / split / (image_path.stem + ".txt")
        rows = np.loadtxt(label_path, ndmin=2) if label_path.exists() and label_path.stat().st_size else np.empty((0, 5))
        # Convert normalized center/size to pixel corners.
        cx, cy, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
        labels[str(image_path)] = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return labels


def evaluate(weights: str, config: dict, split: str = "val") -> float:
    """Print and return AP at IoU 0.5 for a weights file on a labeled split.

    The score threshold is very low here on purpose: AP sweeps every threshold
    itself, so it needs the weak detections too.
    """
    from ultralytics import YOLO

    labels = load_yolo_labels(split)
    if not labels:
        raise SystemExit(f"No images in {DATA_DIR / 'images' / split}")
    model = YOLO(weights)
    predictions = {}
    for image_path in labels:
        boxes = model.predict(image_path, imgsz=int(config["detection"]["image_size"]), conf=0.01,
                              classes=[0], verbose=False)[0].boxes
        predictions[image_path] = [
            Detection(box_xyxy=b, score=float(s)) for b, s in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
        ]
    ap = detection_map(predictions, labels)
    # Precision and recall at the score the tracker uses to start tracks.
    precision, recall, scores = precision_recall(predictions, labels)
    at = np.searchsorted(-scores, -float(config["tracking"]["high_score"]), side="right") - 1
    summary = f"precision {precision[at]:.2f}, recall {recall[at]:.2f}" if at >= 0 else "no detections above it"
    total = sum(len(b) for b in labels.values())
    print(f"{weights}: AP@0.5 = {ap:.3f} on {len(labels)} images / {total} skiers; "
          f"at score {config['tracking']['high_score']}: {summary}")
    return ap


def fine_tune_detector(base: str, epochs: int, config: dict) -> None:
    """Measure, train from pre-trained weights, measure again, keep the new weights only if better."""
    from ultralytics import YOLO

    before = evaluate(base, config)
    # Ultralytics reads the dataset description from a small YAML file.
    model = YOLO(base)
    data_yaml = DATA_DIR / "data.yaml"
    # Keep all 80 COCO class names, with our skier labels as class 0 ("person").
    # Declaring a new 1-class dataset instead makes Ultralytics throw away the
    # pre-trained classification layer and start it from random numbers, which
    # a few dozen boxes cannot retrain: AP fell from 0.84 to 0.04 that way.
    data_yaml.write_text(yaml.safe_dump({
        "path": str(DATA_DIR.resolve()), "train": "images/train", "val": "images/val",
        "names": dict(model.names),
    }))
    # freeze=10 keeps the first 10 layers (the general-purpose feature extractor, or "backbone")
    # fixed, so a small dataset only adjusts the later layers and is less likely to overfit.
    # A small fixed learning rate (lr0) nudges the pre-trained weights instead of overwriting them.
    # patience stops training early when the validation score stops improving.
    result = model.train(
        data=str(data_yaml), epochs=epochs, imgsz=int(config["detection"]["image_size"]),
        freeze=10, patience=15, batch=8, optimizer="SGD", lr0=0.001, warmup_epochs=0,
        project=str(Path("models/detector_runs").resolve()), name="finetune", exist_ok=True,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    after = evaluate(str(best), config)
    if after > before:
        OUTPUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, OUTPUT_WEIGHTS)
        print(f"Improved {before:.3f} -> {after:.3f}. Saved {OUTPUT_WEIGHTS}; set models.detector to use it.")
    else:
        print(f"No improvement ({before:.3f} -> {after:.3f}). Keep the pre-trained weights; "
              "more or more varied labels usually help.")


def fine_tune_segmenter() -> None:
    """Pseudocode (only if Milestone 1 showed the segmenter needs it):
        label snow / tree / rock / person masks on a modest set of frames
        measure Mask2Former's IoU per class on held-out frames
        fine-tune with transformers' Trainer from the COCO panoptic weights
        measure again on the same frames, keep the new weights only if better
    """
    raise NotImplementedError("Step 4.2, optional")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-frames", help="save frames to label")
    export.add_argument("videos", nargs="+")
    export.add_argument("--split", choices=["train", "val"], required=True)
    export.add_argument("--every", type=float, default=1.0, help="seconds between saved frames")
    score = commands.add_parser("evaluate", help="AP of a weights file on the val labels")
    score.add_argument("--weights", default="models/yolo11s.pt")
    train = commands.add_parser("train", help="fine-tune and compare")
    train.add_argument("--base", default="models/yolo11s.pt")
    train.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if args.command == "export-frames":
        export_frames(args.videos, args.split, args.every, config)
    elif args.command == "evaluate":
        evaluate(args.weights, config)
    else:
        fine_tune_detector(args.base, args.epochs, config)


if __name__ == "__main__":
    main()
