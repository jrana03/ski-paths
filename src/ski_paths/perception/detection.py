"""Find other skiers and snowboarders. Learning steps 4.1 and 4.2.

The detector is YOLO (You Only Look Once) from the Ultralytics package,
pre-trained on COCO, whose "person" class covers skiers and snowboarders.
Step 4.2 fine-tunes it on your own labeled ski frames; point
models.detector in configs/default.yaml at the new weights file to use them.

Only the model call needs Ultralytics. The filtering helpers below are plain
NumPy so they can be tested without a network.
"""

from __future__ import annotations

import numpy as np

from ..schemas import Detection, SceneClass

PERSON_CLASS = 0  # COCO class id for "person"; a fine-tuned single-class model also uses 0


def box_iou(boxes_a, boxes_b):
    """IoU (intersection over union) of every box in a with every box in b.

    boxes are N x 4 and M x 4 arrays of (left, top, right, bottom) pixels.
    Returns an N x M array: 1 = identical boxes, 0 = no overlap.
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    # Broadcasting a[:, None] against b[None] compares every pair at once.
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    # Boxes that do not overlap give a negative width or height; clip to 0.
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def non_max_suppression(boxes, scores, iou_threshold: float) -> np.ndarray:
    """Indices of the boxes to keep, highest score first.

    A detector often fires several overlapping boxes on one skier. NMS keeps
    the best-scoring box and drops any other box overlapping it by more than
    iou_threshold, then repeats with the next best remaining box. YOLO already
    does this internally; it is here so you can see how it works and reuse it.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    keep = []
    while len(order):
        best = order[0]
        keep.append(best)
        overlaps = box_iou(boxes[best], boxes[order[1:]])[0]
        order = order[1:][overlaps <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def filter_detections(boxes, scores, classes, min_score: float, min_height_px: float) -> list:
    """Keep person boxes scoring at least min_score that are big enough to be useful.

    Tiny boxes are skiers so far away that their foot position, and so their
    ground position, would be meaningless.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    classes = np.asarray(classes, dtype=np.int64)
    heights = boxes[:, 3] - boxes[:, 1]
    keep = (
        (classes == PERSON_CLASS)
        & (scores >= min_score)
        & (heights >= min_height_px)
    )
    return [Detection(box_xyxy=box, score=float(score)) for box, score in zip(boxes[keep], scores[keep])]


def remove_own_body(detections: list, mask, max_overlap: float) -> list:
    """Drop boxes that are mostly the filming skier's own hands, poles or skis.

    mask is the frame's SceneMask after mark_own_body. A box is dropped when more
    than max_overlap of its pixels are OWN_BODY.
    """
    if mask is None:
        return detections
    own = mask.labels == SceneClass.OWN_BODY
    height, width = own.shape
    kept = []
    for detection in detections:
        left, top, right, bottom = np.round(detection.box_xyxy).astype(int)
        # Clip to the image so slicing never wraps around or goes empty by accident.
        left, right = np.clip([left, right], 0, width)
        top, bottom = np.clip([top, bottom], 0, height)
        patch = own[top:bottom, left:right]
        if patch.size == 0 or patch.mean() <= max_overlap:
            kept.append(detection)
    return kept


class SkierDetector:
    def __init__(self, config: dict):
        """Load YOLO weights: a pre-trained name such as "yolo11s.pt" (downloaded on first use) or your fine-tuned file."""
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError(
                "The skier detector needs Ultralytics: pip install ultralytics "
                "(or set models.detector to an empty string to run without skiers)"
            ) from error

        self.model = YOLO(config["models"]["detector"])
        settings = config["detection"]
        # Frames are 1280 wide; YOLO's default 640 would shrink distant skiers to a few pixels.
        self.image_size = int(settings.get("image_size", 1280))
        self.iou_threshold = float(settings.get("nms_iou", 0.5))
        # Keep weak boxes too (down to tracking.low_score): the tracker uses them in its second matching round.
        self.min_score = float(config["tracking"]["low_score"])
        self.min_height_px = float(settings["min_box_height_px"])

    def predict(self, frame) -> list:
        """Return Detection objects for a Frame (before own-body removal, which needs the whole shot's masks)."""
        # Ultralytics expects BGR like OpenCV; our frames are RGB, so reverse the channel order.
        image_bgr = np.ascontiguousarray(frame.image[:, :, ::-1])
        # predict runs the network and its built-in NMS; [0] is the result for our single image.
        result = self.model.predict(
            image_bgr, imgsz=self.image_size, conf=self.min_score, iou=self.iou_threshold,
            classes=[PERSON_CLASS], verbose=False,
        )[0]
        boxes = result.boxes  # Tensors: xyxy (N x 4 pixels), conf (N scores), cls (N class ids)
        return filter_detections(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
            self.min_score, self.min_height_px,
        )
