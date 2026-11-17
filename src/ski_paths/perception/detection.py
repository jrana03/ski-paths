"""Find other skiers and snowboarders. Learning steps 4.1 and 4.2."""

from __future__ import annotations


class SkierDetector:
    def __init__(self, config: dict):
        """Pseudocode: load YOLO weights, pre-trained or fine-tuned."""
        raise NotImplementedError("Step 4.1")

    def predict(self, frame) -> list:
        """Return Detection objects for a Frame.

        Pseudocode:
            run YOLO on the image
            keep the person-like class above a score threshold
            remove boxes that overlap the filming skier's own body
            return Detection objects
        """
        raise NotImplementedError("Step 4.1")
