"""Fine-tune the detector and segmenter on labeled ski images. Step 4.2."""

from __future__ import annotations


def fine_tune_detector() -> None:
    """Pseudocode:
        measure the pre-trained detector on held-out labels
        train from pre-trained weights using your labels
        measure again on the same held-out labels
        save weights only if the score improved
    """
    raise NotImplementedError("Step 4.2")


def fine_tune_segmenter() -> None:
    """Pseudocode: same before-and-after process for the SegFormer model."""
    raise NotImplementedError("Step 4.2")


if __name__ == "__main__":
    raise NotImplementedError("Step 4.2")
