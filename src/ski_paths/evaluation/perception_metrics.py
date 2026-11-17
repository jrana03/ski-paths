"""Metrics for detection and tracking. Learning steps 4.2 and 4.3."""

from __future__ import annotations


def detection_map(predictions, labels) -> float:
    """Pseudocode: compute mAP on labeled clips, using a standard library."""
    raise NotImplementedError("Step 4.2")


def tracking_idf1(tracks, labels) -> float:
    """Pseudocode: compute IDF1 on labeled clips, using a standard library."""
    raise NotImplementedError("Step 4.3")
