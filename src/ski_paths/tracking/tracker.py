"""Keep each skier's identity across frames. Learning step 4.3."""

from __future__ import annotations


class SkierTracker:
    def __init__(self, config: dict):
        """Pseudocode: configure BoT-SORT with camera motion compensation."""
        raise NotImplementedError("Step 4.3")

    def track_shot(self, frames: list, detections_per_frame: list) -> list:
        """Return a Track for each distinct skier.

        Pseudocode:
            for each frame:
                predict where existing tracks moved
                match detections to tracks by overlap and appearance
                update matched tracks
                start tentative tracks for unmatched detections
                retire tracks missing for too long
            remove tracks shorter than min_track_seconds
        """
        raise NotImplementedError("Step 4.3")
