"""Split edited footage into continuous shots. Learning step 1.2.

Tracking and geometry assume continuous motion, so they restart at each cut.
"""

from __future__ import annotations


def split_into_shots(path: str, config: dict) -> list:
    """Return the Shot objects in a video.

    Pseudocode:
        cuts = run PySceneDetect with detector_threshold
        if there are no cuts: return one shot covering the entire video
        convert the cuts to Shot objects
        mark shots shorter than min_shot_seconds as too short to plan on
        return shots
    """
    raise NotImplementedError("Step 1.2")
