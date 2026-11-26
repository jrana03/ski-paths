"""Split edited footage into continuous shots. Learning step 1.2.

Tracking and geometry assume continuous motion, so they restart at each cut.
"""

from __future__ import annotations

from scenedetect import ContentDetector, detect

from ..schemas import Shot
from .video import probe_video


def split_into_shots(path: str, config: dict) -> list[Shot]:
    """Return the Shot objects in a video, covering every frame in order."""
    info = probe_video(path)
    threshold = float(config["shots"]["detector_threshold"])
    min_shot_seconds = float(config["shots"]["min_shot_seconds"])

    # ContentDetector flags a cut when the colour/brightness change between
    # consecutive frames exceeds the threshold. Returns (start, end) timecode pairs.
    scenes = detect(str(path), ContentDetector(threshold=threshold))

    if not scenes:
        # No cuts were found, so the whole video is one shot.
        # end_frame is exclusive, so the last frame index is frame_count - 1
        # and the end of the range is frame_count itself.
        frame_ranges = [(0, info.frame_count)]
    else:
        # PySceneDetect scene ends are exclusive, matching Shot.end_frame.
        frame_ranges = [(start.frame_num, end.frame_num) for start, end in scenes]

    shots = []
    for shot_id, (start_frame, end_frame) in enumerate(frame_ranges):
        # Shots shorter than min_shot_seconds are kept for coverage but marked unusable.
        duration_s = (end_frame - start_frame) / info.fps
        shots.append(
            Shot(
                shot_id=shot_id,
                start_frame=start_frame,
                end_frame=end_frame,
                usable=duration_s >= min_shot_seconds,
            )
        )
    return shots
