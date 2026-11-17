"""Read any video and produce consistent frames. Learning step 1.1."""

from __future__ import annotations

from ..schemas import VideoInfo


def probe_video(path: str) -> VideoInfo:
    """Read basic video properties without loading frames.

    Pseudocode:
        open the video
        if it cannot be opened: raise a clear error naming the file
        read width, height, fps and frame count
        treat missing or nonsensical values as problems to handle, not trust
        return VideoInfo
    """
    raise NotImplementedError("Step 1.1")


def iter_frames(path: str, config: dict, start_frame: int = 0, end_frame: int | None = None):
    """Yield normalized Frame objects one at a time.

    Pseudocode:
        step = choose which source frames to keep to reach processing_fps
        for each decoded frame between start_frame and end_frame:
            skip it if it is not on the sampling step
            convert BGR to RGB
            resize to processing_width, preserving shape
            yield Frame with its real timestamp

    Yield frames rather than building a list: full videos will not fit in memory.
    """
    raise NotImplementedError("Step 1.1")
