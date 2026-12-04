"""Read any video and produce consistent frames. Learning step 1.1."""

from __future__ import annotations

import cv2

from ..schemas import Frame, VideoInfo


def open_capture(path: str):
    """Open a video with the first OpenCV backend that can actually decode it.

    OpenCV's default (FFmpeg) backend ships an AV1 decoder that rejects some
    newer AV1 files: they open, report a size and frame rate, then every read
    fails. On Windows, Media Foundation (MSMF) uses the system's AV1 decoder
    and reads them fine, so it is tried next. Returns an opened, rewound capture.
    """
    backends = [cv2.CAP_ANY] + ([cv2.CAP_MSMF] if hasattr(cv2, "CAP_MSMF") else [])
    for backend in backends:
        capture = cv2.VideoCapture(str(path), backend)
        if capture.isOpened() and capture.read()[0]:
            capture.release()
            return cv2.VideoCapture(str(path), backend)  # Reopened, so reading starts at frame 0
        capture.release()
    raise ValueError(f"No OpenCV backend can decode frames from: {path}")


def probe_video(path: str) -> VideoInfo:
    """Read basic video properties without loading frames."""
    if not cv2.VideoCapture(str(path)).isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    capture = open_capture(path)
    try:
        # These come from the container header, so they are cheap but can be wrong.
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    # Reject files OpenCV opened but could not decode properly.
    if width <= 0 or height <= 0:
        raise ValueError(f"Video has no usable frame size: {path}")
    if not (0 < fps < 1000):
        raise ValueError(f"Video has an unusable frame rate ({fps}): {path}")
    # Some files report a negative or missing count. Treat it as unknown.
    frame_count = max(frame_count, 0)
    return VideoInfo(path=str(path), width=width, height=height, fps=fps, frame_count=frame_count)


def _resize_to_width(image, width: int):
    """Resize an image to a target width, preserving its shape."""
    # Images are NumPy arrays shaped height x width x channels.
    height, current_width = image.shape[:2]
    if current_width == width:
        return image
    new_height = round(height * width / current_width)
    # INTER_AREA is best for shrinking, INTER_LINEAR for enlarging.
    interpolation = cv2.INTER_AREA if width < current_width else cv2.INTER_LINEAR
    return cv2.resize(image, (width, new_height), interpolation=interpolation)


def iter_frames(path: str, config: dict, start_frame: int = 0, end_frame: int | None = None):
    """Yield normalized RGB Frame objects one at a time.

    Frames are sampled by time to reach processing_fps. A video slower than
    processing_fps keeps every frame. end_frame is exclusive.
    """
    info = probe_video(path)
    # Never ask for more frames per second than the video actually has.
    target_fps = min(float(config["video"]["processing_fps"]), info.fps)
    width = int(config["video"]["processing_width"])
    keep_interval_s = 1.0 / target_fps

    capture = open_capture(path)
    try:
        if start_frame > 0:
            # Seeking can be imprecise with some codecs. Good enough for now.
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # index counts source frames; next_keep_time_s is the time of the next frame to keep.
        index = start_frame
        next_keep_time_s = start_frame / info.fps
        while end_frame is None or index < end_frame:
            ok, image_bgr = capture.read()
            if not ok:
                break
            time_s = index / info.fps
            # The small tolerance stops rounding errors from skipping a frame.
            if time_s + 1e-9 >= next_keep_time_s:
                # OpenCV decodes as BGR (blue, green, red); the models expect RGB.
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                image = _resize_to_width(image_rgb, width)
                yield Frame(index=index, time_s=time_s, image=image)
                next_keep_time_s += keep_interval_s
            index += 1
    finally:
        capture.release()
