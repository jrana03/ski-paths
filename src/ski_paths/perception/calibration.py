"""Estimate gravity and lens properties from images alone. Learning step 1.6."""

from __future__ import annotations


class CameraCalibrator:
    def __init__(self, config: dict):
        """Pseudocode: load GeoCalib onto the GPU."""
        raise NotImplementedError("Step 1.6")

    def predict(self, frame) -> tuple:
        """Return (raw CameraIntrinsics, raw GravityEstimate) for a Frame.

        Pseudocode:
            run GeoCalib on the image
            convert its output to this project's camera-frame convention
            keep its uncertainty as confidence
            return both estimates
        """
        raise NotImplementedError("Step 1.6")


def combine_intrinsics(raw_intrinsics: list):
    """Produce one lens estimate for a whole shot.

    Pseudocode:
        ignore low-confidence frames
        return the median of the remaining values

    A single shot usually has one lens, so one robust estimate beats many noisy ones.
    """
    raise NotImplementedError("Step 1.6")


def smooth_gravity(raw_gravity: list) -> list:
    """Reduce frame-to-frame noise in gravity direction.

    Pseudocode:
        for each frame:
            average nearby gravity vectors, weighted by confidence
            renormalize to length 1
            reject sudden changes that physical camera motion cannot explain
        return smoothed estimates
    """
    raise NotImplementedError("Step 1.6")
