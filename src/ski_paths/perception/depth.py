"""Estimate distance across each frame. Learning step 1.5."""

from __future__ import annotations


class DepthEstimator:
    def __init__(self, config: dict):
        """Pseudocode: load Depth Anything V2 (metric, outdoor) onto the GPU."""
        raise NotImplementedError("Step 1.5")

    def predict(self, frame):
        """Return a DepthMap for a Frame.

        Pseudocode:
            prepare the image
            run the model without tracking gradients
            resize the output back to the frame's size
            return DepthMap with scale_corrected=False

        Treat the meters as approximate until step 2.3 corrects the scale.
        """
        raise NotImplementedError("Step 1.5")
