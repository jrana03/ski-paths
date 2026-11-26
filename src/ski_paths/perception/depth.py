"""Estimate distance across each frame. Learning step 1.5."""

from __future__ import annotations

from ..schemas import DepthMap


class DepthEstimator:
    def __init__(self, config: dict):
        """Load Depth Anything V2 (metric, outdoor) onto the GPU if available."""
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        name = config["models"]["depth"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForDepthEstimation.from_pretrained(name).to(self.device).eval()

    def predict(self, frame) -> DepthMap:
        """Return a DepthMap for a Frame.

        Treat the meters as approximate until step 2.3 corrects the scale.
        """
        import torch
        import torch.nn.functional as F

        height, width = frame.image.shape[:2]
        # The processor resizes and normalizes the image to the model's input size.
        inputs = self.processor(images=frame.image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            predicted = self.model(**inputs).predicted_depth  # 1 x h x w
        # The model output is smaller than the frame. predicted[:, None] adds a channel axis
        # (1 x 1 x h x w) because interpolate expects batch x channels x height x width.
        resized = F.interpolate(predicted[:, None], size=(height, width), mode="bilinear", align_corners=False)
        return DepthMap(depth_m=resized[0, 0].float().cpu().numpy(), scale_corrected=False)
