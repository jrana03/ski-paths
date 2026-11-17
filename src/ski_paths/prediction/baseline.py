"""The simple predictor your trained model must beat. Learning step 5.1."""

from __future__ import annotations


class ConstantVelocityPredictor:
    def __init__(self, config: dict):
        """Pseudocode: store future_seconds, sample_hz and uncertainty growth."""
        raise NotImplementedError("Step 5.1")

    def predict(self, trajectory):
        """Return a MotionPrediction that continues the recent velocity.

        Pseudocode:
            velocity = average velocity over the latest observations
            for each future time:
                mean = latest position + velocity * elapsed time
                covariance = uncertainty that grows with elapsed time
            return MotionPrediction
        """
        raise NotImplementedError("Step 5.1")
