"""The simple predictor your trained model must beat. Learning step 5.1.

Constant velocity: assume the skier keeps going the way they are going now.
It sounds naive, but over a few seconds it is a strong baseline, and in
published pedestrian-prediction work it beats many learned models. If the
transformer cannot beat it, the transformer is not worth its complexity.
"""

from __future__ import annotations

import numpy as np

from ..schemas import MotionPrediction


def steps_for(seconds: float, sample_hz: float) -> int:
    """Number of samples in a stretch of time, e.g. 2.0 s at 5 Hz -> 10."""
    return int(round(seconds * sample_hz))


class ConstantVelocityPredictor:
    def __init__(self, config: dict):
        settings = config["prediction"]
        self.sample_hz = float(settings["sample_hz"])
        self.future_steps = steps_for(float(settings["future_seconds"]), self.sample_hz)
        # Averaging the velocity over a few steps instead of one smooths out jitter.
        self.velocity_steps = int(settings.get("baseline_velocity_steps", 3))
        # Uncertainty: a standard deviation that starts at sigma0 and grows linearly with time.
        # The growth rate is a guess; step 5.5's coverage check tells you whether it is a good one.
        self.sigma0 = float(settings.get("baseline_sigma_m", 0.3))
        self.sigma_growth = float(settings.get("baseline_sigma_growth_mps", 0.8))

    def predict_points(self, past_xy) -> tuple:
        """Return (means F x 2, covariances F x 2 x 2) from observed positions P x 2.

        Kept separate from predict() so evaluation can call it on raw arrays.
        """
        past_xy = np.asarray(past_xy, dtype=np.float64)
        steps = min(self.velocity_steps, len(past_xy) - 1)
        if steps < 1:
            velocity = np.zeros(2)  # A single point: no motion information, predict standing still
        else:
            # Average velocity over the last `steps` samples, in meters per second.
            velocity = (past_xy[-1] - past_xy[-1 - steps]) * self.sample_hz / steps
        elapsed = np.arange(1, self.future_steps + 1) / self.sample_hz  # F future times, in seconds
        means = past_xy[-1] + elapsed[:, None] * velocity
        sigma = self.sigma0 + self.sigma_growth * elapsed
        # Isotropic (circular) uncertainty: sigma^2 times the 2 x 2 identity at each time step.
        covariances = (sigma**2)[:, None, None] * np.eye(2)
        return means, covariances

    def predict(self, trajectory) -> MotionPrediction:
        """Continue a GroundTrajectory's recent velocity for future_seconds."""
        means, covariances = self.predict_points(trajectory.xy_m)
        times = trajectory.times_s[-1] + np.arange(1, self.future_steps + 1) / self.sample_hz
        return MotionPrediction(trajectory.track_id, times, means, covariances)
