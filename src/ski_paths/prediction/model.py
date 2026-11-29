"""A small transformer for skier movement prediction. Learning steps 5.3 and 5.5.

Shapes used below (B = batch size, P = past steps, F = future steps, D = model width):
    input  past features   B x P x 4   (x, y, dx, dy in the normalized frame)
    output means           B x F x 2   (future positions, normalized frame, meters)
           log variances   B x F x 2   (log of the uncertainty in x and in y)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..schemas import MotionPrediction
from .baseline import steps_for
from .dataset import denormalize_covariances, denormalize_points, normalize_window, window_features

# Predicted log variance is clamped to this range: variance from about 0.0025 m^2 (5 cm spread)
# to about 400 m^2 (20 m spread). Without it, one bad batch can push it toward infinity and the loss to NaN.
LOG_VARIANCE_RANGE = (-6.0, 6.0)


class SinusoidalPositionEncoding(nn.Module):
    """Adds "which time step is this" to each feature vector.

    Attention by itself treats its input as an unordered set: shuffle the time
    steps and every output just shuffles with them. Adding a different pattern
    of sines and cosines to each step lets the model tell them apart and learn
    things like "the latest steps matter most". This is the encoding from the
    original transformer paper ("Attention Is All You Need", 2017).
    """

    def __init__(self, width: int, max_steps: int = 64):
        super().__init__()
        position = torch.arange(max_steps).unsqueeze(1)  # max_steps x 1
        # Frequencies spread geometrically, from one cycle per ~6 steps to one per ~10000.
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        table = torch.zeros(max_steps, width)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        # A buffer moves with .to(device) and is saved with the model, but is not trained.
        self.register_buffer("table", table)

    def forward(self, features):
        return features + self.table[: features.shape[1]]


class TrajectoryTransformer(nn.Module):
    """Past positions -> future positions with uncertainty.

    Residual on the baseline: the network does not predict the future from
    scratch. It predicts a correction to the constant-velocity guess (step 5.1).
    At the start of training the correction is near zero, so the model starts
    as good as the baseline and only has to learn where skiers deviate from a
    straight line (turns, slowing down). With a few hundred examples this
    matters far more than model size.
    """

    def __init__(self, config: dict):
        super().__init__()
        settings = config["prediction"]
        model = settings.get("model", {})
        sample_hz = float(settings["sample_hz"])
        self.past_steps = steps_for(float(settings["observed_seconds"]), sample_hz)
        self.future_steps = steps_for(float(settings["future_seconds"]), sample_hz)
        self.velocity_steps = int(settings.get("baseline_velocity_steps", 3))
        width = int(model.get("width", 32))

        # 1. Embedding: a linear layer lifts each 4-number step into a D-number feature vector.
        self.embed = nn.Linear(4, width)
        # 2. Time-order information.
        self.position = SinusoidalPositionEncoding(width, max_steps=max(64, self.past_steps))
        # 3. Encoder: each layer lets every time step look at (attend to) every other one.
        #    Small on purpose: 2 layers, 4 heads, width 32 is about 20k weights,
        #    already a lot for a few hundred training windows.
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=int(model.get("heads", 4)), dim_feedforward=2 * width,
            dropout=float(model.get("dropout", 0.1)), batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(model.get("layers", 2)))
        # 4. Head: from one summary vector to F x (2 mean corrections + 2 log variances).
        self.head = nn.Linear(width, self.future_steps * 4)
        # Start with zero corrections and a moderate spread, so training begins at the baseline.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def constant_velocity(self, past):
        """The baseline's guess in the normalized frame, B x F x 2, computed from the input positions."""
        positions = past[:, :, :2]
        k = min(self.velocity_steps, positions.shape[1] - 1)
        velocity = (positions[:, -1] - positions[:, -1 - k]) / k  # meters per step, B x 2
        steps = torch.arange(1, self.future_steps + 1, device=past.device, dtype=past.dtype)
        return positions[:, -1:, :] + steps[None, :, None] * velocity[:, None, :]

    def forward(self, past):
        """Return (means B x F x 2, log_variances B x F x 2) for past features B x P x 4."""
        features = self.position(self.embed(past))
        encoded = self.encoder(features)
        # Summary: the encoded latest step. Through attention it has already seen every earlier step.
        summary = encoded[:, -1]
        out = self.head(summary).view(-1, self.future_steps, 4)
        means = self.constant_velocity(past) + out[..., :2]
        log_variances = out[..., 2:].clamp(*LOG_VARIANCE_RANGE)
        return means, log_variances


class LearnedPredictor:
    """Offers the same predict() interface as ConstantVelocityPredictor, so the pipeline can swap them."""

    def __init__(self, config: dict, checkpoint_path=None, device: str | None = None):
        path = Path(checkpoint_path or config["models"]["predictor_checkpoint"])
        # weights_only=True refuses to run arbitrary code stored in a checkpoint file.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        # Build the model from the settings it was trained with, not the current config,
        # so changing the config later cannot silently load mismatched weights.
        self.model = TrajectoryTransformer({"prediction": checkpoint["prediction_config"]})
        self.model.load_state_dict(checkpoint["state_dict"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()  # eval() turns dropout off
        self.sample_hz = float(checkpoint["prediction_config"]["sample_hz"])
        self.past_steps = self.model.past_steps
        self.future_steps = self.model.future_steps

    @torch.no_grad()  # No gradients needed when only predicting: faster, less memory
    def predict_points(self, past_xy) -> tuple:
        """Return (means F x 2, covariances F x 2 x 2) in ground meters from the last P observed positions."""
        past_xy = np.asarray(past_xy, dtype=np.float64)[-self.past_steps:]
        past_n, _, transform = normalize_window(past_xy)
        features = torch.tensor(window_features(past_n)[None], dtype=torch.float32, device=self.device)
        means, log_variances = self.model(features)
        means = means[0].cpu().numpy().astype(np.float64)
        variances = np.exp(log_variances[0].cpu().numpy().astype(np.float64))
        # The model predicts independent x and y spreads (a diagonal covariance) in the normalized frame.
        covariances = np.zeros((self.future_steps, 2, 2))
        covariances[:, 0, 0], covariances[:, 1, 1] = variances[:, 0], variances[:, 1]
        return denormalize_points(means, transform), denormalize_covariances(covariances, transform)

    def predict(self, trajectory) -> MotionPrediction:
        """Normalize the latest past, run the model, undo the transform."""
        if len(trajectory.xy_m) < self.past_steps:
            raise ValueError(f"Need {self.past_steps} observed points, got {len(trajectory.xy_m)}")
        means, covariances = self.predict_points(trajectory.xy_m)
        times = trajectory.times_s[-1] + np.arange(1, self.future_steps + 1) / self.sample_hz
        return MotionPrediction(trajectory.track_id, times, means, covariances)
