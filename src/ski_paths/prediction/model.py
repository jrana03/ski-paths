"""A small transformer for skier movement prediction. Learning step 5.3."""

from __future__ import annotations


class TrajectoryTransformer:
    """Pseudocode: make this a torch.nn.Module.

    Layers:
        linear embedding: position and velocity -> feature vector
        position encoding: tells the model the order of time steps
        transformer encoder: a small stack, because the dataset will be small
        output head: for each future step, predict mean offset and uncertainty
    """

    def __init__(self, config: dict):
        raise NotImplementedError("Step 5.3")

    def forward(self, past):
        """Return predicted future means and uncertainty parameters.

        Pseudocode:
            features = embed past positions and velocities
            features = add time-order information
            encoded = transformer encoder(features)
            summary = final encoded step
            means, log_variances = output head(summary)
            return means, log_variances
        """
        raise NotImplementedError("Step 5.3")


class LearnedPredictor:
    """Offer the same predict() interface as ConstantVelocityPredictor."""

    def __init__(self, config: dict):
        """Pseudocode: load the trained checkpoint in evaluation mode."""
        raise NotImplementedError("Step 5.5")

    def predict(self, trajectory):
        """Pseudocode: normalize, run model, undo transform, return prediction."""
        raise NotImplementedError("Step 5.5")
