"""Training loop for the movement predictor. Learning step 5.4."""

from __future__ import annotations


def gaussian_negative_log_likelihood(means, log_variances, targets):
    """Penalize both wrong predictions and misjudged uncertainty.

    Pseudocode:
        variance = exp(log_variances)
        loss = (target - mean)^2 / variance + log_variances
        return the average loss
    """
    raise NotImplementedError("Step 5.4")


def train_model(train_data, validation_data, config: dict) -> None:
    """Train the model and save the best version.

    Pseudocode:
        confirm the model can overfit a tiny batch before anything else
        for each epoch:
            for each batch:
                predict, calculate loss, backpropagate, update weights
            calculate validation ADE and FDE, in meters
            save a checkpoint if validation improved
            stop if validation has not improved for several epochs
    """
    raise NotImplementedError("Step 5.4")
