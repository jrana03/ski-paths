"""Metrics for movement prediction. Learning step 5.1."""

from __future__ import annotations


def average_displacement_error(predicted, actual) -> float:
    """Pseudocode: return mean distance across all future time steps."""
    raise NotImplementedError("Step 5.1")


def final_displacement_error(predicted, actual) -> float:
    """Pseudocode: return mean distance at the last future time step."""
    raise NotImplementedError("Step 5.1")


def uncertainty_coverage(means, covariances, actual, level: float) -> float:
    """Measure whether stated uncertainty matches reality.

    Pseudocode:
        for each predicted point:
            check if the true point is inside the level-probability ellipse
        return the fraction inside

    For a well-calibrated 90% ellipse, the answer should be close to 0.90.
    """
    raise NotImplementedError("Step 5.5")
