"""Metrics for movement prediction. Learning steps 5.1 and 5.5.

All functions take NumPy arrays in meters. Shapes:
    one prediction:     T x 2        (T future time steps, x and y)
    a batch of them:    N x T x 2
Both work, because the distance is taken over the last axis.
"""

from __future__ import annotations

import numpy as np


def _distances(predicted, actual) -> np.ndarray:
    """Straight-line distance between matching predicted and true points, in meters."""
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError(f"Shapes differ: predicted {predicted.shape}, actual {actual.shape}")
    return np.linalg.norm(predicted - actual, axis=-1)


def average_displacement_error(predicted, actual) -> float:
    """ADE (average displacement error): mean distance over every future time step.

    Answers "on average, how far off is the predicted route?"
    """
    return float(_distances(predicted, actual).mean())


def final_displacement_error(predicted, actual) -> float:
    """FDE (final displacement error): mean distance at the last future time step only.

    Answers "how far off is the predicted end point?" It grows faster than ADE,
    because small errors in direction add up the further ahead you predict.
    """
    return float(_distances(predicted, actual)[..., -1].mean())


def uncertainty_coverage(means, covariances, actual, level: float) -> float:
    """Fraction of true points inside the predicted level-probability ellipse.

    Calibration check: for a well-calibrated 90% ellipse, about 0.90 of the
    true points should land inside. Much lower = overconfident (ellipses too
    small), much higher = underconfident (ellipses too big to be useful).

    How "inside" is tested: the Mahalanobis distance squared,
        d^2 = (actual - mean)^T  covariance^-1  (actual - mean),
    measures distance in units of the predicted spread. For a 2D Gaussian,
    d^2 follows a chi-squared distribution with 2 degrees of freedom, whose
    quantile has a simple closed form: -2 ln(1 - level). So a point is inside
    the level ellipse when d^2 <= -2 ln(1 - level).
    """
    means = np.asarray(means, dtype=np.float64).reshape(-1, 2)
    actual = np.asarray(actual, dtype=np.float64).reshape(-1, 2)
    covariances = np.asarray(covariances, dtype=np.float64).reshape(-1, 2, 2)
    offsets = actual - means
    # solve(C, o) = C^-1 o without forming the inverse; [..., None] makes each offset a column vector.
    whitened = np.linalg.solve(covariances, offsets[..., None])[..., 0]
    squared = np.einsum("ni,ni->n", offsets, whitened)
    threshold = -2.0 * np.log(1.0 - level)
    return float((squared <= threshold).mean())


def heading_change_degrees(past, future) -> np.ndarray:
    """How much each example turns: angle between the last past step and the overall future direction.

    Used to split results by situation (step 5.5): a model can beat the
    baseline overall yet lose on straight running, or the reverse.
    past: N x P x 2, future: N x F x 2 (any coordinate frame, the angle is the same).
    """
    past = np.asarray(past, dtype=np.float64)
    future = np.asarray(future, dtype=np.float64)
    before = past[:, -1] - past[:, -2]
    after = future[:, -1] - past[:, -1]
    angle = np.arctan2(after[:, 1], after[:, 0]) - np.arctan2(before[:, 1], before[:, 0])
    # Wrap to -180..180 so that +350 degrees counts as a 10 degree turn.
    return np.abs(np.degrees((angle + np.pi) % (2 * np.pi) - np.pi))
