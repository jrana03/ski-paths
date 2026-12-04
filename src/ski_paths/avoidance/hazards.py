"""Find what is in the way: fixed obstacles and other skiers. Learning step 6.2."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label

from ..schemas import Hazard
from ..terrain.grid import cell_centers


def static_hazards(grid, corridor, config: dict) -> list:
    """Return Hazards for trees, rocks and fences inside or near the corridor.

    1. Connected components: neighboring obstacle cells are grouped into blobs
       (scipy's label gives every blob its own number), so one tree is one
       hazard rather than twenty cells.
    2. A blob is a hazard if any of its cells comes within
       half_width + static_clearance_m of the centerline.
    3. The hazard is the part of the blob near the corridor: the cells within
       detour_width_m of the closest cell. Without this, a long line of trees
       beside the run would become one huge circle covering the whole slope.
       Its radius is that part's size plus static_clearance_m.
    """
    settings = config["avoidance"]
    clearance = float(settings["static_clearance_m"])
    near = float(settings["detour_width_m"])
    reach = corridor.half_width_m + clearance

    blobs, count = label(grid.static_obstacle)  # Same number = same blob; 0 = no obstacle
    centers = cell_centers(grid)
    line = corridor.centerline_xy_m
    hazards = []
    for blob in range(1, count + 1):
        cells = centers[blobs == blob]  # k x 2 ground points
        # Distance from every blob cell to every centerline point: k x N.
        distances = np.linalg.norm(cells[:, None, :] - line[None, :, :], axis=2)
        cell, point = np.unravel_index(np.argmin(distances), distances.shape)
        if distances[cell, point] >= reach:
            continue
        nearby = cells[np.linalg.norm(cells - cells[cell], axis=1) <= near]
        center = nearby.mean(axis=0)
        size = np.linalg.norm(nearby - center, axis=1).max() + grid.cell_size_m / 2
        hazards.append(Hazard(
            kind="static",
            xy_m=center,
            radius_m=float(size + clearance),
            time_to_reach_s=float(corridor.times_s[point] - corridor.times_s[0]),
        ))
    return hazards


def prediction_at(prediction, time_s: float):
    """Return (mean 2, covariance 2 x 2) of a MotionPrediction at time_s, or None past its end.

    Linear interpolation between the predicted steps. Times slightly before the
    first step (the corridor starts now; predictions start one sample after the
    last observation) use the first step.
    """
    times = prediction.times_s
    if time_s > times[-1] + 1e-6:
        return None  # Beyond the prediction horizon: unknown, so not claimed either way
    t = min(max(time_s, times[0]), times[-1])
    k = int(np.searchsorted(times, t))
    if k == 0:
        return prediction.mean_xy_m[0], prediction.covariance_xy[0]
    w = (t - times[k - 1]) / (times[k] - times[k - 1])
    mean = (1 - w) * prediction.mean_xy_m[k - 1] + w * prediction.mean_xy_m[k]
    covariance = (1 - w) * prediction.covariance_xy[k - 1] + w * prediction.covariance_xy[k]
    return mean, covariance


def uncertainty_spread(covariance) -> float:
    """Standard deviation along the covariance's longest axis, in meters (worst direction)."""
    return float(np.sqrt(max(np.linalg.eigvalsh(covariance).max(), 0.0)))


def skier_hazards(predictions: list, corridor, config: dict) -> list:
    """Return Hazards for other skiers who will be in the way.

    The question is not "is the skier in the corridor now?" but "will they be
    there when I get there?", so positions are compared at matching times:
    corridor point k is reached at times_s[k], and the other skier's predicted
    position at that same time is looked up.

    Safety margin under uncertainty: skier_clearance_m plus uncertainty_sigmas
    standard deviations of the prediction. A vague prediction is given a wide
    berth; a confident one a narrower one.

    The widening is capped at max_uncertainty_m. With the current predictor
    (step 5.5), 3 s ahead the spread can reach 20 m, and an uncapped margin
    makes every skier a 40 m circle that blocks the whole slope: "slow down"
    on every frame, which is useless. Past the cap the prediction says little
    beyond "somewhere around here", so the mean plus a fixed margin is used.
    """
    settings = config["avoidance"]
    base = float(settings["skier_clearance_m"])
    sigmas = float(settings["uncertainty_sigmas"])
    cap = float(settings.get("max_uncertainty_m", np.inf))
    hazards = []
    for prediction in predictions:
        for point, time_s in zip(corridor.centerline_xy_m, corridor.times_s):
            state = prediction_at(prediction, time_s)
            if state is None:
                break  # Past the prediction horizon for every later point too
            mean, covariance = state
            margin = base + min(sigmas * uncertainty_spread(covariance), cap)
            if np.linalg.norm(point - mean) < corridor.half_width_m + margin:
                hazards.append(Hazard(
                    kind="skier", xy_m=np.asarray(mean, dtype=np.float64), radius_m=float(margin),
                    time_to_reach_s=float(time_s - corridor.times_s[0]), track_id=prediction.track_id,
                ))
                break  # The first (earliest) conflict with this skier is the one that matters
    return hazards


def most_urgent(hazards: list, config: dict):
    """Return the hazard to act on (the soonest within warn_within_seconds), or None."""
    horizon = float(config["avoidance"]["warn_within_seconds"])
    soon = [h for h in hazards if h.time_to_reach_s <= horizon]
    return min(soon, key=lambda h: h.time_to_reach_s) if soon else None
