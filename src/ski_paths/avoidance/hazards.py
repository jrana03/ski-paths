"""Find what is in the way: fixed obstacles and other skiers. Learning step 6.2."""

from __future__ import annotations


def static_hazards(grid, corridor, config: dict) -> list:
    """Return Hazards for trees, rocks and fences inside or near the corridor.

    Pseudocode:
        group neighboring obstacle cells into blobs (connected components)
        for each blob:
            distance from blob to the corridor centerline
            if distance < half_width + static_clearance_m:
                find the centerline point closest to the blob
                time_to_reach = that point's time - now
                radius = blob size + static_clearance_m
                add a Hazard(kind="static")
        return hazards
    """
    raise NotImplementedError("Step 6.2")


def skier_hazards(predictions: list, corridor, config: dict) -> list:
    """Return Hazards for other skiers who will be in the way.

    The question is not "is the skier in the corridor now?" but "will they be
    there when I get there?", so positions are compared at matching times.

    Pseudocode:
        for each prediction:
            for each corridor point and its arrival time:
                predicted mean and covariance of the skier at that time
                margin = skier_clearance_m + uncertainty_sigmas * spread of the covariance
                if distance(corridor point, mean) < half_width + margin:
                    add a Hazard(kind="skier") at that moment, radius = margin
                    stop checking this skier
        return hazards
    """
    raise NotImplementedError("Step 6.2")


def most_urgent(hazards: list, config: dict):
    """Return the hazard to act on, or None.

    Pseudocode:
        ignore hazards further away than warn_within_seconds
        return the one with the smallest time_to_reach
    """
    raise NotImplementedError("Step 6.2")
