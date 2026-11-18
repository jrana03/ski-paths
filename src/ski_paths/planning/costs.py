"""Convert skiing preferences into numbers. Learning step 3.3.

This file and configs/styles.yaml are what make the styles differ.
"""

from __future__ import annotations


def move_cost(grid, state, next_state, style_weights: dict, config: dict) -> float:
    """Return the cost of one planner move, or infinity if forbidden.

    Pseudocode:
        if the next cell is an obstacle or inside clearance: return infinity
        cost = distance travelled
        cost += away_from_fall_line weight * how far heading is from downhill
        cost += turning weight * heading change
        cost += steepness weight * slope
        cost += unseen_cell_cost if the cell was not observed
        cost += rhythm_cost(...)
        return cost

    Optional idea after step 3.7: the beginner style could add a cost from
    the terrain view's difficulty levels, so both views agree.
    """
    raise NotImplementedError("Step 3.3")


def rhythm_cost(turn_history, style_weights: dict) -> float:
    """Reward regular S-turns near the target radius.

    Pseudocode:
        if rhythm weight is zero: return 0
        compare current turn radius with target_turn_radius_m
        penalize very long stretches without changing turn direction
    """
    raise NotImplementedError("Step 3.3")
