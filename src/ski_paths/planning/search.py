"""A* path search over skiable moves. Learning step 3.4."""

from __future__ import annotations


def astar(grid, start_state, style_weights: dict, config: dict, moving_obstacles=None) -> list | None:
    """Return the lowest-cost states to the far side of the grid, or None.

    A state is (row, column, heading, time). Heading matters because skiers
    cannot turn instantly. Time matters once other skiers are moving.

    Pseudocode:
        open = priority queue containing start_state
        best_cost[start_state] = 0
        while open is not empty:
            state = open.pop_lowest(cost so far + heuristic)
            if state reached the goal rows:
                return the path traced back through parents
            for each physically allowed turn from state:
                next = apply the turn
                cost = best_cost[state] + move_cost(...)
                if moving_obstacles blocks next at its arrival time: skip
                if cost improves best_cost[next]:
                    record the cost and parent
                    add next to open
        return None
    """
    raise NotImplementedError("Step 3.4")
