"""Decide which way to go around a hazard and shape the arrow. Learning steps 6.3 and 6.4.

"Left" and "right" are as seen by the filming skier looking along the
corridor. In the ground frame (z up), right of direction d is (d_y, -d_x),
the same convention as terrain/grid.py.
"""

from __future__ import annotations

import numpy as np

from ..schemas import DetourArrow, DifficultyLevel
from ..terrain.grid import cells_at, right_of
from .corridor import corridor_direction
from .hazards import prediction_at

SIDES = {"left": -1.0, "right": 1.0}  # Sign along the corridor's right-hand direction
SAMPLE_STEP_M = 0.5  # Spacing of the points checked beside a hazard
UNSEEN_LIMIT = 0.5  # A strip column more than half unseen is treated as blocked
ARROW_POINTS = 40  # Every arrow has the same number of points, so two arrows can be blended
# How much each difficulty level costs a side, in "meters of free width". Red snow
# beside a tree should lose to green snow on the other side even if both are open.
DIFFICULTY_COST_M = {DifficultyLevel.YELLOW: 0.25, DifficultyLevel.ORANGE: 1.0, DifficultyLevel.RED: 2.0}


def _frame(hazard, corridor):
    """Return (start, forward d, right r, along, lateral) for a hazard relative to the corridor."""
    start = corridor.centerline_xy_m[0]
    d = corridor_direction(corridor)
    r = right_of(d)
    offset = hazard.xy_m - start
    return start, d, r, float(offset @ d), float(offset @ r)


def side_scores(hazard, corridor, grid, difficulty, predictions: list, config: dict) -> dict:
    """Return {"left": score or None, "right": score or None}; None means that side is blocked.

    For each side, march outward from the hazard's edge in columns 0.5 m apart.
    Each column runs along the corridor across the hazard's length. A column is
    blocked if it holds an obstacle cell, another skier's predicted position,
    or is mostly unseen. Free width = distance marched before the first blocked
    column. A side needs detour_width_m of free width to be safe.

    Score = free width - difficulty cost of the strip
          + a bonus for passing behind a moving skier (see below).
    """
    settings = config["avoidance"]
    need = float(settings["detour_width_m"])
    skier_room = float(settings["skier_clearance_m"])
    _, d, r, _, _ = _frame(hazard, corridor)
    pass_time = corridor.times_s[0] + hazard.time_to_reach_s

    # Other skiers where they will be when we pass (the hazard itself excluded).
    others = []
    for prediction in predictions:
        if hazard.kind == "skier" and prediction.track_id == hazard.track_id:
            continue
        state = prediction_at(prediction, pass_time)
        if state is not None:
            others.append(state[0])
    others = np.array(others).reshape(-1, 2)

    along = np.arange(-hazard.radius_m, hazard.radius_m + 1e-9, SAMPLE_STEP_M)
    outward = np.arange(0.0, need + 1e-9, SAMPLE_STEP_M)
    scores = {}
    for side, sign in SIDES.items():
        free, costs = 0.0, []
        for step in outward:
            # One column of points beside the hazard, at this distance out from its edge.
            column = hazard.xy_m + sign * r * (hazard.radius_m + step) + along[:, None] * d
            rows, cols, inside = cells_at(grid, column)
            seen = np.zeros(len(column), bool)
            seen[inside] = grid.observed[rows[inside], cols[inside]]
            obstacle = np.zeros(len(column), bool)
            obstacle[inside] = grid.static_obstacle[rows[inside], cols[inside]]
            crowded = (len(others) > 0 and
                       (np.linalg.norm(column[:, None] - others[None], axis=2) < skier_room).any())
            if obstacle.any() or crowded or (~seen).mean() > UNSEEN_LIMIT:
                break
            free = step + SAMPLE_STEP_M
            if difficulty is not None:
                levels = difficulty.levels[rows[inside], cols[inside]]
                costs.extend(DIFFICULTY_COST_M.get(DifficultyLevel(int(v)), 0.0) for v in levels)
        if free < need or not arrow_is_clear(detour_arrow(hazard, side, corridor, config), grid):
            # Too narrow beside the hazard, or the arrow's way in or out crosses another obstacle.
            scores[side] = None
        else:
            scores[side] = free - (float(np.mean(costs)) if costs else 0.0)

    # Passing behind a moving skier: go round the side they are moving away from,
    # so that if they keep going they move further from you, not into you.
    behind = behind_side(hazard, predictions, corridor)
    if behind and scores[behind] is not None:
        scores[behind] += need
    return scores


def arrow_is_clear(arrow, grid) -> bool:
    """Whether no point of the arrow lands on a mapped obstacle cell.

    The strip check above only looks beside the hazard. The arrow also has a
    way in and a way out, and in a narrow gully those can cut across rock.
    Found by the evaluation (step 7.3): arrows passed 0 m from obstacles.
    """
    rows, cols, inside = cells_at(grid, arrow.xy_m)
    return not grid.static_obstacle[rows[inside], cols[inside]].any()


def behind_side(hazard, predictions: list, corridor) -> str | None:
    """For a skier hazard, the side behind them ("left" if they move right), else None."""
    if hazard.kind != "skier":
        return None
    for prediction in predictions:
        if prediction.track_id != hazard.track_id or len(prediction.mean_xy_m) < 2:
            continue
        pass_time = corridor.times_s[0] + hazard.time_to_reach_s
        k = int(np.clip(np.searchsorted(prediction.times_s, pass_time), 1, len(prediction.times_s) - 1))
        velocity = prediction.mean_xy_m[k] - prediction.mean_xy_m[k - 1]
        lateral = velocity @ right_of(corridor_direction(corridor))
        if abs(lateral) < 1e-6:
            return None
        return "left" if lateral > 0 else "right"
    return None


def choose_side(hazard, corridor, grid, difficulty, predictions: list, config: dict) -> str | None:
    """Return "left" or "right" to pass the hazard on, or None if neither is safe."""
    return best_side(side_scores(hazard, corridor, grid, difficulty, predictions, config))


def best_side(scores: dict) -> str | None:
    """The open side with the higher score (ties go right, arbitrarily), or None if both are blocked."""
    open_sides = {side: score for side, score in scores.items() if score is not None}
    return max(open_sides, key=lambda side: (open_sides[side], side == "right")) if open_sides else None


def _smoothstep(t):
    """0 at t <= 0, 1 at t >= 1, an S-curve with zero slope at both ends in between."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def detour_arrow(hazard, side: str, corridor, config: dict) -> DetourArrow:
    """Return a DetourArrow: a smooth ground-frame curve around the hazard and back.

    Built in corridor coordinates (a = distance along, b = distance to the right),
    then turned back into ground xy:
        - from the skier, ease out sideways to the apex offset,
        - hold that offset alongside the hazard (radius + detour_margin_m outside it),
        - ease back onto the corridor beyond it.
    The easing uses smoothstep, whose slope is zero at both ends, so the curve
    has no corners (a lightweight alternative to fitting a spline).
    """
    margin = float(config["avoidance"]["detour_margin_m"])
    start, d, r, along, lateral = _frame(hazard, corridor)
    sign = SIDES[side]
    along = max(along, 1.0)
    # The apex offset clears the hazard's edge on the chosen side, wherever the hazard sits.
    apex = lateral + sign * (hazard.radius_m + margin)
    if sign * apex < 0:
        apex = 0.0  # The hazard is already well off to the other side: the corridor itself is clear
    enter = float(np.clip(along - hazard.radius_m, 0.4 * along, 0.8 * along))
    leave = along + hazard.radius_m
    end = leave + max(hazard.radius_m, 3.0)

    a = np.linspace(0.0, end, ARROW_POINTS)
    b = apex * (_smoothstep(a / enter) - _smoothstep((a - leave) / (end - leave)))
    xy = start + a[:, None] * d + b[:, None] * r
    times = corridor.times_s[0] + a / max(corridor.speed_ms, 1e-6)
    return DetourArrow(side=side, xy_m=xy, hazard=hazard, times_s=times)


def same_hazard(a, b, distance_m: float = 3.0) -> bool:
    """Whether two hazards from successive updates are the same thing.

    Skiers keep their track ID. Static hazards are recomputed from each frame's
    grid, so they match if their centers are within distance_m.
    """
    if a is None or b is None or a.kind != b.kind:
        return False
    if a.kind == "skier":
        return a.track_id == b.track_id
    return float(np.linalg.norm(a.xy_m - b.xy_m)) < distance_m


class DetourStabilizer:
    """Stop the arrow flipping between left and right. Step 6.4.

    Hysteresis: once a side is shown, the other side must stay the better
    choice for side_hold_seconds before the arrow switches. One noisy frame
    cannot flip it. Two exceptions switch at once: a new hazard, and the shown
    side becoming blocked (a steady arrow into a tree is worse than a flip).

    The arrow's points are also blended toward the newest shape with a time
    constant of arrow_smoothing_seconds, so it glides instead of jumping.
    """

    def __init__(self, config: dict):
        self.config = config
        settings = config["avoidance"]
        self.hold = float(settings["side_hold_seconds"])
        self.smoothing = float(settings["arrow_smoothing_seconds"])
        self._reset()

    def _reset(self):
        """Forget the shown hazard, side and arrow."""
        self.hazard = None  # The hazard currently being shown
        self.side = None  # The side currently shown
        self.pending_side, self.pending_since = None, None
        self.previous_arrow, self.previous_time = None, None

    def update(self, hazard, scores: dict, corridor, time_s: float):
        """Return the DetourArrow to show at time_s (None: no hazard, or both sides blocked)."""
        if hazard is None:
            self._reset()  # Nothing in the way: forget everything
            return None
        preferred = best_side(scores)

        if not same_hazard(hazard, self.hazard) or self.side is None or scores.get(self.side) is None:
            # New hazard, nothing shown yet, or the shown side is now blocked: take the best side now.
            self.side, self.pending_side, self.previous_arrow = preferred, None, None
        elif preferred != self.side:
            if preferred != self.pending_side:
                self.pending_side, self.pending_since = preferred, time_s  # Start the hold timer
            elif time_s - self.pending_since >= self.hold - 1e-9:
                self.side, self.pending_side, self.previous_arrow = preferred, None, None
        else:
            self.pending_side = None  # The shown side is preferred again: cancel any pending switch
        self.hazard = hazard

        if self.side is None:
            self.previous_arrow = None
            return None
        arrow = detour_arrow(hazard, self.side, corridor, self.config)
        if self.previous_arrow is not None and self.smoothing > 0:
            # Exponential smoothing: move a share of the way toward the new shape,
            # larger when more time has passed.
            share = 1.0 - np.exp(-(time_s - self.previous_time) / self.smoothing)
            arrow.xy_m = self.previous_arrow.xy_m + share * (arrow.xy_m - self.previous_arrow.xy_m)
        self.previous_arrow, self.previous_time = arrow, time_s
        return arrow
