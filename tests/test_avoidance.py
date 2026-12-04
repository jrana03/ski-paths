"""Go-around arrow tests on synthetic grids and predictions. No video is needed. Milestone 6.

The filming skier stands at the ground-frame origin heading +y (downhill), so
+x is their right and -x their left.
"""

from pathlib import Path

import numpy as np
import yaml

from ski_paths.avoidance.corridor import build_corridor, estimate_own_motion
from ski_paths.avoidance.detour import DetourStabilizer, choose_side, detour_arrow, side_scores
from ski_paths.avoidance.hazards import most_urgent, skier_hazards, static_hazards
from ski_paths.schemas import (
    CameraIntrinsics, CameraPose, GeometryFrame, GroundPlane, Hazard, MotionPrediction, TerrainGrid,
)
from ski_paths.terrain.grid import cells_at

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text())


def open_grid(length_m=40.0, width_m=30.0, step=0.5):
    """An all-snow grid ahead of a skier at the origin, facing +y."""
    rows, cols = int(length_m / step), int(width_m / step)
    forward = np.array([0.0, 1.0])
    origin = 0.5 * step * forward - (cols - 1) / 2 * step * np.array([1.0, 0.0])
    return TerrainGrid(origin, forward, step, np.zeros((rows, cols), bool), np.ones((rows, cols), bool),
                       np.full((rows, cols), np.inf), 0.2, forward)


def add_obstacle(grid, x_range, y_range):
    """Mark every cell inside the ground-frame box x_range x y_range as an obstacle."""
    xs = np.arange(x_range[0], x_range[1] + 1e-9, grid.cell_size_m / 2)
    ys = np.arange(y_range[0], y_range[1] + 1e-9, grid.cell_size_m / 2)
    points = np.array([(x, y) for x in xs for y in ys])
    rows, cols, inside = cells_at(grid, points)
    grid.static_obstacle[rows[inside], cols[inside]] = True
    return grid


def straight_corridor(speed=10.0):
    return build_corridor(np.zeros(2), np.array([0.0, speed]), 0.0, CONFIG)


def crossing_skier(track_id=7, cross_time=2.0, y=20.0, speed=5.0, sigma=0.3):
    """A skier moving left to right (+x) along y, passing x = 0 at cross_time."""
    times = np.arange(0.2, 3.01, 0.2)
    mean = np.stack([speed * (times - cross_time), np.full_like(times, y)], axis=1)
    covariance = np.broadcast_to(np.eye(2) * sigma**2, (len(times), 2, 2)).copy()
    return MotionPrediction(track_id, times, mean, covariance)


# ----- 6.1 Corridor -------------------------------------------------------------------


def test_corridor_follows_heading_and_speed():
    corridor = straight_corridor(10.0)
    assert np.allclose(corridor.centerline_xy_m[-1], [0.0, 30.0])
    assert np.isclose(corridor.times_s[-1], 3.0)
    assert np.allclose(corridor.centerline_xy_m[:, 0], 0.0)


def geometry_at(x, y, quality=1.0):
    """A level camera at (x, y), 1.5 m up, looking along +y, on a slope falling toward +y."""
    plane = GroundPlane(np.array([0.0, -1.0, 0.0]), 1.5, np.array([0.0, 0.0, 1.0]), 0.2, 1.0)
    pose = CameraPose(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), np.array([x, y, 1.5]), quality)
    return GeometryFrame(0, CameraIntrinsics(300, 300, 160, 120), plane, pose, 1.0)


def test_still_skier_assumes_the_camera_heading():
    times = np.arange(10) / 15
    geometry = [geometry_at(0.0, 0.0) for _ in times]
    position, velocity, measured = estimate_own_motion(geometry, times, 9, CONFIG)
    assert not measured
    corridor = build_corridor(position, velocity, times[9], CONFIG)
    settings = CONFIG["avoidance"]
    reach = max(settings["assumed_speed_ms"] * settings["lookahead_seconds"], settings["min_lookahead_m"])
    assert np.allclose(corridor.centerline_xy_m[-1], [0.0, reach])
    assert np.isclose(corridor.speed_ms, settings["assumed_speed_ms"])


def test_moving_skier_velocity_is_a_line_fit():
    times = np.arange(10) / 15
    rng = np.random.default_rng(0)
    geometry = [geometry_at(2.0 * t + rng.normal(0, 0.02), 8.0 * t) for t in times]
    _, velocity, measured = estimate_own_motion(geometry, times, 9, CONFIG)
    assert measured and np.allclose(velocity, [2.0, 8.0], atol=0.5)


# ----- 6.2 Hazards --------------------------------------------------------------------


def test_tree_in_corridor_is_a_hazard():
    grid = add_obstacle(open_grid(), (-0.5, 0.5), (14.5, 15.5))
    hazards = static_hazards(grid, straight_corridor(), CONFIG)
    assert len(hazards) == 1 and hazards[0].kind == "static"
    assert np.isclose(hazards[0].time_to_reach_s, 1.45, atol=0.1)  # ~14.5 m at 10 m/s


def test_tree_beside_corridor_is_not_a_hazard():
    grid = add_obstacle(open_grid(), (7.5, 8.5), (14.5, 15.5))
    assert static_hazards(grid, straight_corridor(), CONFIG) == []


def test_skier_crossing_later_is_a_hazard_only_if_timing_matches():
    corridor = straight_corridor()  # Reaches y = 20 at t = 2 s
    on_time = skier_hazards([crossing_skier(cross_time=2.0)], corridor, CONFIG)
    assert len(on_time) == 1 and on_time[0].track_id == 7
    # This skier crossed y = 20 at t = 0.3 s; at t = 2 s they are 8.5 m to the right.
    passed = skier_hazards([crossing_skier(cross_time=0.3)], corridor, CONFIG)
    assert passed == []


def test_uncertain_prediction_widens_margin():
    corridor = straight_corridor()
    sure = skier_hazards([crossing_skier(sigma=0.2)], corridor, CONFIG)[0]
    vague = skier_hazards([crossing_skier(sigma=1.5)], corridor, CONFIG)[0]
    assert vague.radius_m > sure.radius_m


def test_most_urgent_ignores_far_hazards():
    near = Hazard("static", np.zeros(2), 1.0, 2.0)
    far = Hazard("static", np.zeros(2), 1.0, 5.0)
    assert most_urgent([far, near], CONFIG) is near
    assert most_urgent([far], CONFIG) is None


# ----- 6.3 Which side -----------------------------------------------------------------


def test_open_side_is_chosen():
    grid = add_obstacle(open_grid(), (-0.5, 0.5), (14.5, 15.5))
    add_obstacle(grid, (-4.5, -3.5), (13.0, 17.0))  # More trees on the left
    corridor = straight_corridor()
    hazard = static_hazards(grid, corridor, CONFIG)
    hazard = most_urgent(hazard, CONFIG)
    assert choose_side(hazard, corridor, grid, None, [], CONFIG) == "right"


def test_pass_behind_a_moving_skier():
    corridor = straight_corridor()
    skier = crossing_skier()  # Moving left to right
    hazard = skier_hazards([skier], corridor, CONFIG)[0]
    assert choose_side(hazard, corridor, open_grid(), None, [skier], CONFIG) == "left"


def test_both_sides_blocked_gives_no_arrow():
    grid = add_obstacle(open_grid(), (-14.5, 14.5), (14.5, 15.5))  # A fence across the whole slope
    corridor = straight_corridor()
    hazard = most_urgent(static_hazards(grid, corridor, CONFIG), CONFIG)
    assert hazard is not None
    assert choose_side(hazard, corridor, grid, None, [], CONFIG) is None


def test_arrow_goes_around_and_comes_back():
    corridor = straight_corridor()
    hazard = Hazard("static", np.array([0.0, 15.0]), 2.0, 1.5)
    arrow = detour_arrow(hazard, "right", corridor, CONFIG)
    assert np.allclose(arrow.xy_m[0], [0.0, 0.0])
    assert np.isclose(arrow.xy_m[-1, 0], 0.0, atol=1e-6), "Ends back on the corridor"
    beside = np.abs(arrow.xy_m[:, 1] - 15.0) < 0.5
    assert np.all(arrow.xy_m[beside, 0] >= 2.0 + CONFIG["avoidance"]["detour_margin_m"] - 1e-6)
    assert arrow.times_s[-1] > arrow.times_s[0]


# ----- 6.4 Steady arrows ------------------------------------------------------------


def test_arrow_does_not_flip_on_one_noisy_frame():
    corridor = straight_corridor()
    hazard = Hazard("static", np.array([0.0, 15.0]), 2.0, 1.5)
    stabilizer = DetourStabilizer(CONFIG)
    prefer_right, prefer_left = {"left": 4.0, "right": 5.0}, {"left": 5.0, "right": 4.0}
    sides = []
    for k, scores in enumerate([prefer_right, prefer_right, prefer_left, prefer_right, prefer_right]):
        sides.append(stabilizer.update(hazard, scores, corridor, k * 0.2).side)
    assert sides == ["right"] * 5

    # A lasting change does switch, once it has held for side_hold_seconds.
    hold = CONFIG["avoidance"]["side_hold_seconds"]
    times = 1.0 + np.arange(0, hold + 0.41, 0.2)
    later = [stabilizer.update(hazard, prefer_left, corridor, t).side for t in times]
    assert later[0] == "right" and later[-1] == "left"


def test_blocked_side_switches_at_once():
    corridor = straight_corridor()
    hazard = Hazard("static", np.array([0.0, 15.0]), 2.0, 1.5)
    stabilizer = DetourStabilizer(CONFIG)
    assert stabilizer.update(hazard, {"left": 4.0, "right": 5.0}, corridor, 0.0).side == "right"
    assert stabilizer.update(hazard, {"left": 4.0, "right": None}, corridor, 0.2).side == "left"
    assert stabilizer.update(hazard, {"left": None, "right": None}, corridor, 0.4) is None


def test_side_scores_count_unseen_snow_as_blocked():
    grid = open_grid()
    grid.observed[:, : grid.observed.shape[1] // 2] = False  # Left half of the map never seen
    hazard = Hazard("static", np.array([0.0, 15.0]), 2.0, 1.5)
    scores = side_scores(hazard, straight_corridor(), grid, None, [], CONFIG)
    assert scores["left"] is None and scores["right"] is not None


def test_arrow_that_would_cross_another_rock_is_blocked():
    """Both sides of the tree are open, but the right-hand arrow's way back crosses a rock."""
    grid = add_obstacle(open_grid(), (-0.5, 0.5), (14.5, 15.5))
    add_obstacle(grid, (0.5, 1.5), (18.5, 19.5))
    corridor = straight_corridor()
    hazard = Hazard("static", np.array([0.0, 15.0]), 2.25, 1.5)
    assert choose_side(hazard, corridor, grid, None, [], CONFIG) == "left"
