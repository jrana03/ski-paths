"""Terrain difficulty tests on synthetic scenes and grids. No video is needed. Milestone 3."""

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from ski_paths.geometry.ground import fit_local_slopes
from ski_paths.rendering.terrain import draw_difficulty_layers
from ski_paths.schemas import (
    CameraIntrinsics,
    CameraPose,
    DifficultyLevel,
    GeometryFrame,
    GroundPlane,
    SceneClass,
    SceneMask,
    TerrainDifficulty,
    TerrainGrid,
)
from ski_paths.terrain.difficulty import rate_beginner_difficulty, smooth_difficulty_in_time
from ski_paths.terrain.grid import build_local_grid, cell_centers, cells_at

G, Y, O, R, U = (DifficultyLevel.GREEN, DifficultyLevel.YELLOW, DifficultyLevel.ORANGE,
                 DifficultyLevel.RED, DifficultyLevel.UNSEEN)


@pytest.fixture
def terrain_config():
    return {
        "terrain": {
            "grid_length_m": 20.0,
            "grid_width_m": 20.0,
            "cell_size_m": 0.5,
            "slope_smoothing_m": 1.0,
            "min_points_per_cell": 12,
            "beginner_slope_bands_deg": {"green": 10.0, "yellow": 15.0, "orange": 20.0},
            "rough_snow_m": 0.15,
            "obstacle_buffer_m": 3.0,
            "easier_after_frames": 3,
        }
    }


# ----- A level camera 1.5 m above flat snow, looking straight downhill ------------

HEIGHT, WIDTH = 120, 160
INTRINSICS = CameraIntrinsics(fx=100.0, fy=100.0, cx=80.0, cy=60.0)
# Rows are the ground axes written in camera coordinates:
# ground x (right) = camera x, ground y (downhill) = camera z, ground z (up) = camera -y.
LEVEL_POSE = CameraPose(
    rotation=np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]),
    translation=np.array([0.0, 0.0, 1.5]),
    tracking_quality=1.0,
)
FLAT = GroundPlane(np.array([0.0, -1.0, 0.0]), 1.5, np.array([0.0, 0.0, 1.0]), 0.0, 1.0)
GEOMETRY = GeometryFrame(frame_index=0, intrinsics=INTRINSICS, ground=FLAT, pose=LEVEL_POSE, scale=1.0)


def scene_with_tree_on_right():
    labels = np.full((HEIGHT, WIDTH), SceneClass.SNOW, dtype=np.uint8)
    labels[:60] = SceneClass.SKY
    labels[61:, 130:] = SceneClass.TREE  # A tree filling the right edge of the image
    return SceneMask(labels=labels)


def test_grid_puts_tree_on_the_right(terrain_config):
    """Something on the right of the image must land in the right-hand columns of the grid."""
    grid = build_local_grid(scene_with_tree_on_right(), GEOMETRY, terrain_config)
    assert grid.static_obstacle.shape == (40, 40)
    rows, cols = np.nonzero(grid.static_obstacle)
    assert len(cols) > 0, "The tree should appear in the grid"
    assert cols.min() >= 20, f"Tree cells found in columns {cols.min()}-{cols.max()}; expected only the right half (20-39)"


def test_grid_sky_and_behind_horizon_are_unseen(terrain_config):
    grid = build_local_grid(scene_with_tree_on_right(), GEOMETRY, terrain_config)
    assert not grid.observed[0].any(), "Snow under the skier's feet is below the image, so it is unseen"
    assert grid.observed[20, 20], "Open snow 10 m straight ahead is visible"
    assert np.isinf(grid.clearance_m).sum() == 0, "With a tree present, every cell has a finite clearance"


def test_cell_lookup_round_trips(terrain_config):
    grid = build_local_grid(scene_with_tree_on_right(), GEOMETRY, terrain_config)
    rows, cols, inside = cells_at(grid, cell_centers(grid).reshape(-1, 2))
    assert inside.all()
    assert np.array_equal(rows.reshape(40, 40), np.arange(40)[:, None].repeat(40, axis=1))
    assert np.array_equal(cols.reshape(40, 40), np.arange(40)[None, :].repeat(40, axis=0))


# ----- Hand-built grids -------------------------------------------------------------


def make_grid(slope_deg, rough=None, obstacle=None, observed=None, cell=0.5):
    slope_deg = np.asarray(slope_deg, dtype=np.float64)
    shape = slope_deg.shape
    obstacle = np.zeros(shape, bool) if obstacle is None else obstacle
    clearance = distance_transform_edt(~obstacle) * cell if obstacle.any() else np.full(shape, np.inf)
    return TerrainGrid(
        origin_xy_m=np.array([0.0, 0.0]),
        forward_xy=np.array([0.0, 1.0]),
        cell_size_m=cell,
        static_obstacle=obstacle,
        observed=np.ones(shape, bool) if observed is None else observed,
        clearance_m=clearance,
        slope_radians=0.0,
        downhill_xy=np.array([0.0, 1.0]),
        cell_slope_radians=np.radians(slope_deg),
        cell_roughness_m=np.zeros(shape) if rough is None else rough,
    )


def test_gentle_flat_snow_is_green(terrain_config):
    levels = rate_beginner_difficulty(make_grid(np.full((5, 5), 5.0)), terrain_config).levels
    assert (levels == G).all()


def test_slope_bands_follow_config(terrain_config):
    """Bands are in degrees: up to 10 green, 15 yellow, 20 orange, steeper red."""
    levels = rate_beginner_difficulty(make_grid([[5.0, 12.0, 17.0, 25.0]]), terrain_config).levels
    assert levels.tolist() == [[G, Y, O, R]]


def test_cells_near_obstacles_are_red(terrain_config):
    obstacle = np.zeros((1, 20), bool)
    obstacle[0, 0] = True
    levels = rate_beginner_difficulty(make_grid(np.full((1, 20), 5.0), obstacle=obstacle), terrain_config).levels
    assert (levels[0, :6] == R).all(), "Within 3 m (6 cells of 0.5 m) of a tree is red"
    assert (levels[0, 7:] == G).all()


def test_rough_snow_raises_one_level(terrain_config):
    rough = np.array([[0.0, 0.3, 0.3]])
    levels = rate_beginner_difficulty(make_grid([[5.0, 5.0, 25.0]], rough=rough), terrain_config).levels
    assert levels.tolist() == [[G, Y, R]], "Rough raises one level, and never past red"


def test_unseen_cells_are_not_colored(terrain_config):
    observed = np.array([[True, False, True]])
    levels = rate_beginner_difficulty(make_grid([[5.0, 5.0, np.nan]], observed=observed), terrain_config).levels
    assert levels.tolist() == [[G, U, U]]


def test_local_slopes_measure_each_patch(terrain_config):
    """A 12 degree slope dropping away downhill (+y); the near half also has 30 cm bumps."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-15, 15, 60000), rng.uniform(0, 10, 60000)
    z = -np.tan(np.radians(12)) * y + np.where(y < 5, rng.normal(0, 0.3, x.size), 0.0)
    grid = make_grid(np.zeros((20, 20)))
    grid.origin_xy_m = np.array([-4.75, 0.25])
    grid.observed[:, 0] = False

    slopes, roughness = fit_local_slopes(np.column_stack([x, y, z]), grid, terrain_config)
    assert np.isnan(slopes[:, 0]).all(), "Unobserved cells get no slope"
    far, near = slice(12, 18), slice(2, 8)  # Rows 6-9 m ahead are smooth, 1-4 m ahead are bumpy
    assert abs(np.degrees(np.nanmedian(slopes[far, 1:])) - 12) < 1
    assert np.nanmedian(roughness[far, 1:]) < 0.05
    assert np.nanmedian(roughness[near, 1:]) > 0.15


# ----- Steady colors over time ------------------------------------------------------


def difficulty(levels, streak=None):
    levels = np.array(levels)
    return TerrainDifficulty(levels=levels, easier_streak=streak)


def test_newly_seen_hazard_turns_red_immediately(terrain_config):
    grid = make_grid(np.zeros((1, 2)))
    previous = difficulty([[G, G]], np.zeros((1, 2), int))
    result = smooth_difficulty_in_time(grid, previous, grid, difficulty([[R, G]]), terrain_config)
    assert result.levels.tolist() == [[R, G]], "Caution must not lag behind"


def test_easier_rating_waits_a_few_frames(terrain_config):
    grid = make_grid(np.zeros((1, 1)))
    shown = difficulty([[R]], np.zeros((1, 1), int))
    history = []
    for _ in range(3):
        shown = smooth_difficulty_in_time(grid, shown, grid, difficulty([[G]]), terrain_config)
        history.append(int(shown.levels[0, 0]))
    assert history == [R, R, G], "Reassurance changes only after easier_after_frames frames"


# ----- Drawing ------------------------------------------------------------------------


def test_colors_only_cover_snow(terrain_config):
    mask = scene_with_tree_on_right()
    grid = build_local_grid(mask, GEOMETRY, terrain_config)
    all_green = TerrainDifficulty(levels=np.where(grid.observed, G, U))
    image = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    result = draw_difficulty_layers(image, grid, all_green, GEOMETRY, mask, opacity=1.0)

    changed = (result != image).any(axis=2)
    assert changed[90, 80], "Snow ahead should be painted"
    assert not changed[mask.labels != SceneClass.SNOW].any(), "Sky and trees must stay untouched"
