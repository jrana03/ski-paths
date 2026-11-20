"""Terrain difficulty tests on synthetic grids. No video is needed. Step 3.3."""

import pytest


def test_gentle_flat_snow_is_green():
    """Pseudocode: a smooth 5 degree slope with no obstacles is all GREEN."""
    pytest.skip("Write in step 3.3")


def test_slope_bands_follow_config():
    """Pseudocode: cells just below and above each band limit get the expected levels."""
    pytest.skip("Write in step 3.3")


def test_cells_near_obstacles_are_red():
    """Pseudocode: cells within obstacle_buffer_m of a tree are RED."""
    pytest.skip("Write in step 3.3")


def test_rough_snow_raises_one_level():
    """Pseudocode: a gentle but bumpy cell becomes YELLOW instead of GREEN."""
    pytest.skip("Write in step 3.3")


def test_unseen_cells_are_not_colored():
    """Pseudocode: unobserved cells stay UNSEEN, never GREEN."""
    pytest.skip("Write in step 3.3")
