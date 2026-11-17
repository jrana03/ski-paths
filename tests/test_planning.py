"""Planner tests on synthetic slopes. No video is needed. Steps 3.2 to 3.5."""

import pytest


def test_no_downhill_force_gives_zero_terminal_speed():
    """Pseudocode: on a flat slope, terminal_speed must be 0."""
    pytest.skip("Write in step 3.2")


def test_path_goes_around_an_obstacle():
    """Pseudocode: block the center of a grid; the path must avoid it."""
    pytest.skip("Write in step 3.4")


def test_fully_blocked_grid_returns_none():
    """Pseudocode: block an entire row; the planner must return None."""
    pytest.skip("Write in step 3.4")


def test_styles_produce_different_paths():
    """Pseudocode: max_speed must turn less often than carving."""
    pytest.skip("Write in step 3.4")
