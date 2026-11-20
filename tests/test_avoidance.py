"""Go-around arrow tests on synthetic grids and predictions. No video is needed. Milestone 6."""

import pytest


def test_corridor_follows_heading_and_speed():
    """Pseudocode: moving 10 m/s along +y, the corridor reaches 30 m ahead in 3 seconds."""
    pytest.skip("Write in step 6.1")


def test_still_skier_assumes_downhill():
    """Pseudocode: with near-zero speed, the corridor points downhill at min_lookahead_m."""
    pytest.skip("Write in step 6.1")


def test_tree_in_corridor_is_a_hazard():
    """Pseudocode: an obstacle cell 15 m straight ahead becomes one static Hazard."""
    pytest.skip("Write in step 6.2")


def test_tree_beside_corridor_is_not_a_hazard():
    """Pseudocode: an obstacle 8 m to the side gives no hazard."""
    pytest.skip("Write in step 6.2")


def test_skier_crossing_later_is_a_hazard_only_if_timing_matches():
    """Pseudocode: a skier crossing the corridor when you arrive is a hazard; one who has already passed is not."""
    pytest.skip("Write in step 6.2")


def test_uncertain_prediction_widens_margin():
    """Pseudocode: the same mean with a larger covariance gives a larger hazard radius."""
    pytest.skip("Write in step 6.2")


def test_open_side_is_chosen():
    """Pseudocode: a tree ahead with more trees on its left must give side "right"."""
    pytest.skip("Write in step 6.3")


def test_pass_behind_a_moving_skier():
    """Pseudocode: a skier moving left to right ahead must be passed on the left, behind them."""
    pytest.skip("Write in step 6.3")


def test_both_sides_blocked_gives_no_arrow():
    """Pseudocode: obstacles across the whole width give side None (a slow-down warning instead)."""
    pytest.skip("Write in step 6.3")


def test_arrow_does_not_flip_on_one_noisy_frame():
    """Pseudocode: one frame preferring the other side must not switch the arrow (hysteresis)."""
    pytest.skip("Write in step 6.4")
