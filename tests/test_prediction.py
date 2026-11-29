"""Prediction tests on synthetic trajectories. Steps 5.1 to 5.6. CPU only, no real data."""

import numpy as np
import pytest

from ski_paths.evaluation.prediction_metrics import (
    average_displacement_error, final_displacement_error, heading_change_degrees, uncertainty_coverage,
)
from ski_paths.prediction.baseline import ConstantVelocityPredictor
from ski_paths.prediction.dataset import (
    Window, denormalize_covariances, denormalize_points, make_windows, normalize_window, split_by_source_video,
)
from ski_paths.schemas import GroundTrajectory

HZ = 5


def prediction_config(**overrides):
    settings = {
        "sample_hz": HZ, "observed_seconds": 2.0, "future_seconds": 3.0, "update_hz": 5,
        "baseline_velocity_steps": 3, "baseline_sigma_m": 0.3, "baseline_sigma_growth_mps": 0.8,
        "model": {"width": 16, "heads": 2, "layers": 1, "dropout": 0.0},
        "training": {"batch_size": 8, "learning_rate": 0.01, "max_epochs": 5, "patience": 3, "overfit_steps": 50},
    }
    settings.update(overrides)
    return {"prediction": settings, "models": {"predictor_checkpoint": ""}}


def straight_line(seconds=8.0, velocity=(1.0, 3.0), start=(5.0, -2.0), track_id=1):
    times = np.arange(0, seconds + 1e-9, 1 / HZ)
    return GroundTrajectory(track_id, times, np.array(start) + times[:, None] * np.array(velocity))


# ----- 5.1 Baseline and metrics ------------------------------------------------------


def test_baseline_is_exact_on_straight_constant_motion():
    trajectory = straight_line()
    past, future = trajectory.xy_m[:10], trajectory.xy_m[10:25]
    means, covariances = ConstantVelocityPredictor(prediction_config()).predict_points(past)
    assert average_displacement_error(means, future) < 1e-9
    assert final_displacement_error(means, future) < 1e-9
    # Uncertainty grows with time.
    assert covariances[-1, 0, 0] > covariances[0, 0, 0]


def test_baseline_prediction_times_follow_the_last_observation():
    prediction = ConstantVelocityPredictor(prediction_config()).predict(straight_line(seconds=2.0))
    assert np.allclose(prediction.times_s, 2.0 + np.arange(1, 16) / HZ)


def test_ade_and_fde_on_a_hand_made_example():
    actual = np.zeros((3, 2))
    predicted = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    assert np.isclose(average_displacement_error(predicted, actual), 2.0)
    assert np.isclose(final_displacement_error(predicted, actual), 3.0)


def test_coverage_of_a_true_gaussian_matches_the_level():
    rng = np.random.default_rng(0)
    covariance = np.array([[4.0, 1.0], [1.0, 2.0]])
    actual = rng.multivariate_normal([0.0, 0.0], covariance, size=20000)
    means = np.zeros_like(actual)
    coverage = uncertainty_coverage(means, np.broadcast_to(covariance, (len(actual), 2, 2)), actual, 0.9)
    assert abs(coverage - 0.9) < 0.01


def test_heading_change_of_a_right_angle_turn():
    past = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    future = np.array([[[1.0, 1.0], [1.0, 2.0]]])
    assert np.isclose(heading_change_degrees(past, future)[0], 90.0)


# ----- 5.2 Dataset -------------------------------------------------------------------


def test_windows_slide_one_sample_at_a_time():
    trajectory = straight_line(seconds=6.0)  # 31 samples; one window needs 10 + 15 = 25
    windows = make_windows([("clipA", trajectory)], prediction_config())
    assert len(windows) == 31 - 25 + 1
    assert windows[0].past.shape == (10, 2) and windows[0].future.shape == (15, 2)


def test_windows_never_cross_a_gap():
    trajectory = straight_line(seconds=6.0)
    trajectory.times_s[15:] += 1.0  # A 1 s hole in the middle
    assert make_windows([("clipA", trajectory)], prediction_config()) == []


def test_splits_share_no_source_video():
    windows = [Window(f"clip{i % 5}", i, np.zeros((10, 2)), np.zeros((15, 2))) for i in range(50)]
    train, validation = split_by_source_video(windows, 0.4, seed=3)
    assert train and validation
    assert not {w.source_video for w in train} & {w.source_video for w in validation}
    assert len(train) + len(validation) == len(windows)


def test_split_by_named_validation_videos():
    windows = [Window(name, 0, np.zeros((10, 2)), np.zeros((15, 2))) for name in ["a", "b", "c"]]
    train, validation = split_by_source_video(windows, 0.3, seed=0, validation_videos=["b"])
    assert [w.source_video for w in validation] == ["b"]


def test_normalization_puts_the_skier_at_the_origin_heading_along_x():
    trajectory = straight_line()
    past_n, future_n, _ = normalize_window(trajectory.xy_m[:10], trajectory.xy_m[10:25])
    assert np.allclose(past_n[-1], 0.0)
    assert np.allclose(future_n[:, 1], 0.0, atol=1e-9), "Straight motion lies on the x axis"
    assert np.all(future_n[:, 0] > 0), "Travel direction is +x"


def test_normalization_is_reversible():
    rng = np.random.default_rng(1)
    past, future = np.cumsum(rng.normal(size=(10, 2)), 0), np.cumsum(rng.normal(size=(15, 2)), 0)
    _, future_n, transform = normalize_window(past, future)
    assert np.allclose(denormalize_points(future_n, transform), future)
    # A covariance stretched along the skier's heading must be stretched along the same direction afterwards.
    covariance_n = np.array([[[4.0, 0.0], [0.0, 1.0]]])
    heading = (past[-1] - past[-2]) / np.linalg.norm(past[-1] - past[-2])
    covariance = denormalize_covariances(covariance_n, transform)[0]
    assert np.isclose(heading @ covariance @ heading, 4.0)


# ----- 5.3 to 5.5 Model, training, learned predictor --------------------------------


def test_model_output_shapes_and_baseline_start():
    torch = pytest.importorskip("torch")
    from ski_paths.prediction.model import TrajectoryTransformer

    model = TrajectoryTransformer(prediction_config()).eval()
    past = torch.randn(7, 10, 4)
    means, log_variances = model(past)
    assert means.shape == (7, 15, 2) and log_variances.shape == (7, 15, 2)
    # The output layer starts at zero, so an untrained model predicts exactly constant velocity.
    assert torch.allclose(means, model.constant_velocity(past))


def test_gaussian_nll_prefers_honest_uncertainty():
    torch = pytest.importorskip("torch")
    from ski_paths.prediction.train import gaussian_negative_log_likelihood

    means, targets = torch.zeros(1, 1, 2), torch.full((1, 1, 2), 2.0)  # Error of 2 in each coordinate
    honest = gaussian_negative_log_likelihood(means, torch.full_like(means, np.log(4.0)), targets)
    overconfident = gaussian_negative_log_likelihood(means, torch.full_like(means, np.log(0.1)), targets)
    vague = gaussian_negative_log_likelihood(means, torch.full_like(means, np.log(100.0)), targets)
    assert honest < overconfident and honest < vague


def test_overfit_check_lowers_the_loss():
    torch = pytest.importorskip("torch")
    from ski_paths.prediction.model import TrajectoryTransformer
    from ski_paths.prediction.train import overfit_tiny_batch

    torch.manual_seed(0)
    past, future = torch.randn(8, 10, 4), torch.randn(8, 15, 2)
    first, last = overfit_tiny_batch(TrajectoryTransformer(prediction_config()), past, future, 60, 0.01)
    assert last < first


def turning_trajectories():
    """Skiers carving S-turns: sine-wave paths of different phases, in two videos."""
    pairs = []
    times = np.arange(0, 12, 1 / HZ)
    for i in range(6):
        xy = np.stack([np.sin(times * 0.8 + i) * 3.0, times * 4.0], axis=1)
        pairs.append((f"clip{i % 2}", GroundTrajectory(i, times, xy)))
    return pairs


def test_training_saves_a_checkpoint_the_learned_predictor_can_load(tmp_path):
    pytest.importorskip("torch")
    from ski_paths.prediction.dataset import TrajectoryDataset
    from ski_paths.prediction.model import LearnedPredictor
    from ski_paths.prediction.train import train_model

    config = prediction_config()
    train, validation = split_by_source_video(make_windows(turning_trajectories(), config), 0.5, 0,
                                              validation_videos=["clip1"])
    checkpoint = tmp_path / "predictor.pt"
    history = train_model(TrajectoryDataset(train, augment=True), TrajectoryDataset(validation), config,
                          checkpoint, tmp_path / "log.csv")
    assert checkpoint.exists() and (tmp_path / "log.csv").exists() and history

    prediction = LearnedPredictor(config, checkpoint, device="cpu").predict(straight_line())
    assert prediction.mean_xy_m.shape == (15, 2) and prediction.covariance_xy.shape == (15, 2, 2)
    # Covariances must be valid: symmetric with positive eigenvalues.
    assert np.allclose(prediction.covariance_xy, prediction.covariance_xy.transpose(0, 2, 1))
    assert np.all(np.linalg.eigvalsh(prediction.covariance_xy) > 0)


# ----- 5.6 Showing predictions -------------------------------------------------------


def test_predict_skiers_needs_a_full_observed_window():
    from ski_paths.pipeline import predict_skiers
    from ski_paths.schemas import Frame

    frames = [Frame(index=i, time_s=i / 15, image=None) for i in range(60)]  # 4 s at 15 fps
    results = predict_skiers([straight_line(seconds=3.0)], frames, prediction_config())
    assert results[0] == [], "At t = 0 there is no history yet"
    assert len(results[45]) == 1, "At t = 3 s there are 2 s of history"
    assert results[59] == [], "After the trajectory ends the skier is gone"


def test_draw_predictions_draws_a_route_on_the_snow():
    from ski_paths.rendering.hud import draw_predictions
    from ski_paths.schemas import CameraIntrinsics, CameraPose, GeometryFrame, GroundPlane

    intrinsics = CameraIntrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0)
    plane = GroundPlane(np.array([0.0, -1.0, 0.0]), 1.5, np.array([0.0, 0.0, 1.0]), 0.0, 1.0)
    # Camera 1.5 m above the origin, looking downhill (+y in the ground frame).
    pose = CameraPose(rotation=np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), translation=np.array([0, 0, 1.5]))
    geometry = GeometryFrame(0, intrinsics, plane, pose, scale=1.0)
    prediction = ConstantVelocityPredictor(prediction_config()).predict(straight_line(velocity=(0.5, 2.0), start=(0, 5)))
    image = np.zeros((240, 320, 3), np.uint8)
    drawn = draw_predictions(image, [prediction], geometry, opacity=1.0)
    assert drawn.any()
    assert not draw_predictions(image, [prediction], geometry, opacity=0.0).any()
