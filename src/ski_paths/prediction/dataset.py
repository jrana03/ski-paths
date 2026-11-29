"""Turn skier trajectories into training examples. Learning step 5.2.

One example ("window") = the last observed_seconds of a skier's path (the
past, the model's input) and the next future_seconds (the future, the answer).
At 5 Hz with 2 s + 3 s that is 10 past points and 15 future points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline import steps_for


@dataclass
class Window:
    """One training example, still in ground-frame meters."""

    source_video: str  # Remembered so the split can keep each video on one side
    track_id: int
    past: np.ndarray  # P x 2
    future: np.ndarray  # F x 2


def make_windows(trajectories: list, config: dict) -> list:
    """Slice long trajectories into (observed past, true future) pairs.

    trajectories: list of (source_video, GroundTrajectory) pairs.

    Sliding window: start a window at every stride_steps-th sample, so one
    10 s trajectory gives many overlapping examples. Overlapping examples are
    not independent (neighbors share most of their points), which is one more
    reason the split must be by video, not by window.
    """
    settings = config["prediction"]
    sample_hz = float(settings["sample_hz"])
    past_steps = steps_for(float(settings["observed_seconds"]), sample_hz)
    future_steps = steps_for(float(settings["future_seconds"]), sample_hz)
    stride = int(settings.get("window_stride_steps", 1))
    length = past_steps + future_steps
    dt = 1.0 / sample_hz

    windows = []
    for source_video, trajectory in trajectories:
        times = np.asarray(trajectory.times_s, dtype=np.float64)
        xy = np.asarray(trajectory.xy_m, dtype=np.float64)
        for start in range(0, len(times) - length + 1, stride):
            # Step 4.4 already splits trajectories at gaps; this check guards against data that was not.
            if np.any(np.abs(np.diff(times[start:start + length]) - dt) > 0.25 * dt):
                continue
            windows.append(Window(
                source_video, trajectory.track_id,
                xy[start:start + past_steps], xy[start + past_steps:start + length],
            ))
    return windows


@dataclass
class Transform:
    """How a window was moved and turned, so predictions can be moved back."""

    origin: np.ndarray  # 2: the latest observed position, in ground meters
    rotation: np.ndarray  # 2 x 2: ground frame -> normalized frame


def heading_rotation(past, min_speed_steps: float = 0.05) -> np.ndarray:
    """Rotation that turns the skier's current direction of travel onto +x.

    The direction comes from the last two observed points. If the skier has
    barely moved (less than min_speed_steps meters in one step) the direction
    is just noise, so no rotation is applied.
    """
    step = np.asarray(past[-1], dtype=np.float64) - np.asarray(past[-2], dtype=np.float64)
    if np.linalg.norm(step) < min_speed_steps:
        return np.eye(2)
    angle = np.arctan2(step[1], step[0])
    c, s = np.cos(-angle), np.sin(-angle)  # Rotate by -angle to undo the heading
    return np.array([[c, -s], [s, c]])


def normalize_window(past, future=None) -> tuple:
    """Express an example relative to the skier's current state.

    1. Subtract the latest observed position: the skier is now at (0, 0).
    2. Rotate so the current direction of travel points along +x.

    The model then learns about turning and slowing down, not about where on
    the mountain this happened or which way the slope faces. It also makes
    every example look alike, which matters a lot with little data.

    Rotation and translation keep distances unchanged, so errors measured in
    the normalized frame are still in meters.

    Returns (past_n, future_n or None, Transform).
    """
    past = np.asarray(past, dtype=np.float64)
    transform = Transform(origin=past[-1].copy(), rotation=heading_rotation(past))
    # Row vectors: (R p^T)^T = p R^T.
    past_n = (past - transform.origin) @ transform.rotation.T
    future_n = None if future is None else (np.asarray(future, dtype=np.float64) - transform.origin) @ transform.rotation.T
    return past_n, future_n, transform


def denormalize_points(points, transform: Transform) -> np.ndarray:
    """Undo normalize_window for N x 2 points: rotate back (R^-1 = R^T), then add the origin back."""
    return np.asarray(points, dtype=np.float64) @ transform.rotation + transform.origin


def denormalize_covariances(covariances, transform: Transform) -> np.ndarray:
    """Rotate N x 2 x 2 covariances back to the ground frame: C_ground = R^T C R.

    Translation does not change a covariance: moving a cloud of points does not change its spread.
    """
    rotation = transform.rotation
    return np.einsum("ji,njk,kl->nil", rotation, np.asarray(covariances, dtype=np.float64), rotation)


def split_by_source_video(windows: list, validation_fraction: float, seed: int, validation_videos=None) -> tuple:
    """Split into training and validation data without leakage.

    Leakage: if windows from one video are in both sets, the model is tested on
    near-copies of what it trained on (same skier, same slope, overlapping
    windows) and the validation score looks better than it will on new video.

    Whole videos go to one side. validation_videos picks them explicitly;
    otherwise a seeded shuffle picks round(validation_fraction * videos), at least one.
    """
    videos = sorted({w.source_video for w in windows})
    if validation_videos:
        chosen = set(validation_videos)
        missing = chosen - set(videos)
        if missing:
            raise ValueError(f"Validation videos with no windows: {sorted(missing)}")
    else:
        rng = np.random.default_rng(seed)
        shuffled = [videos[i] for i in rng.permutation(len(videos))]
        count = max(1, int(round(validation_fraction * len(videos))))
        chosen = set(shuffled[:count])
    if len(chosen) >= len(videos):
        raise ValueError("Every video ended up in validation; need at least one training video")
    train = [w for w in windows if w.source_video not in chosen]
    validation = [w for w in windows if w.source_video in chosen]
    return train, validation


def window_features(past_n) -> np.ndarray:
    """Model input for one normalized past: P x 4 = position (x, y) and velocity (dx, dy) per step.

    Velocity is the change since the previous step (0 for the first). The model
    could work it out from positions, but handing it over directly makes
    learning easier on a small dataset.
    """
    past_n = np.asarray(past_n, dtype=np.float64)
    velocity = np.diff(past_n, axis=0, prepend=past_n[:1])
    return np.concatenate([past_n, velocity], axis=1)


class TrajectoryDataset:
    """A PyTorch Dataset over normalized windows.

    A Dataset only needs __len__ and __getitem__; a DataLoader then batches,
    shuffles and feeds it to the training loop.

    augment=True mirrors half of the examples left to right (y -> -y in the
    normalized frame, where the skier travels along +x). A turn to the left is
    as plausible as the same turn to the right, so this doubles the variety of
    a small dataset for free. Use it for training only, never for validation.
    """

    def __init__(self, windows: list, augment: bool = False, seed: int = 0):
        import torch

        normalized = [normalize_window(w.past, w.future) for w in windows]
        self.past = torch.tensor(np.array([window_features(p) for p, _, _ in normalized]), dtype=torch.float32)
        self.future = torch.tensor(np.array([f for _, f, _ in normalized]), dtype=torch.float32)
        self.augment = augment
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.past)

    def __getitem__(self, index: int):
        """Return (past features P x 4, future positions F x 2) for one window."""
        import torch

        past, future = self.past[index], self.future[index]
        if self.augment and torch.rand(1, generator=self.generator).item() < 0.5:
            flip = torch.tensor([1.0, -1.0])
            # Features are (x, y, dx, dy): flip y and dy.
            past = past * torch.cat([flip, flip])
            future = future * flip
        return past, future
