"""Turn skier trajectories into training examples. Learning step 5.2."""

from __future__ import annotations


def make_windows(trajectories: list, config: dict) -> list:
    """Slice long trajectories into (observed past, true future) pairs.

    Pseudocode:
        for each trajectory:
            for each start position:
                past = next observed_seconds of positions
                future = following future_seconds of positions
                store the pair if it has no gaps
    """
    raise NotImplementedError("Step 5.2")


def normalize_window(past, future):
    """Express an example relative to the skier's current state.

    Pseudocode:
        subtract the latest observed position from past and future
        rotate so that current movement points along a fixed axis
        return the result and the transform for undoing it

    The model learns about turning, not about where on the mountain this was.
    """
    raise NotImplementedError("Step 5.2")


def split_by_source_video(windows: list, validation_fraction: float, seed: int) -> tuple:
    """Split into training and validation data without leakage.

    Pseudocode:
        list unique source videos
        shuffle them with the seed
        assign whole videos to training or validation
        return the two sets

    Never allow windows from one video into both sets.
    """
    raise NotImplementedError("Step 5.2")


class TrajectoryDataset:
    """Pseudocode: make this a torch.utils.data.Dataset over normalized windows."""

    def __len__(self) -> int:
        raise NotImplementedError("Step 5.2")

    def __getitem__(self, index: int):
        """Pseudocode: return past and future tensors for one window."""
        raise NotImplementedError("Step 5.2")
