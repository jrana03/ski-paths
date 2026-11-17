"""Visual debugging tools. Build these early: they save the most time."""

from __future__ import annotations


def draw_scene_mask(image, scene_mask):
    """Pseudocode: blend one color per SceneClass over the image. Step 1.3."""
    raise NotImplementedError("Step 1.3")


def draw_depth(image, depth_map):
    """Pseudocode: place a colorized depth image beside the frame. Step 1.3."""
    raise NotImplementedError("Step 1.3")


def draw_gravity(image, gravity, intrinsics):
    """Pseudocode: draw the implied horizon line and down arrow. Step 1.6."""
    raise NotImplementedError("Step 1.6")


def draw_ground_grid(image, geometry, config: dict):
    """Draw a fixed grid of squares on the snow. Step 2.5.

    Pseudocode:
        create grid points on the ground plane at 5 meter spacing
        project points into the image
        draw lines, stopping at invalid or off-screen points

    If this grid slides on the snow, nothing built on top can look right.
    """
    raise NotImplementedError("Step 2.5")


def write_debug_video(frames, output_path: str, fps: float) -> None:
    """Pseudocode: open a video writer and write each RGB frame as BGR."""
    raise NotImplementedError("Step 1.3")
