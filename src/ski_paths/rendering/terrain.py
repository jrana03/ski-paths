"""Draw the default terrain view: colored difficulty layers. Step 3.7."""

from __future__ import annotations


def draw_difficulty_layers(image, grid, difficulty, geometry, scene_mask, opacity: float):
    """Paint the visible snow with each cell's difficulty color.

    Pseudocode:
        for each cell that is not UNSEEN:
            project the cell's four corners into the image
            fill the shape with its color: green, yellow, orange or red
        blend the painted layer over the image at layer_opacity * opacity
        restore pixels that are trees, people or the filming skier's own body

    The colors should look like they lie on the snow, as the debug grid did in step 2.5.
    """
    raise NotImplementedError("Step 3.7")


def draw_difficulty_legend(image):
    """Pseudocode: draw a small key explaining each color for a beginner."""
    raise NotImplementedError("Step 3.7")
