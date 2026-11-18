"""Build a bird's-eye map of the slope ahead. Learning step 3.1."""

from __future__ import annotations


def build_local_grid(scene_mask, geometry, config: dict):
    """Return a TerrainGrid centered ahead of the skier.

    Pseudocode:
        create cells covering grid_length_m ahead and grid_width_m across
        project each cell center into the image
        if it lands on visible snow: mark observed, not obstacle
        if it lands on tree, rock or fence: mark obstacle
        otherwise leave it unobserved
        calculate each cell's distance to the nearest obstacle
        copy slope and downhill from geometry

    Per-cell slope and roughness are added afterward for the terrain view
    (geometry/ground.py, fit_local_slopes).
    """
    raise NotImplementedError("Step 3.1")
