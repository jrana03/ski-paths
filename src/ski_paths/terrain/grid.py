"""Build a bird's-eye map of the slope ahead. Learning step 3.1."""

from __future__ import annotations


def build_local_grid(scene_mask, geometry, config: dict):
    """Return a TerrainGrid covering the slope ahead of the skier.

    Pseudocode:
        create cells covering grid_length_m ahead and grid_width_m across,
            in the ground frame, starting at the skier's current position
        project each cell center into the image (ground_to_camera, camera_to_pixel)
        if it lands on visible snow: mark observed, not obstacle
        if it lands on tree, rock or fence: mark observed and obstacle
        otherwise (off-screen, sky, behind a person, behind the camera): unobserved
        calculate each cell's distance to the nearest obstacle (distance transform)
        copy overall slope and downhill from geometry

    Per-cell slope and roughness are added afterward (step 3.2, fit_local_slopes).
    The same grid feeds the difficulty colors (Milestone 3) and the static
    hazards for go-around arrows (Milestone 6).
    """
    raise NotImplementedError("Step 3.1")
