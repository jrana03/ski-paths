"""Estimate gravity and lens properties from images alone. Learning step 1.6."""

from __future__ import annotations

import numpy as np

from ..schemas import CameraIntrinsics, GravityEstimate


class CameraCalibrator:
    def __init__(self, config: dict):
        """Load GeoCalib onto the GPU if available."""
        import torch
        from geocalib import GeoCalib

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = GeoCalib().to(self.device)

    def predict(self, frame) -> tuple:
        """Return (raw CameraIntrinsics, raw GravityEstimate) for a Frame."""
        import torch

        image = torch.from_numpy(frame.image).permute(2, 0, 1).float().div(255).to(self.device)
        with torch.no_grad():
            result = self.model.calibrate(image, camera_model="pinhole")

        camera = result["camera"]
        fx, fy = (float(v) for v in camera.f[0])
        cx, cy = (float(v) for v in camera.c[0])

        # GeoCalib reports gravity pointing up (opposite to the pull), so flip it to point down.
        down = -result["gravity"].vec3d[0].cpu().numpy().astype(np.float64)
        down /= np.linalg.norm(down)

        # GeoCalib gives a standard deviation in radians. Map it to 0-1: about 0.6 at 10 degrees,
        # 0.37 at 15 degrees, near 0 beyond 30 degrees.
        uncertainty = result.get("gravity_uncertainty")
        sigma = float(uncertainty.flatten().mean()) if uncertainty is not None else 0.1
        confidence = float(np.exp(-((sigma / np.radians(15)) ** 2)))

        intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, confidence=confidence)
        return intrinsics, GravityEstimate(direction_camera=down, confidence=confidence)


def combine_intrinsics(raw_intrinsics: list, min_confidence: float = 0.3) -> CameraIntrinsics:
    """Produce one lens estimate for a whole shot: the median of confident frames.

    If no frame is confident enough, all frames are used.
    """
    confident = [k for k in raw_intrinsics if k.confidence >= min_confidence] or list(raw_intrinsics)
    values = np.array([[k.fx, k.fy, k.cx, k.cy] for k in confident])
    fx, fy, cx, cy = np.median(values, axis=0)
    return CameraIntrinsics(
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        confidence=float(np.median([k.confidence for k in confident])),
    )


def smooth_gravity(raw_gravity: list, window: int = 7, max_jump_deg: float = 20.0) -> list:
    """Reduce frame-to-frame noise in gravity direction.

    Each output is a confidence-weighted average of nearby frames. A frame whose
    raw estimate jumps more than max_jump_deg from the running result is
    treated as an outlier and given almost no weight.
    """
    if not raw_gravity:
        return []
    directions = np.array([g.direction_camera for g in raw_gravity], dtype=np.float64)
    weights = np.array([max(g.confidence, 1e-3) for g in raw_gravity])

    # Down-weight sudden jumps that physical camera motion cannot explain.
    cos_limit = np.cos(np.radians(max_jump_deg))
    reference = directions[0]
    for i in range(len(directions)):
        if np.dot(directions[i], reference) < cos_limit:
            weights[i] = 1e-3
        else:
            reference = directions[i]

    half = window // 2
    smoothed = []
    for i in range(len(directions)):
        lo, hi = max(0, i - half), min(len(directions), i + half + 1)
        w = weights[lo:hi, None]
        average = (w * directions[lo:hi]).sum(axis=0) / w.sum()
        average /= np.linalg.norm(average)
        confidence = float(np.mean([raw_gravity[j].confidence for j in range(lo, hi)]))
        smoothed.append(GravityEstimate(direction_camera=average, confidence=confidence))
    return smoothed
