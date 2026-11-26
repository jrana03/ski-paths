"""Visual debugging tools. Build these early: they save the most time."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..schemas import SceneClass

# RGB color for each SceneClass. OTHER is left untinted.
CLASS_COLORS_RGB = {
    SceneClass.SNOW: (80, 160, 255),
    SceneClass.SKY: (150, 220, 255),
    SceneClass.TREE: (30, 140, 40),
    SceneClass.ROCK: (130, 100, 70),
    SceneClass.FENCE_OR_POLE: (255, 140, 0),
    SceneClass.PERSON: (230, 40, 200),
    SceneClass.OWN_BODY: (120, 120, 120),
}


def draw_scene_mask(image, scene_mask, alpha: float = 0.5):
    """Blend one color per SceneClass over an RGB image. Step 1.3."""
    labels = scene_mask.labels
    if labels.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {labels.shape} does not match image {image.shape[:2]}")

    # Paint a solid color image plus a boolean mask of which pixels have a class color.
    color_layer = np.zeros_like(image)
    tinted = np.zeros(labels.shape, dtype=bool)
    for scene_class, color in CLASS_COLORS_RGB.items():
        pixels = labels == scene_class
        color_layer[pixels] = color
        tinted |= pixels

    # Alpha blend in float to avoid uint8 overflow, only where a color was painted.
    blended = image.astype(np.float32)
    blended[tinted] = (1 - alpha) * blended[tinted] + alpha * color_layer[tinted]
    return blended.round().astype(np.uint8)


def draw_depth(image, depth_map):
    """Place a colorized depth image to the right of an RGB frame. Step 1.3.

    Near is warm and far is cool. Missing depth values are drawn black.
    """
    depth = depth_map.depth_m.astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        # Percentiles stop a few extreme values from washing out the picture.
        near, far = np.percentile(depth[valid], [2, 98])
        scaled = np.where(valid, (depth - near) / max(far - near, 1e-6), 1.0)
        # Invert so near (small depth) maps to 255, which TURBO shows as warm red.
        normalized = (255 * (1 - np.clip(scaled, 0, 1))).astype(np.uint8)

    # applyColorMap turns an 8-bit grayscale image into a BGR false-color image.
    colored_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    colored[~valid] = 0
    if colored.shape[:2] != image.shape[:2]:
        colored = cv2.resize(colored, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.hstack([image, colored])


def draw_gravity(image, gravity, intrinsics, color=(255, 255, 0)):
    """Draw the horizon implied by gravity, plus a short down arrow. Step 1.6.

    A pixel (u, v) lies on the horizon when its viewing ray is horizontal,
    meaning perpendicular to gravity g:  g . K^-1 [u, v, 1] = 0.
    That is a straight line a*u + b*v + c = 0 with (a, b, c) = K^-T g.
    """
    out = image.copy()
    height, width = out.shape[:2]
    g = np.asarray(gravity.direction_camera, dtype=np.float64)
    K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1.0]])
    # Horizon line coefficients (a, b, c) = K^-T g, from the docstring formula.
    a, b, c = np.linalg.inv(K).T @ g

    if abs(b) > 1e-9:  # Not a vertical line: solve for v at the left and right edges.
        v_left, v_right = -c / b, -(a * (width - 1) + c) / b
        if max(abs(v_left), abs(v_right)) < 1e6:
            cv2.line(out, (0, int(round(v_left))), (width - 1, int(round(v_right))), color, 2)

    # Down arrow: from the image center toward the projected gravity direction.
    center = np.array([width / 2, height / 2])
    # Direction gravity points in the image: its x, y parts scaled by the focal lengths.
    step = np.array([intrinsics.fx * g[0], intrinsics.fy * g[1]])
    if np.linalg.norm(step) > 1e-9:
        tip = center + step / np.linalg.norm(step) * 0.15 * height
        cv2.arrowedLine(out, tuple(int(x) for x in center), tuple(int(x) for x in tip), color, 2, tipLength=0.25)
    return out


def draw_ground_grid(image, geometry, config: dict, opacity: float = 1.0,
                     half_size_m: float = 30.0, color=(255, 60, 60)):
    """Draw a fixed grid of squares on the snow. Step 2.5.

    The lines are fixed in the shot's ground frame (z = 0 is the snow), so
    when the camera moves they should stay attached to the same patch of snow.
    Each line is sampled densely so that the part behind the camera can be
    dropped while the rest is still drawn.

    If this grid slides on the snow, nothing built on top can look right.
    """
    from ..geometry.projection import camera_to_pixel, ground_to_camera

    if opacity <= 0:
        return image
    spacing = float(config["geometry"].get("grid_spacing_m", 5.0))
    height, width = image.shape[:2]
    # Snap the grid center to a multiple of spacing so lines stay fixed on the snow as the camera moves.
    center = np.round(geometry.pose.translation[:2] / spacing) * spacing
    offsets = np.arange(-half_size_m, half_size_m + spacing, spacing)
    samples = np.linspace(-half_size_m, half_size_m, 120)

    layer = image.copy()
    for along_x in (True, False):
        for line_offset in offsets:
            if along_x:
                points = np.stack([center[0] + samples, np.full_like(samples, center[1] + line_offset)], axis=1)
            else:
                points = np.stack([np.full_like(samples, center[0] + line_offset), center[1] + samples], axis=1)
            points_ground = np.column_stack([points, np.zeros(len(points))])
            pixels, valid = camera_to_pixel(ground_to_camera(points_ground, geometry.pose), geometry.intrinsics)
            # Drop points that project absurdly far out, which happens just in front of the camera.
            on_screen = valid & (np.abs(pixels[:, 0]) < 4 * width) & (np.abs(pixels[:, 1]) < 4 * height)
            for a in range(len(pixels) - 1):
                if on_screen[a] and on_screen[a + 1]:
                    p, q = pixels[a].round().astype(int), pixels[a + 1].round().astype(int)
                    cv2.line(layer, tuple(int(v) for v in p), tuple(int(v) for v in q), color, 2, cv2.LINE_AA)
    blended = (1 - opacity) * image.astype(np.float32) + opacity * layer.astype(np.float32)
    return blended.round().astype(np.uint8)


def write_debug_video(frames, output_path: str, fps: float) -> int:
    """Write RGB frames to a video file and return how many were written. Step 1.3.

    Accepts any iterable of same-sized RGB images, so frames can be streamed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    frame_size = None
    written = 0
    try:
        for image in frames:
            if writer is None:
                height, width = image.shape[:2]
                frame_size = (width, height)
                # FourCC (four-character code) picks the codec; mp4v writes a basic MPEG-4 file.
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer for {output_path}")
            if image.shape[:2] != (height, width):
                raise ValueError("Every frame must be the same size")
            # OpenCV writes BGR, so convert from the project's RGB.
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            written += 1
    finally:
        if writer is not None:
            writer.release()
    return written
