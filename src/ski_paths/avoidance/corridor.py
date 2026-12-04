"""Where is the filming skier heading? Learning step 6.1.

The ground frame has x across the hill, y downhill (at the start of the shot)
and z up out of the snow. The camera's ground-frame position is
pose.translation, so the filming skier's path is the camera's path flattened
onto the snow.
"""

from __future__ import annotations

import numpy as np

from ..schemas import TravelCorridor

CENTERLINE_STEP_M = 0.5  # Spacing of corridor points: about one terrain cell
MIN_TRACKING_QUALITY = 0.3  # Below this, camera motion is too unreliable to give a heading


def fallback_heading(geometry_frame) -> np.ndarray:
    """Direction to assume when motion cannot be measured: where the camera looks, flattened.

    The plan first said "downhill", but on real clips the estimated fall line
    can be 90 degrees off the view, which sends the corridor sideways out of
    the mapped grid. A helmet or chest camera usually faces the way the skier
    is going, and the terrain grid is built along that same direction.
    """
    from ..terrain.grid import camera_forward_xy

    return camera_forward_xy(geometry_frame.pose)


def estimate_own_motion(geometry: list, times_s, index: int, config: dict) -> tuple:
    """Return (ground position, velocity, measured) of the filming skier at frame index.

    geometry and times_s are per frame for one shot. measured is False when
    the velocity is the fallback guess (assumed speed, the way the camera faces) rather than a measurement.

    Velocity from noisy positions: differencing just the last two positions
    would amplify every wobble of the camera estimate. Instead, fit a straight
    line x(t) = x0 + v t through all positions in the last motion_window_s;
    the line's slope is the velocity, and the fit averages the noise away.

    Speed comes from camera motion times the shot's scale, so it is approximate.
    """
    settings = config["avoidance"]
    window = float(settings.get("motion_window_s", 0.6))
    min_speed = float(settings.get("min_speed_ms", 1.0))
    assumed = float(settings.get("assumed_speed_ms", min_speed))
    times_s = np.asarray(times_s, dtype=np.float64)

    now = times_s[index]
    position = np.asarray(geometry[index].pose.translation[:2], dtype=np.float64)
    recent = [i for i in range(index + 1) if now - times_s[i] <= window + 1e-9]
    quality = min(float(geometry[i].pose.tracking_quality) for i in recent)

    velocity = np.zeros(2)
    if len(recent) >= 3:
        t = times_s[recent] - now  # Times relative to now keep the numbers small
        xy = np.array([geometry[i].pose.translation[:2] for i in recent], dtype=np.float64)
        # np.polyfit with degree 1 returns (slope, intercept) for each column: slope = velocity.
        velocity = np.polyfit(t, xy, 1)[0]

    if np.linalg.norm(velocity) < min_speed or quality < MIN_TRACKING_QUALITY:
        # Too slow to trust, or the camera motion is unreliable: assume the skier keeps
        # going the way the camera faces at a typical speed (assumed_speed_ms).
        # Why not a slow speed? Time-to-reach would then be huge, and a tree would
        # only become "urgent" a few meters away. On textureless powder the
        # camera-motion estimate (step 2.4) badly undercounts distance travelled,
        # so on real clips this guess is used most of the time; arrows drawn
        # from it are faded (confidence.arrow_opacity).
        return position, fallback_heading(geometry[index]) * assumed, False
    return position, velocity, True


def build_corridor(position_xy, velocity_xy, time_s: float, config: dict) -> TravelCorridor:
    """Return the TravelCorridor the skier will cover if they keep going straight.

    The corridor is a centerline (points every 0.5 m) plus a half width. Each
    point carries the time the skier reaches it, which step 6.2 needs to
    compare against where other skiers will be at that same moment.

    It reaches lookahead_seconds ahead in time, but at least min_lookahead_m,
    so a slow skier still gets warned about the tree 10 m away.
    Starts straight; bending it with the current turn rate is a stretch goal.
    """
    settings = config["avoidance"]
    position = np.asarray(position_xy, dtype=np.float64)
    velocity = np.asarray(velocity_xy, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    if speed < 1e-6:
        speed, direction = 1e-6, np.array([0.0, 1.0])
    else:
        direction = velocity / speed

    lookahead = max(float(settings["lookahead_seconds"]) * speed, float(settings["min_lookahead_m"]))
    distances = np.arange(0.0, lookahead + 1e-9, CENTERLINE_STEP_M)
    return TravelCorridor(
        times_s=time_s + distances / speed,
        centerline_xy_m=position + distances[:, None] * direction,
        half_width_m=float(settings["corridor_half_width_m"]),
        speed_ms=speed,
    )


def corridor_direction(corridor) -> np.ndarray:
    """Unit 2-vector the (straight) corridor points along."""
    line = corridor.centerline_xy_m
    delta = line[-1] - line[0] if len(line) > 1 else np.array([0.0, 1.0])
    length = np.linalg.norm(delta)
    return delta / length if length > 1e-9 else np.array([0.0, 1.0])
