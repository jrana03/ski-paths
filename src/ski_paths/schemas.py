"""Data contracts: the objects that move between pipeline stages.

Learning step 0.4: read this file before writing any other code.
Add fields as you need them, but keep each stage's inputs and outputs explicit.

Coordinate frames are defined in docs/ARCHITECTURE.md. Each field name or
comment states which frame it is in, because mixing frames is the most common
bug in this kind of project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import numpy as np


class SceneClass(IntEnum):
    """Project-wide pixel labels. Model-specific labels are mapped onto these."""

    OTHER = 0
    SNOW = 1
    SKY = 2
    TREE = 3
    ROCK = 4
    FENCE_OR_POLE = 5
    PERSON = 6
    OWN_BODY = 7  # The filming skier's own skis, hands and poles


class DifficultyLevel(IntEnum):
    """Beginner difficulty layers painted on the visible snow."""

    UNSEEN = 0  # Not visible to the camera: drawn without color
    GREEN = 1  # Comfortable
    YELLOW = 2  # Manageable with care
    ORANGE = 3  # Challenging
    RED = 4  # Avoid: too steep, too rough, or close to obstacles


# ----- Ingest -----------------------------------------------------------------


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass
class Frame:
    index: int
    time_s: float
    image: "np.ndarray"  # height x width x 3, RGB


@dataclass
class Shot:
    """A continuous stretch of video with no editing cuts."""

    shot_id: int
    start_frame: int
    end_frame: int  # Exclusive
    usable: bool = True  # False when shorter than min_shot_seconds


# ----- Perception ---------------------------------------------------------------


@dataclass
class CameraIntrinsics:
    """How 3D points in the camera frame map to pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    distortion: Optional["np.ndarray"] = None
    confidence: float = 0.0


@dataclass
class GravityEstimate:
    direction_camera: "np.ndarray"  # Unit 3-vector pointing down, camera frame
    confidence: float = 0.0


@dataclass
class SceneMask:
    labels: "np.ndarray"  # height x width integers from SceneClass


@dataclass
class DepthMap:
    depth_m: "np.ndarray"  # height x width, estimated meters along camera z
    scale_corrected: bool = False


@dataclass
class Detection:
    box_xyxy: "np.ndarray"  # Pixels: left, top, right, bottom
    score: float


# ----- Geometry -----------------------------------------------------------------


@dataclass
class GroundPlane:
    """Plane in the camera frame: normal . X + offset = 0."""

    normal_camera: "np.ndarray"  # Unit 3-vector pointing up out of the snow
    offset: float
    downhill_camera: "np.ndarray"  # Unit 3-vector along the plane
    slope_radians: float
    inlier_ratio: float


@dataclass
class CameraPose:
    """Transforms camera-frame points into the ground frame for one frame."""

    rotation: "np.ndarray"  # 3 x 3
    translation: "np.ndarray"  # 3-vector, meters
    tracking_quality: float = 0.0


@dataclass
class GeometryFrame:
    """All the geometry a later stage needs for one frame."""

    frame_index: int
    intrinsics: CameraIntrinsics
    ground: GroundPlane
    pose: CameraPose
    scale: float


# ----- Skiers -------------------------------------------------------------------


@dataclass
class Track:
    """One skier followed through a shot, in pixels."""

    track_id: int
    frame_indices: list[int] = field(default_factory=list)
    boxes_xyxy: list["np.ndarray"] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


@dataclass
class GroundTrajectory:
    """One skier's movement in ground-frame meters."""

    track_id: int
    times_s: "np.ndarray"  # N
    xy_m: "np.ndarray"  # N x 2


@dataclass
class MotionPrediction:
    """A predicted future with uncertainty for one skier."""

    track_id: int
    times_s: "np.ndarray"  # T seconds into the future, absolute shot time
    mean_xy_m: "np.ndarray"  # T x 2
    covariance_xy: "np.ndarray"  # T x 2 x 2


# ----- Terrain ------------------------------------------------------------------


@dataclass
class TerrainGrid:
    """A local bird's-eye map of the slope ahead of the skier.

    Rows run forward (the way the camera faces), columns run to the right.
    Cell (r, c) is centered at origin + r * cell_size * forward + c * cell_size * right,
    where right = (forward_y, -forward_x) in the ground frame.
    """

    origin_xy_m: "np.ndarray"  # Ground-frame center of cell (0, 0)
    forward_xy: "np.ndarray"  # Ground-frame unit 2-vector along the rows
    cell_size_m: float
    static_obstacle: "np.ndarray"  # rows x cols boolean: tree, rock or fence
    observed: "np.ndarray"  # rows x cols boolean: did the camera see this cell?
    clearance_m: "np.ndarray"  # rows x cols distance to nearest static obstacle
    slope_radians: float  # Overall slope from the ground plane
    downhill_xy: "np.ndarray"  # Ground-frame unit 2-vector
    # Filled in step 3.2; None until then
    cell_slope_radians: Optional["np.ndarray"] = None  # rows x cols
    cell_roughness_m: Optional["np.ndarray"] = None  # rows x cols


@dataclass
class TerrainDifficulty:
    """Beginner difficulty for each cell of a TerrainGrid."""

    levels: "np.ndarray"  # rows x cols integers from DifficultyLevel
    reasons: dict[str, "np.ndarray"] = field(default_factory=dict)  # For debugging
    # Step 3.4: frames in a row each cell has looked easier than it is shown
    easier_streak: Optional["np.ndarray"] = None  # rows x cols integers


# ----- Avoidance ----------------------------------------------------------------


@dataclass
class TravelCorridor:
    """Where the filming skier will be over the next few seconds if nothing changes."""

    times_s: "np.ndarray"  # N, absolute shot time at each centerline point
    centerline_xy_m: "np.ndarray"  # N x 2, ground frame
    half_width_m: float
    speed_ms: float  # Approximate: speed comes from camera motion and scale


@dataclass
class Hazard:
    """Something the filming skier would hit or pass too close to."""

    kind: str  # "static" (tree, rock, fence) or "skier"
    xy_m: "np.ndarray"  # Ground-frame center at the moment of closest approach
    radius_m: float  # Its size plus a safety margin, larger when uncertain
    time_to_reach_s: float  # Seconds until the filming skier gets there
    track_id: Optional[int] = None  # Set for skiers


@dataclass
class DetourArrow:
    """Which way to go around the most urgent hazard."""

    side: str  # "left" or "right", as seen by the filming skier
    xy_m: "np.ndarray"  # N x 2 ground-frame points from the skier, around the hazard and back
    hazard: Hazard
    times_s: Optional["np.ndarray"] = None  # N, absolute shot time the skier would reach each point


# ----- Output -------------------------------------------------------------------


@dataclass
class ConfidenceReport:
    overall: float
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class OverlayFrame:
    """Everything the renderer needs to draw one frame.

    Every layer is optional, so a frame can show only what was estimated well.
    """

    frame: Frame
    geometry: Optional[GeometryFrame]
    scene_mask: Optional[SceneMask] = None  # Keeps colors off trees, people and the skier's own body
    grid: Optional[TerrainGrid] = None
    difficulty: Optional[TerrainDifficulty] = None
    active_tracks: list[Track] = field(default_factory=list)
    predictions: list[MotionPrediction] = field(default_factory=list)
    hazards: list[Hazard] = field(default_factory=list)
    detour: Optional[DetourArrow] = None  # Only when something is in the way
    corridor: Optional[TravelCorridor] = None  # Where the filming skier is heading (Milestone 6)
    confidence: Optional[ConfidenceReport] = None
