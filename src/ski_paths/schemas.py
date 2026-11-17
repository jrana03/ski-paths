"""Data contracts: the objects that move between pipeline stages.

Learning step 0.4: read this file before writing any other code.
Add fields as you need them, but keep each stage's inputs and outputs explicit.

Coordinate frames are defined in docs/ARCHITECTURE.md. Each field name or
comment states which frame it is in, because mixing frames is the most common
bug in this kind of project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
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


class SkiStyle(str, Enum):
    MAX_SPEED = "max_speed"
    CARVING = "carving"
    BEGINNER = "beginner"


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


# ----- Planning -----------------------------------------------------------------


@dataclass
class TerrainGrid:
    """A local bird's-eye map of the slope ahead of the skier."""

    origin_xy_m: "np.ndarray"  # Ground-frame position of cell (0, 0)
    cell_size_m: float
    static_obstacle: "np.ndarray"  # rows x cols boolean
    observed: "np.ndarray"  # rows x cols boolean: did the camera see this cell?
    clearance_m: "np.ndarray"  # rows x cols distance to nearest static obstacle
    slope_radians: float
    downhill_xy: "np.ndarray"  # Ground-frame unit 2-vector


@dataclass
class PlannedPath:
    style: SkiStyle
    times_s: "np.ndarray"  # N
    xy_m: "np.ndarray"  # N x 2, ground frame
    speed_ms: "np.ndarray"  # N


# ----- Output -------------------------------------------------------------------


@dataclass
class ConfidenceReport:
    overall: float
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class OverlayFrame:
    """Everything the renderer needs to draw one frame."""

    frame: Frame
    geometry: Optional[GeometryFrame]
    path: Optional[PlannedPath]
    active_tracks: list[Track] = field(default_factory=list)
    predictions: list[MotionPrediction] = field(default_factory=list)
    confidence: Optional[ConfidenceReport] = None
