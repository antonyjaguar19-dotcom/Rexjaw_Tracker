"""Scene model: project, cameras, lenses, point groups, points.

Every editable value on a node is described by an AttrSpec, so the attribute
editor and the SetAttr command can work on any node without special cases.
Pure Python and NumPy; no Qt.
"""
from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator

import numpy as np

SCHEMA_VERSION = 2

LENS_MODELS = (
    "none",
    "classic",
    "radial_standard_deg4",
    "radial_fisheye_deg8",
    "anamorphic_standard_deg4",
    "anamorphic_deg6",
    "anamorphic_rescaled_deg4",
)
GROUP_KINDS = ("camera", "object", "mocap")
SURVEY_KINDS = ("free", "approximate", "exact", "lineup")
# "lineup" is 3DE's "Lineup Only Surveyed": the survey position is used by the
# lineup tools only (dragging points in the Lineup view, Survey Lineup); the
# calc leaves the point out. Lineup points are drawn in LINEUP_COLOR everywhere.
LINEUP_COLOR = "#ff5ad2"
ROTATION_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
UNITS = ("mm", "cm", "m", "in", "ft")
CAMERA_KINDS = ("sequence", "reference")
CHANNELS = ("rgb", "red", "green", "blue", "alpha", "luma")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class AttrSpec:
    """Describes one editable attribute of a node."""

    name: str
    label: str
    kind: str  # str | float | int | bool | enum | vec2 | vec3 | color | ref | colorspace | layer
    unit: str = ""
    group: str = "General"
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    decimals: int = 3
    readonly: bool = False
    ref_kind: str = ""  # node kind a "ref" attribute points at
    hidden: bool = False  # edited in its own panel, not in the attribute editor

    def coerce(self, value: Any) -> Any:
        """Convert a value to this attribute's stored type, or raise ValueError."""
        k = self.kind
        if k in ("str", "color", "ref", "colorspace", "layer"):
            value = str(value)
        elif k == "float":
            value = float(value)
        elif k == "int":
            value = int(value)
        elif k == "bool":
            value = bool(value)
        elif k == "enum":
            value = str(value)
            if value not in self.choices:
                raise ValueError(f"{self.name}: {value!r} is not one of {self.choices}")
        elif k in ("vec2", "vec3"):
            n = 2 if k == "vec2" else 3
            value = tuple(float(v) for v in value)
            if len(value) != n:
                raise ValueError(f"{self.name}: expected {n} values")
        else:  # pragma: no cover - programming error
            raise ValueError(f"unknown attribute kind {k}")
        if k in ("float", "int"):
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f"{self.name}: {value} is below {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"{self.name}: {value} is above {self.maximum}")
        return value


# --------------------------------------------------------------------------- nodes


def _same_opt(a, b) -> bool:
    """Optional per-key arrays are equal (None only equals None; NaN equals NaN)."""
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


class Curve:
    """Animation curve: values at integer frames, evaluated with interpolation.

    interp: "linear" | "step" | "spline" (Catmull-Rom through the keys).
    Outside the key range the curve holds its first/last value.

    Optional per-key tangents (graph editor): ``tangents`` holds one mode code
    per key (rexjaw.core.curves.tangents.MODES; 0 = "auto" follows interp) and
    ``slopes`` an (n, 2) array of [in, out] slopes per frame (NaN = automatic).
    Both are None on curves that never had a tangent edited, and a curve whose
    keys are all "auto" evaluates exactly as one without tangents.
    """

    INTERPS = ("linear", "step", "spline")

    def __init__(self, frames=(), values=(), interp: str = "linear", tangents=None, slopes=None):
        f = np.asarray(frames, np.int32).reshape(-1)
        v = np.asarray(values, np.float64).reshape(-1)
        if len(f) != len(v):
            raise ValueError("Curve frames and values must have the same length")
        if interp not in self.INTERPS:
            raise ValueError(f"interp must be one of {self.INTERPS}")
        order = np.argsort(f, kind="stable")
        f, v = f[order], v[order]
        if len(f) > 1 and np.any(np.diff(f) == 0):
            raise ValueError("Curve frames must be unique")
        self.frames, self.values, self.interp = f, v, interp
        self.tangents = None if tangents is None else np.asarray(tangents, np.int8).reshape(-1)[order]
        self.slopes = None if slopes is None else np.asarray(slopes, np.float64).reshape(-1, 2)[order]
        if self.tangents is not None and len(self.tangents) != len(f):
            raise ValueError("Curve tangents must have one entry per key")
        if self.slopes is not None and len(self.slopes) != len(f):
            raise ValueError("Curve slopes must have one row per key")

    def __len__(self) -> int:
        return len(self.frames)

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Curve) and self.interp == other.interp
                and np.array_equal(self.frames, other.frames)
                and np.array_equal(self.values, other.values)
                and _same_opt(self.tangents, other.tangents)
                and _same_opt(self.slopes, other.slopes))

    def __repr__(self) -> str:
        return f"Curve({len(self)} keys, {self.interp})"

    def copy(self) -> "Curve":
        return Curve(self.frames.copy(), self.values.copy(), self.interp,
                     None if self.tangents is None else self.tangents.copy(),
                     None if self.slopes is None else self.slopes.copy())

    def evaluate(self, frame):
        """Value at a frame (float) or at an array of frames."""
        scalar = np.ndim(frame) == 0
        x = np.atleast_1d(np.asarray(frame, np.float64))
        f, v = self.frames.astype(np.float64), self.values
        if len(f) == 0:
            out = np.full(x.shape, np.nan)
        elif len(f) == 1:
            out = np.full(x.shape, v[0])
        elif self.tangents is not None and self.tangents.any():
            from rexjaw.core.curves.tangents import evaluate as _eval_tangents

            out = _eval_tangents(f, v, self.interp, self.tangents, self.slopes, x)
        elif self.interp == "step":
            i = np.clip(np.searchsorted(f, x, side="right") - 1, 0, len(f) - 1)
            out = v[i]
        elif self.interp == "linear":
            out = np.interp(x, f, v)
        else:  # Catmull-Rom (uniform in key index, scaled by key spacing)
            xc = np.clip(x, f[0], f[-1])
            i = np.clip(np.searchsorted(f, xc, side="right") - 1, 0, len(f) - 2)
            x0, x1 = f[i], f[i + 1]
            t = (xc - x0) / (x1 - x0)
            p0 = v[np.maximum(i - 1, 0)]
            p1, p2 = v[i], v[i + 1]
            p3 = v[np.minimum(i + 2, len(v) - 1)]
            t2, t3 = t * t, t * t * t
            out = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                         + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        return float(out[0]) if scalar else out


@dataclass
class Node:
    KIND: ClassVar[str] = "node"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = ()

    id: str = field(default_factory=new_id)
    name: str = ""
    # Animated channels (see docs/CONVENTIONS.md for channel names) and the
    # channels the solver and curve filters must leave untouched.
    curves: dict[str, Curve] = field(default_factory=dict)
    locked: set[str] = field(default_factory=set)

    def value(self, channel: str, frame: float, default: float | None = None) -> float:
        """Animated value if the channel has a curve, else the static attribute."""
        c = self.curves.get(channel)
        if c is not None and len(c):
            return c.evaluate(frame)
        if default is not None:
            return default
        return float(getattr(self, channel))

    @classmethod
    def spec(cls, attr: str) -> AttrSpec:
        for s in cls.ATTRS:
            if s.name == attr:
                return s
        raise KeyError(f"{cls.KIND} has no attribute {attr!r}")

    def get(self, attr: str) -> Any:
        self.spec(attr)
        return getattr(self, attr)

    def attr_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id}
        for s in self.ATTRS:
            v = getattr(self, s.name)
            out[s.name] = list(v) if isinstance(v, tuple) else v
        return out

    def load_attrs(self, data: dict[str, Any]) -> None:
        self.id = str(data.get("id", self.id))
        for s in self.ATTRS:
            if s.name in data:
                setattr(self, s.name, s.coerce(data[s.name]))


_NAME = AttrSpec("name", "Name", "str")


@dataclass
class Lens(Node):
    KIND: ClassVar[str] = "lens"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("model", "Distortion model", "enum", group="Lens", choices=LENS_MODELS),
        AttrSpec("focal_mm", "Focal length", "float", "mm", "Lens", minimum=0.1, maximum=5000),
        AttrSpec("focus_m", "Focus distance", "float", "m", "Lens", minimum=0.01, maximum=1e6),
        AttrSpec("center_offset", "Lens centre offset", "vec2", "mm", "Lens", decimals=4),
        AttrSpec("squeeze", "Anamorphic squeeze", "float", "", "Lens", minimum=0.1, maximum=4.0),
    )

    model: str = "none"
    focal_mm: float = 35.0
    focus_m: float = 10.0
    center_offset: tuple[float, float] = (0.0, 0.0)
    squeeze: float = 1.0
    distortion: dict[str, float] = field(default_factory=dict)
    # Dynamic distortion: parameter name -> lookup table over focal and/or
    # focus distance (JSON-safe; format in rexjaw/core/lens/dynamic.py).
    dynamic: dict[str, Any] = field(default_factory=dict)


NO_FRAME = -(2 ** 31)      # an unset frame number (rootframes)


@dataclass
class Camera(Node):
    KIND: ClassVar[str] = "camera"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("kind", "Camera type", "enum", group="Camera", choices=CAMERA_KINDS),
        AttrSpec("lens_id", "Lens", "ref", group="Camera", ref_kind="lens"),
        AttrSpec("rotation_order", "Rotation order", "enum", group="Camera", choices=ROTATION_ORDERS),
        AttrSpec("stereo_partner_id", "Stereo partner", "ref", group="Camera", ref_kind="camera"),
        AttrSpec("interocular", "Interocular", "float", group="Stereo", minimum=-1e6, maximum=1e6, decimals=4),
        AttrSpec("convergence", "Convergence", "float", "deg", "Stereo", minimum=-90, maximum=90, decimals=4),
        AttrSpec("footage", "Live action footage", "str", group="Footage"),
        AttrSpec("input_colorspace", "Colour space", "colorspace", group="Footage"),
        AttrSpec("width", "Plate width", "int", "px", "Footage", minimum=0, maximum=100000),
        AttrSpec("height", "Plate height", "int", "px", "Footage", minimum=0, maximum=100000),
        AttrSpec("layer", "EXR layer", "layer", group="Footage"),
        AttrSpec("first_frame", "First frame", "int", group="Footage", minimum=-1e7, maximum=1e7),
        AttrSpec("last_frame", "Last frame", "int", group="Footage", minimum=-1e7, maximum=1e7),
        AttrSpec("fps", "Frame rate", "float", "fps", "Footage", minimum=0.1, maximum=1000),
        AttrSpec("frame_offset", "Sync offset", "int", "frames", "Footage", minimum=-1e6, maximum=1e6),
        AttrSpec("sync_rate", "Sync rate", "float", "shot frames/frame", "Footage", minimum=1e-3, maximum=1e3,
                 decimals=4),
        AttrSpec("filmback", "Filmback", "vec2", "mm", "Sensor", decimals=3),
        AttrSpec("pixel_aspect", "Pixel aspect", "float", "", "Sensor", minimum=0.1, maximum=4.0),
        AttrSpec("rolling_shutter", "Rolling shutter", "bool", group="Sensor"),
        AttrSpec("rs_readout", "Readout time", "float", "frame", "Sensor", minimum=0.0, maximum=1.0, decimals=4),
        # Image controls: viewing and tracking aids, never applied to the source files.
        AttrSpec("ic_exposure", "Exposure", "float", "stops", "Image controls", minimum=-20, maximum=20, hidden=True),
        AttrSpec("ic_gamma", "Gamma", "float", "", "Image controls", minimum=0.05, maximum=10, hidden=True),
        AttrSpec("ic_contrast", "Contrast", "float", "", "Image controls", minimum=0.0, maximum=10, hidden=True),
        AttrSpec("ic_saturation", "Saturation", "float", "", "Image controls", minimum=0.0, maximum=10, hidden=True),
        AttrSpec("ic_red", "Red", "float", "", "Image controls", minimum=-1.0, maximum=1.0, hidden=True),
        AttrSpec("ic_green", "Green", "float", "", "Image controls", minimum=-1.0, maximum=1.0, hidden=True),
        AttrSpec("ic_blue", "Blue", "float", "", "Image controls", minimum=-1.0, maximum=1.0, hidden=True),
        AttrSpec("ic_brightness", "Brightness", "float", "", "Image controls", minimum=-1.0, maximum=1.0, hidden=True),
        AttrSpec("ic_sharpen", "Sharpen", "float", "", "Image controls", minimum=-1.0, maximum=5, hidden=True),
        AttrSpec("ic_curve", "Curve", "str", group="Image controls", hidden=True),
        AttrSpec("ic_color_on", "Color Controls Enabled", "bool", group="Image controls", hidden=True),
        AttrSpec("ic_curves_on", "Curves Enabled", "bool", group="Image controls", hidden=True),
        AttrSpec("ic_blur_on", "Blur/Sharpen Enabled", "bool", group="Image controls", hidden=True),
        AttrSpec("ic_channel", "Channel", "enum", group="Image controls", choices=CHANNELS, hidden=True),
        AttrSpec("ic_invert", "Invert", "bool", group="Image controls", hidden=True),
        # 3DE's rootframes: the two frames the calc starts from (Special Frames menu)
        AttrSpec("rootframe_a", "Rootframe A", "int", group="Calc", hidden=True),
        AttrSpec("rootframe_b", "Rootframe B", "int", group="Calc", hidden=True),
    )

    kind: str = "sequence"
    lens_id: str = ""
    rotation_order: str = "ZXY"
    stereo_partner_id: str = ""
    footage: str = ""
    input_colorspace: str = ""
    width: int = 0    # plate size in pixels (display window); 0 = unknown, filled from footage
    height: int = 0
    layer: str = ""
    first_frame: int = 1
    last_frame: int = 100
    fps: float = 24.0
    frame_offset: int = 0
    sync_rate: float = 1.0       # shot frame = camera frame * sync_rate + frame_offset
    interocular: float = 6.5     # stereo rig: partner centre offset along this camera's +X
    convergence: float = 0.0     # stereo rig: partner toe-in about +Y (degrees)
    filmback: tuple[float, float] = (36.0, 24.0)
    pixel_aspect: float = 1.0
    rolling_shutter: bool = False
    rs_readout: float = 0.0
    ic_exposure: float = 0.0
    ic_gamma: float = 1.0
    ic_contrast: float = 1.0
    ic_saturation: float = 1.0
    ic_sharpen: float = 0.0           # < 0 blurs
    ic_channel: str = "rgb"
    ic_invert: bool = False
    ic_red: float = 0.0
    ic_green: float = 0.0
    ic_blue: float = 0.0
    ic_brightness: float = 0.0
    ic_curve: str = ""                # tone curve "x,y;x,y" (core/image_controls.py), "" identity
    ic_color_on: bool = True          # 3DE's per-section switches
    ic_curves_on: bool = False
    ic_blur_on: bool = True
    rootframe_a: int = NO_FRAME       # NO_FRAME: the calc picks its start frames itself
    rootframe_b: int = NO_FRAME
    # channel -> {"type": "off"|"smooth"|"fourier"|"median", "value": 0..100}; see solve/postfilter.py
    postfilter: dict = field(default_factory=dict)
    locked_frames: dict = field(default_factory=dict)  # channel -> [[first, last], ...] (curves/frame_locks.py)


@dataclass
class Track2D:
    """2D track of one point in one camera. Pixel coordinates, top-left origin.

    keyed marks frames the artist placed or confirmed by hand; tracked frames
    have keyed False. Frames are sorted and unique.
    """

    frames: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    valid: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    keyed: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, np.int32).reshape(-1)
        self.xy = np.asarray(self.xy, np.float64).reshape(-1, 2)
        self.valid = np.asarray(self.valid, bool).reshape(-1)
        n = len(self.frames)
        self.keyed = np.zeros(n, bool) if self.keyed is None else np.asarray(self.keyed, bool).reshape(-1)
        if not (n == len(self.xy) == len(self.valid) == len(self.keyed)):
            raise ValueError("Track2D arrays must have the same length")

    def copy(self) -> "Track2D":
        return Track2D(self.frames.copy(), self.xy.copy(), self.valid.copy(), self.keyed.copy())

    def at(self, frame: int) -> tuple[float, float] | None:
        """Position at a frame if tracked and valid there."""
        i = np.searchsorted(self.frames, frame)
        if i < len(self.frames) and self.frames[i] == frame and self.valid[i]:
            return float(self.xy[i, 0]), float(self.xy[i, 1])
        return None

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Track2D)
            and np.array_equal(self.frames, other.frames)
            and np.array_equal(self.xy, other.xy)
            and np.array_equal(self.valid, other.valid)
            and np.array_equal(self.keyed, other.keyed)
        )


@dataclass
class Point(Node):
    KIND: ClassVar[str] = "point"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("color", "Colour", "color", group="Display"),
        # the weight on cameras without their own settings (Point.weighting); edited per camera
        AttrSpec("weight", "Weight", "float", group="Solve", minimum=0.0, maximum=100.0, hidden=True),
        AttrSpec("passive", "Passive", "bool", group="Solve"),
        AttrSpec("survey", "Survey", "enum", group="Survey", choices=SURVEY_KINDS),
        AttrSpec("survey_pos", "Survey position", "vec3", group="Survey", decimals=4),
        AttrSpec("survey_weight", "Survey weight", "float", group="Survey", minimum=0.0, maximum=1e6),
        AttrSpec("survey_source", "Survey from", "str", group="Survey", readonly=True),
        AttrSpec("pos", "Solved position", "vec3", group="Result", decimals=4, readonly=True),
        AttrSpec("solved", "Solved", "bool", group="Result", readonly=True),
        AttrSpec("error_px", "Average error", "float", "px", "Result", decimals=3, readonly=True),
    )

    color: str = "#ffcc33"
    weight: float = 1.0
    passive: bool = False
    survey: str = "free"
    survey_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    survey_weight: float = 1.0
    survey_source: str = ""        # where the survey position came from ("projected on <model>", ...)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)   # in its group's space
    solved: bool = False
    error_px: float = 0.0
    tracks: dict[str, Track2D] = field(default_factory=dict)  # camera id -> track
    errors: dict[str, Curve] = field(default_factory=dict)    # camera id -> per-frame px error
    weighting: dict = field(default_factory=dict)  # camera id -> weight settings (track/weights.py)


def point_color(pt) -> str:
    """Display colour of a point: lineup points (survey "lineup", e.g. extracted
    from a model) always show in LINEUP_COLOR, the others in their own colour."""
    return LINEUP_COLOR if getattr(pt, "survey", "") == "lineup" else getattr(pt, "color", "#ffffff")


@dataclass
class PointGroup(Node):
    KIND: ClassVar[str] = "group"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("kind", "Group type", "enum", group="Group", choices=GROUP_KINDS, readonly=True),
        AttrSpec("camera_id", "Camera", "ref", group="Group", ref_kind="camera"),
        AttrSpec("pivot_pos", "Pivot position", "vec3", group="Pivot", decimals=4),
        AttrSpec("pivot_rot", "Pivot orientation", "vec3", "deg", "Pivot", decimals=3),
        AttrSpec("rotation_order", "Rotation order", "enum", group="Pivot", choices=ROTATION_ORDERS),
        AttrSpec("pivot_parent_id", "Pivot parent", "ref", group="Pivot", ref_kind="group"),
        AttrSpec("solve_channels", "Solved channels", "str", group="Pivot"),
    )

    kind: str = "object"
    camera_id: str = ""
    pivot_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pivot_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_order: str = "ZXY"
    pivot_parent_id: str = ""
    solve_channels: str = "tx ty tz rx ry rz"
    points: list[Point] = field(default_factory=list)
    postfilter: dict = field(default_factory=dict)   # as Camera.postfilter (object groups)
    locked_frames: dict = field(default_factory=dict)  # as Camera.locked_frames


CONSTRAINT_KINDS = (
    "distance",        # two points, value = distance in scene units
    "plane",           # three or more points lie on one plane
    "line",            # two or more points lie on one line
    "camera_height",   # camera ty stays at value
    "camera_axis",     # camera channel in extra["channel"] stays at value
    "camera_plane",    # camera centre stays on a plane (extra: normal, offset)
    "smooth",          # camera path smoothness, weight = strength
)


@dataclass
class Constraint(Node):
    KIND: ClassVar[str] = "constraint"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("kind", "Type", "enum", group="Constraint", choices=CONSTRAINT_KINDS),
        AttrSpec("enabled", "Enabled", "bool", group="Constraint"),
        AttrSpec("value", "Value", "float", group="Constraint", decimals=4),
        AttrSpec("weight", "Weight", "float", group="Constraint", minimum=0.0, maximum=1e9),
        AttrSpec("camera_id", "Camera", "ref", group="Constraint", ref_kind="camera"),
    )

    kind: str = "distance"
    enabled: bool = True
    value: float = 1.0
    weight: float = 1.0
    camera_id: str = ""
    point_ids: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


MESH_DISPLAY = ("wireframe", "shaded", "transparent", "hidden")


@dataclass
class Mesh(Node):
    KIND: ClassVar[str] = "mesh"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("source", "Source", "str", group="Mesh"),   # file path or "primitive:<type>"
        AttrSpec("display", "Display", "enum", group="Mesh", choices=MESH_DISPLAY),
        AttrSpec("color", "Colour", "color", group="Mesh"),
        AttrSpec("translate", "Translate", "vec3", group="Transform", decimals=4),
        AttrSpec("rotate", "Rotate", "vec3", "deg", "Transform", decimals=3),
        AttrSpec("scale", "Scale", "vec3", group="Transform", decimals=4),
        AttrSpec("group_id", "Attached to group", "ref", group="Transform", ref_kind="group"),
        AttrSpec("survey", "Contains Survey Data", "bool", group="Mesh"),
    )

    source: str = "primitive:cube"
    display: str = "wireframe"
    color: str = "#5ac8fa"
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    group_id: str = ""
    survey: bool = False        # "contains survey data": its vertices are measured, it is not moved
    params: dict[str, float] = field(default_factory=dict)        # primitive size etc.
    lineup: list[dict[str, Any]] = field(default_factory=list)    # lineup points on the mesh
    # vertices kept in the project (source "inline:"): {"v": [[x, y, z]...], "t": [[a, b, c]...],
    # "e": [[a, b]...]} - models made or baked by the 3D model tools
    geometry: dict[str, Any] = field(default_factory=dict)


NODE_TYPES: dict[str, type[Node]] = {
    c.KIND: c for c in (Lens, Camera, PointGroup, Point, Constraint, Mesh)
}

_TOP_LEVEL = {"lens": "lenses", "camera": "cameras", "group": "groups",
              "constraint": "constraints", "mesh": "meshes"}


@dataclass
class Project(Node):
    KIND: ClassVar[str] = "project"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("units", "Scene units", "enum", group="Project", choices=UNITS),
        AttrSpec("notes", "Notes", "str", group="Project"),
    )

    name: str = "Untitled"
    units: str = "cm"
    notes: str = ""
    lenses: list[Lens] = field(default_factory=list)
    cameras: list[Camera] = field(default_factory=list)
    groups: list[PointGroup] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    meshes: list[Mesh] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # per-feature project settings (JSON-safe)

    # ----------------------------------------------------------------- lookup

    def iter_nodes(self) -> Iterator[Node]:
        yield self
        yield from self.lenses
        yield from self.cameras
        for g in self.groups:
            yield g
            yield from g.points
        yield from self.constraints
        yield from self.meshes

    def find(self, node_id: str) -> Node:
        # Points are remembered by place. The place is checked on every use, so
        # an edit of the lists can only cost time, never give a wrong node.
        where = self.__dict__.get("_where")
        if where is not None:
            gi, pi = where.get(node_id, (-1, -1))
            if 0 <= gi < len(self.groups):
                pts = self.groups[gi].points
                if pi < len(pts) and pts[pi].id == node_id:
                    return pts[pi]
        for n in self.iter_nodes():
            if n.id == node_id:
                if n.KIND == "point":
                    self.__dict__["_where"] = {p.id: (i, j) for i, g in enumerate(self.groups)
                                               for j, p in enumerate(g.points)}
                return n
        raise KeyError(f"no node with id {node_id!r}")

    def try_find(self, node_id: str) -> Node | None:
        try:
            return self.find(node_id)
        except KeyError:
            return None

    def container(self, kind: str, parent_id: str = "") -> list:
        """The list a node of `kind` lives in. Points live in their group."""
        if kind in _TOP_LEVEL:
            return getattr(self, _TOP_LEVEL[kind])
        if kind == "point":
            group = self.find(parent_id)
            if not isinstance(group, PointGroup):
                raise KeyError(f"{parent_id!r} is not a point group")
            return group.points
        raise KeyError(f"nodes of kind {kind!r} have no container")

    def locate(self, node_id: str) -> tuple[list, int, str]:
        """(container list, index, parent id) of a node. Parent id is '' at top level."""
        for attr in _TOP_LEVEL.values():
            lst = getattr(self, attr)
            for i, n in enumerate(lst):
                if n.id == node_id:
                    return lst, i, ""
        for g in self.groups:
            for i, p in enumerate(g.points):
                if p.id == node_id:
                    return g.points, i, g.id
        raise KeyError(f"no node with id {node_id!r}")

    def group_of(self, point_id: str) -> PointGroup:
        _, _, parent = self.locate(point_id)
        return self.find(parent)  # type: ignore[return-value]

    def points(self) -> Iterator[Point]:
        for g in self.groups:
            yield from g.points

    def references_to(self, node_id: str) -> list[tuple[Node, str]]:
        """(node, attribute) pairs whose ref attribute points at node_id."""
        out = []
        for n in self.iter_nodes():
            for s in n.ATTRS:
                if s.kind == "ref" and getattr(n, s.name) == node_id:
                    out.append((n, s.name))
        return out

    def unique_name(self, kind: str, base: str) -> str:
        taken = {n.name for n in self.iter_nodes() if n.KIND == kind}
        i = 1
        while f"{base} {i}" in taken:
            i += 1
        return f"{base} {i}"

    # ------------------------------------------------------------ (de)serialize

    @staticmethod
    def _node_dict(n: Node) -> dict[str, Any]:
        d = n.attr_dict()
        if n.curves:
            d["curves"] = {ch: c.interp for ch, c in n.curves.items()}
        if n.locked:
            d["locked"] = sorted(n.locked)
        return d

    @staticmethod
    def _load_node(n: Node, d: dict[str, Any]) -> None:
        n.load_attrs(d)
        n.locked = set(d.get("locked", []))
        # curve arrays come from the sidecar; remember the interpolation now
        n.curves = {str(ch): Curve(interp=str(ip)) for ch, ip in d.get("curves", {}).items()}

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict. Track, error and curve arrays are left out; project_io stores them."""
        nd = self._node_dict

        def _extras(n) -> dict[str, Any]:
            return {k: copy.deepcopy(getattr(n, k)) for k in ("postfilter", "locked_frames") if getattr(n, k)}

        def point_dict(p: Point) -> dict[str, Any]:
            d = nd(p) | {"tracks": sorted(p.tracks), "errors": sorted(p.errors)}
            if p.weighting:
                d["weighting"] = copy.deepcopy(p.weighting)
            return d

        def group_dict(g: PointGroup) -> dict[str, Any]:
            d = nd(g) | {"points": [point_dict(p) for p in g.points]}
            return d | _extras(g)

        d = nd(self)
        d["schema"] = SCHEMA_VERSION
        d["lenses"] = [nd(l) | {"distortion": dict(l.distortion), "dynamic": copy.deepcopy(l.dynamic)}
                       for l in self.lenses]
        d["cameras"] = [nd(c) | _extras(c) for c in self.cameras]
        d["groups"] = [group_dict(g) for g in self.groups]
        d["constraints"] = [nd(c) | {"point_ids": list(c.point_ids), "extra": dict(c.extra)}
                            for c in self.constraints]
        d["meshes"] = [nd(m) | {"params": dict(m.params), "lineup": list(m.lineup)}
                       | ({"geometry": copy.deepcopy(m.geometry)} if m.geometry else {}) for m in self.meshes]
        d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        schema = int(data.get("schema", 0))
        if schema > SCHEMA_VERSION:
            raise ValueError(
                f"project was written by a newer RexJaw Tracker (schema {schema})"
            )
        ld_ = cls._load_node
        proj = cls()
        ld_(proj, data)
        proj.extra = dict(data.get("extra", {}))
        for d in data.get("lenses", []):
            lens = Lens()
            ld_(lens, d)
            lens.distortion = {str(k): float(v) for k, v in d.get("distortion", {}).items()}
            lens.dynamic = copy.deepcopy(dict(d.get("dynamic", {})))
            proj.lenses.append(lens)
        for d in data.get("cameras", []):
            cam = Camera()
            ld_(cam, d)
            cam.postfilter = copy.deepcopy(dict(d.get("postfilter", {})))
            cam.locked_frames = copy.deepcopy(dict(d.get("locked_frames", {})))
            proj.cameras.append(cam)
        for gd in data.get("groups", []):
            g = PointGroup()
            ld_(g, gd)
            g.postfilter = copy.deepcopy(dict(gd.get("postfilter", {})))
            g.locked_frames = copy.deepcopy(dict(gd.get("locked_frames", {})))
            for pd in gd.get("points", []):
                p = Point()
                ld_(p, pd)
                p.weighting = copy.deepcopy(dict(pd.get("weighting", {})))
                g.points.append(p)
            proj.groups.append(g)
        for d in data.get("constraints", []):
            c = Constraint()
            ld_(c, d)
            c.point_ids = [str(x) for x in d.get("point_ids", [])]
            c.extra = dict(d.get("extra", {}))
            proj.constraints.append(c)
        for d in data.get("meshes", []):
            m = Mesh()
            ld_(m, d)
            m.params = {str(k): float(v) for k, v in d.get("params", {}).items()}
            m.lineup = list(d.get("lineup", []))
            m.geometry = copy.deepcopy(dict(d.get("geometry", {})))
            proj.meshes.append(m)
        return proj
