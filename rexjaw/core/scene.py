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
LENS_DYNAMIC = ("off", "focal", "focus", "focal_focus")
PROXIES = ("off", "1:2", "1:4", "1:8")
IMAGE_TYPES = ("auto", "openexr", "dpx", "cineon", "tiff", "jpeg", "png", "sxr")
EXR_IMPORT = ("display_window", "data_window")
SXR_IMPORT = ("left", "right")
GRID_COLORS = ("white", "red", "green", "blue", "yellow", "black")
SNAP_MODES = ("corner", "edge", "off")
POS_CONSTRAINTS = ("none", "fixed", "nodal", "line", "plane")
CONSTRAINT_AXES = ("x", "y", "z")
FOCAL_MODES = ("fixed", "animated", "from_lens")
SYNC_MODES = ("independent", "primary", "secondary")
SYNC_CONSTRAINTS = ("none", "position", "rotation", "position_rotation")
STEREO_MODES = ("mono", "primary", "secondary")
STEREO_POLICIES = ("parallel", "converged", "free")
STEREO_SIDES = ("left", "right")
MASK_TYPES = ("auto", "alpha", "luma")
POINT_3D_COLORS = (
    "same", "red", "green", "blue", "yellow", "black", "white", "gray",
    "purple", "cyan", "light_red", "light_green", "light_blue",
)
TRIANGULATION = ("default", "strict", "loose")
POINT_VALID = ("inside_fov", "inside_frame", "always")
POSTFILTER_MODES = ("off", "smooth", "fourier", "median")
OVERALL_MOTION = ("off", "three_points")
MESH_PROXY = ("off", "bounding_box", "points")
TEXTURE_MAPPING = ("none", "uv", "camera_projection")
CULLING = ("off", "back", "front")
ACTIVE_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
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
        AttrSpec("dynamic_mode", "Dynamic Lens Distortion", "enum", group="Lens", choices=LENS_DYNAMIC),
    )

    model: str = "none"
    focal_mm: float = 35.0
    focus_m: float = 10.0
    center_offset: tuple[float, float] = (0.0, 0.0)
    squeeze: float = 1.0
    dynamic_mode: str = "focal_focus"  # off | focal | focus | focal_focus: what dynamic tables follow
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
        AttrSpec("fps", "Frame rate", "float", "", "Footage", minimum=0.1, maximum=1000, decimals=2),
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
        AttrSpec("ic_chroma", "Chroma Key", "str", group="Image controls", hidden=True),
        AttrSpec("ic_chroma_tol", "Chroma Key Tolerance", "float", group="Image controls", minimum=0.001,
                 maximum=2.0, hidden=True),
        AttrSpec("ic_chroma_on", "Chroma Key Enabled", "bool", group="Image controls", hidden=True),
        AttrSpec("ic_chroma_invert", "Chroma Key Mask Inverted", "bool", group="Image controls", hidden=True),
        AttrSpec("ic_chroma_contrast", "Chroma Key Contrast", "float", group="Image controls", minimum=0.0,
                 maximum=1.0, hidden=True),
        AttrSpec("enabled", "Camera Enabled", "bool", group="Camera"),
        AttrSpec("weight", "Weight", "float", group="Camera", minimum=0.0, maximum=1000.0, decimals=4),
        AttrSpec("calc_range_on", "Frame Range Calculation", "bool", group="Camera"),
        AttrSpec("calc_range", "Frame Range", "vec2", group="Camera", decimals=0),
        AttrSpec("proxy", "Proxy Footage", "enum", group="Footage", choices=PROXIES),
        AttrSpec("footage_pattern", "Pattern", "str", group="Footage", readonly=True),
        AttrSpec("frame_step", "Step", "int", group="Footage", minimum=1, maximum=1000),
        AttrSpec("frame_number_base", "First Frame is Frame", "int", group="Footage", minimum=-1e7, maximum=1e7),
        AttrSpec("shutter_angle", "Shutter Angle", "float", "", "Footage", minimum=0.0, maximum=360.0, decimals=2),
        AttrSpec("image_type", "Image Type", "enum", group="Footage", choices=IMAGE_TYPES),
        AttrSpec("exr_import", "OpenEXR Import", "enum", group="Footage", choices=EXR_IMPORT),
        AttrSpec("sxr_import", "SXR Import", "enum", group="Footage", choices=SXR_IMPORT),
        AttrSpec("bw_points", "Black/White", "vec2", group="8 Bit", decimals=3),
        AttrSpec("gamma_8bit", "Gamma", "float", group="8 Bit", minimum=0.05, maximum=10.0),
        AttrSpec("softclip", "Softclip", "float", group="8 Bit", minimum=0.0, maximum=1.0),
        AttrSpec("llc_enabled", "Long-Lat Conversion", "bool", group="Long-Lat"),
        AttrSpec("llc_resolution", "Resolution", "vec2", "px", "Long-Lat", decimals=0),
        AttrSpec("llc_hangle", "Horizontal Angle", "float", "deg", "Long-Lat", minimum=1.0, maximum=360.0),
        AttrSpec("focal_mode", "Focal Length", "enum", group="Lens", choices=FOCAL_MODES),
        AttrSpec("focus_mode", "Focus Distance", "enum", group="Lens", choices=FOCAL_MODES),
        AttrSpec("grid_color", "Grid Color", "enum", group="Distortion Grid", choices=GRID_COLORS),
        AttrSpec("grid_columns", "Number of Columns", "int", group="Distortion Grid", minimum=2, maximum=200),
        AttrSpec("grid_rows", "Number of Rows", "int", group="Distortion Grid", minimum=2, maximum=200),
        AttrSpec("snap_mode", "Matrix Snapping Mode", "enum", group="Distortion Grid", choices=SNAP_MODES),
        AttrSpec("snap_noise", "Snapping Noise Limit", "float", group="Distortion Grid", minimum=0.0, maximum=1.0),
        AttrSpec("pos_constraint", "Positional Camera Constraint", "enum", group="Constraints",
                 choices=POS_CONSTRAINTS),
        AttrSpec("constraint_axis", "Constraint Orientation", "enum", group="Constraints", choices=CONSTRAINT_AXES),
        AttrSpec("force_path_y", "Force Camera Path to Y", "bool", group="Constraints"),
        *(AttrSpec(f"lock_{c}", f"Lock {c[1].upper()} {'Position' if c[0] == 't' else 'Rotation'} Channel",
                   "bool", group="Constraints") for c in ACTIVE_CHANNELS),
        AttrSpec("at_points", "Active Points/Frame", "int", group="Autotracking", minimum=1, maximum=5000),
        AttrSpec("at_min_length", "Minimum Track Length", "int", group="Autotracking", minimum=2, maximum=1e6),
        AttrSpec("at_interval", "Search Interval", "int", group="Autotracking", minimum=1, maximum=1000),
        AttrSpec("at_search_pct", "Search Area Size (%)", "float", group="Autotracking", minimum=0.5, maximum=50),
        AttrSpec("at_pattern_pct", "Pattern Size (%)", "float", group="Autotracking", minimum=0.2, maximum=20),
        AttrSpec("at_min_dist_pct", "Minimum Distance (%)", "float", group="Autotracking", minimum=0.1, maximum=50),
        AttrSpec("at_sensitivity", "Tracking Sensitivity", "float", group="Autotracking", minimum=0.0, maximum=1.0),
        AttrSpec("at_luma", "Compensate Luminance Changes", "bool", group="Autotracking"),
        AttrSpec("spline_mask_on", "Spline Mask Enabled", "bool", group="Autotracking Masks"),
        AttrSpec("spline_mask_invert", "Invert Spline Mask", "bool", group="Autotracking Masks"),
        AttrSpec("image_mask_on", "Image Mask Enabled", "bool", group="Autotracking Masks"),
        AttrSpec("image_mask_invert", "Invert Image Mask", "bool", group="Autotracking Masks"),
        AttrSpec("mask_footage", "Mask Footage", "str", group="Autotracking Masks"),
        AttrSpec("mask_start", "Start", "int", group="Autotracking Masks", minimum=-1e7, maximum=1e7),
        AttrSpec("mask_end", "End", "int", group="Autotracking Masks", minimum=-1e7, maximum=1e7),
        AttrSpec("mask_step", "Step", "int", group="Autotracking Masks", minimum=1, maximum=1000),
        AttrSpec("mask_type", "Image Type", "enum", group="Autotracking Masks", choices=MASK_TYPES),
        AttrSpec("sync_mode", "Camera is", "enum", group="Synchronization", choices=SYNC_MODES),
        AttrSpec("sync_constraints", "Constraints", "enum", group="Synchronization", choices=SYNC_CONSTRAINTS),
        AttrSpec("mirror_points", "Mirror Points", "bool", group="Synchronization"),
        AttrSpec("adjust_timeshift", "Adjust Timeshift", "bool", group="Synchronization"),
        AttrSpec("stereo_mode", "Camera is", "enum", group="Stereo", choices=STEREO_MODES),
        AttrSpec("stereo_policy", "Rotation Policy", "enum", group="Stereo", choices=STEREO_POLICIES),
        AttrSpec("stereo_side", "Orientation", "enum", group="Stereo", choices=STEREO_SIDES),
        AttrSpec("vertical_shift", "Vertical Shift", "float", group="Stereo", decimals=4),
        AttrSpec("depth_shift", "Depth Shift", "float", group="Stereo", decimals=4),
        AttrSpec("rs_adjust", "Adjust", "bool", group="Sensor"),
        AttrSpec("rs_content_distance", "Content Distance", "float", group="Sensor", minimum=0.0, maximum=1e9),
        AttrSpec("ic_enabled", "Image Controls", "enum", group="Image controls", choices=("on", "off")),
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
    ic_chroma: str = ""               # chroma key picks "+r,g,b;-r,g,b" (core/image_controls.py), "" off
    ic_chroma_tol: float = 0.15
    ic_chroma_on: bool = True
    ic_chroma_invert: bool = False
    ic_chroma_contrast: float = 0.0
    ic_color_on: bool = True          # 3DE's per-section switches
    ic_curves_on: bool = False
    ic_blur_on: bool = True
    rootframe_a: int = NO_FRAME       # NO_FRAME: the calc picks its start frames itself
    rootframe_b: int = NO_FRAME
    enabled: bool = True              # off: left out of the calc
    weight: float = 1.0               # weight of this camera's tracks in the calc
    calc_range_on: bool = False       # calc only calc_range (camera frames)
    calc_range: tuple[float, float] = (0.0, 0.0)     # (0, 0): the camera's whole range
    proxy: str = "off"                # display at 1:2 / 1:4 / 1:8
    frame_step: int = 1               # playback / tracking step
    frame_number_base: int = 0        # the number the first frame is shown as; 0 = the footage's own numbers
    shutter_angle: float = 180.0      # motion blur rendering
    image_type: str = "auto"
    exr_import: str = "display_window"
    sxr_import: str = "left"
    bw_points: tuple[float, float] = (0.0, 1.0)     # 8 bit conversion of float images: black, white
    gamma_8bit: float = 1.0
    softclip: float = 0.0
    llc_enabled: bool = False         # the footage is a long-lat (equirectangular) image
    llc_resolution: tuple[float, float] = (1920.0, 1080.0)   # of the regular image it is turned into
    llc_hangle: float = 90.0
    focal_mode: str = "fixed"
    focus_mode: str = "from_lens"
    grid_color: str = "white"
    grid_columns: int = 9
    grid_rows: int = 7
    snap_mode: str = "corner"
    snap_noise: float = 0.2
    pos_constraint: str = "none"      # calc mode of this camera (none = free)
    constraint_axis: str = "y"
    force_path_y: bool = False        # camera height held at its current value
    at_points: int = 40
    at_min_length: int = 15
    at_interval: int = 10
    at_search_pct: float = 5.0
    at_pattern_pct: float = 2.0
    at_min_dist_pct: float = 5.0
    at_sensitivity: float = 0.5
    at_luma: bool = False
    spline_mask_on: bool = True
    spline_mask_invert: bool = False
    image_mask_on: bool = False
    image_mask_invert: bool = False
    mask_footage: str = ""            # image sequence: white = autotrack here (black when inverted)
    mask_start: int = 1
    mask_end: int = 100
    mask_step: int = 1
    mask_type: str = "auto"
    sync_mode: str = "independent"
    sync_constraints: str = "none"
    mirror_points: bool = False
    adjust_timeshift: bool = False
    stereo_mode: str = "mono"
    stereo_policy: str = "converged"
    stereo_side: str = "left"
    vertical_shift: float = 0.0
    depth_shift: float = 0.0
    rs_adjust: bool = False           # the calc solves the readout time
    rs_content_distance: float = 0.0  # 0: point depth; else a fixed depth for the display
    ic_enabled: str = "on"

    @property
    def footage_pattern(self) -> str:
        import os
        return os.path.basename(self.footage)

    @footage_pattern.setter
    def footage_pattern(self, _v) -> None:
        pass
    # channel -> {"type": "off"|"smooth"|"fourier"|"median", "value": 0..100}; see solve/postfilter.py
    postfilter: dict = field(default_factory=dict)
    locked_frames: dict = field(default_factory=dict)  # channel -> [[first, last], ...] (curves/frame_locks.py)


def _get_lock_tx(self) -> bool:
    return "tx" in self.locked


def _set_lock_tx(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("tx")


Camera.lock_tx = property(_get_lock_tx, _set_lock_tx)

def _get_lock_ty(self) -> bool:
    return "ty" in self.locked


def _set_lock_ty(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("ty")


Camera.lock_ty = property(_get_lock_ty, _set_lock_ty)

def _get_lock_tz(self) -> bool:
    return "tz" in self.locked


def _set_lock_tz(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("tz")


Camera.lock_tz = property(_get_lock_tz, _set_lock_tz)

def _get_lock_rx(self) -> bool:
    return "rx" in self.locked


def _set_lock_rx(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("rx")


Camera.lock_rx = property(_get_lock_rx, _set_lock_rx)

def _get_lock_ry(self) -> bool:
    return "ry" in self.locked


def _set_lock_ry(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("ry")


Camera.lock_ry = property(_get_lock_ry, _set_lock_ry)

def _get_lock_rz(self) -> bool:
    return "rz" in self.locked


def _set_lock_rz(self, on) -> None:
    (self.locked.add if on else self.locked.discard)("rz")


Camera.lock_rz = property(_get_lock_rz, _set_lock_rz)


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
        AttrSpec("color3d", "3D Point Color", "enum", group="Display", choices=POINT_3D_COLORS),
        AttrSpec("triangulation", "Triangulation Behaviour", "enum", group="Solve", choices=TRIANGULATION),
        AttrSpec("survey_radius", "Approx. Survey Radius", "float", group="Survey", minimum=0.0, maximum=1e9),
        AttrSpec("infinite", "Infinitely Distant", "bool", group="Solve"),
        AttrSpec("valid_mode", "Valid", "enum", group="Solve", choices=POINT_VALID),
        AttrSpec("mocap_zfilter", "Mocap Z-Depth Filter", "float", group="Solve", minimum=0.0, maximum=1e9),
    )

    color: str = "#ff3333"         # 3DE: new points are Red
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
    color3d: str = "green"         # colour of the 3D point in the 3D views (3DE: Green)
    triangulation: str = "default"  # strict: needs 3 cameras/views far apart; loose: any 2
    survey_radius: float = 10.0    # approximate survey: how far off the survey position may be
    infinite: bool = False         # infinitely distant (stars, horizon): direction only
    valid_mode: str = "inside_frame"  # inside_fov: FOV rectangle; always: outside the image too
    mocap_zfilter: float = 2.0     # mocap groups: smooth the depth channel (frames), 0 off


CM_PER_UNIT = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54, "ft": 30.48}


def cm_to_units(value_cm: float, units: str) -> float:
    """Project values 3DE keeps in cm (grid size, clipping planes) in scene units."""
    return float(value_cm) / CM_PER_UNIT.get(units, 1.0)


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
        AttrSpec("enabled", "Point Group Enabled", "bool", group="Group"),
        AttrSpec("auto_rootframes", "Autom. Determine Rootframes", "bool", group="Group"),
        AttrSpec("affect_synced", "Affect Calculation of Synced Cameras", "bool", group="Group"),
        AttrSpec("invert_hint", "Invert Point Cloud Hint Enabled", "bool", group="Invert"),
        AttrSpec("invert_near_id", "Near Point", "str", group="Invert", hidden=True),
        AttrSpec("invert_far_id", "Far Point", "str", group="Invert", hidden=True),
        AttrSpec("overall_motion", "Overall Motion Extraction", "enum", group="Mocap", choices=OVERALL_MOTION),
        AttrSpec("motion_point_ids", "Motion Points", "str", group="Mocap", hidden=True),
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
    enabled: bool = True           # off: left out of the calc
    auto_rootframes: bool = True
    affect_synced: bool = True
    invert_hint: bool = False      # the calc flips the point cloud so near is nearer than far
    invert_near_id: str = ""
    invert_far_id: str = ""
    overall_motion: str = "off"    # mocap: extract the motion of three points as the group's
    motion_point_ids: str = ""     # "id1 id2 id3"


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




OLD_DISPLAY = ("wireframe", "shaded", "transparent", "hidden")


def mesh_look(attrs: dict[str, Any]) -> dict[str, Any]:
    """Model attributes that still carry the Display Mode of older projects and
    scripts, turned into 3DE's Show 3D Model, Show Polygons and Alpha."""
    if "display" not in attrs:
        return attrs
    out = {k: v for k, v in attrs.items() if k != "display"}
    old = str(attrs["display"])
    if old not in OLD_DISPLAY:
        raise ValueError(f"display: {old!r} is not one of {OLD_DISPLAY}")
    if old == "hidden":
        return {**out, "visible": False}
    if old == "wireframe":                  # it drew lines only, whatever Show Polygons said
        return {**out, "visible": True, "show_polygons": False}
    if old == "transparent" and float(out.get("alpha", 1.0)) >= 0.999:
        out["alpha"] = 0.35
    return {"visible": True, "show_polygons": True, **out}


@dataclass
class Mesh(Node):
    KIND: ClassVar[str] = "mesh"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("source", "Source", "str", group="Mesh"),   # file path or "primitive:<type>"
        AttrSpec("visible", "Show 3D Model", "bool", group="Mesh"),
        AttrSpec("color", "Colour", "color", group="Mesh"),
        AttrSpec("translate", "Translate", "vec3", group="Transform", decimals=4),
        AttrSpec("rotate", "Rotate", "vec3", "deg", "Transform", decimals=3),
        AttrSpec("scale", "Scale", "vec3", group="Transform", decimals=4),
        AttrSpec("group_id", "Attached to group", "ref", group="Transform", ref_kind="group"),
        AttrSpec("survey", "Contains Survey Data", "bool", group="Mesh"),
        AttrSpec("reference_only", "Is Reference Only", "bool", group="Mesh"),
        AttrSpec("inherit_positions", "Inherit Positions From Regular Points", "bool", group="Mesh"),
        AttrSpec("performance", "Performance Rendering", "bool", group="Mesh"),
        AttrSpec("full_res", "Keep Full Resolution", "bool", group="Mesh"),
        AttrSpec("quality", "Rendering Quality", "int", group="Mesh", minimum=1, maximum=100),
        AttrSpec("proxy", "Proxy Geometry", "enum", group="Mesh", choices=MESH_PROXY),
        AttrSpec("alpha", "Alpha", "float", group="Rendering", minimum=0.0, maximum=1.0),
        AttrSpec("vertex_colors", "Per Vertex Colors", "bool", group="Rendering"),
        AttrSpec("texture_mapping", "Texture Mapping", "enum", group="Rendering", choices=TEXTURE_MAPPING),
        AttrSpec("uv_map", "UV Map", "str", group="Rendering"),
        AttrSpec("show_points", "Show Points", "bool", group="Rendering"),
        AttrSpec("show_lines", "Show Lines", "bool", group="Rendering"),
        AttrSpec("show_polygons", "Show Polygons", "bool", group="Rendering"),
        AttrSpec("hidden_lines", "Hidden Lines", "bool", group="Rendering"),
        AttrSpec("culling", "Backface Culling", "enum", group="Rendering", choices=CULLING),
        AttrSpec("snap_to_point", "Snap To Point", "bool", group="Snapping"),
        AttrSpec("snap_point_id", "Snap Point", "str", group="Snapping", hidden=True),
    )

    source: str = "primitive:cube"
    visible: bool = True
    color: str = "#5ac8fa"
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    group_id: str = ""
    survey: bool = False        # "contains survey data": its vertices are measured, it is not moved
    reference_only: bool = False   # shown, never projected on or snapped to
    inherit_positions: bool = False  # vertices named like points follow the points' solved positions
    full_res: bool = True          # off: a heavy scan is drawn lighter, and lighter still during playback
    performance: bool = False      # draw as a bounding box while the view moves
    quality: int = 100             # % of the triangles drawn
    proxy: str = "off"
    alpha: float = 1.0
    vertex_colors: bool = False
    texture_mapping: str = "none"
    uv_map: str = ""               # image file mapped through the model's UVs
    show_points: bool = False
    show_lines: bool = True
    show_polygons: bool = True
    hidden_lines: bool = True      # faces hide the lines behind them (plate and 3D views)
    culling: str = "off"
    snap_to_point: bool = False    # the model's origin follows a point
    snap_point_id: str = ""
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
        AttrSpec("point_finetune", "Point Finetuning", "int", "Passes", group="Calculation Settings", minimum=0, maximum=1000),
        AttrSpec("min_end_finetune", "Minimum End Finetuning", "int", "Passes", group="Calculation Settings",
                 minimum=0, maximum=10000),
        AttrSpec("max_end_finetune", "Maximum End Finetuning", "int", "Passes", group="Calculation Settings",
                 minimum=1, maximum=10000),
        AttrSpec("zoom_end_finetune", "Max. Zoom Curve End Finetuning", "int", "Passes", group="Calculation Settings",
                 minimum=1, maximum=10000),
        AttrSpec("grid_size", "Grid Size", "float", "cm", group="3D Rendering Settings", minimum=0.0, maximum=1e9),
        AttrSpec("clip_near_lineup", "Near Clipping Plane (F1/F5)", "float", "cm", group="3D Rendering Settings",
                 minimum=1e-6, maximum=1e9, decimals=4),
        AttrSpec("clip_far_lineup", "Far Clipping Plane (F1/F5)", "float", "cm", group="3D Rendering Settings",
                 minimum=1e-3, maximum=1e12),
        AttrSpec("clip_near_3d", "Near Clipping Plane (F6)", "float", "cm", group="3D Rendering Settings",
                 minimum=1e-6, maximum=1e9, decimals=4),
        AttrSpec("clip_far_3d", "Far Clipping Plane (F6)", "float", "cm", group="3D Rendering Settings",
                 minimum=1e-3, maximum=1e12),
        AttrSpec("mblur_samples", "Motionblur Rendering Samples", "int", group="3D Rendering Settings",
                 minimum=2, maximum=64),
        AttrSpec("line_width", "Line Rendering Width", "float", group="3D Rendering Settings",
                 minimum=0.5, maximum=10.0),
        AttrSpec("horizon_lines", "Show Vertical Horizon Lines", "bool", group="3D Rendering Settings"),
        AttrSpec("horizon_crosses", "Show Horizon Crosses", "bool", group="3D Rendering Settings"),
    )

    name: str = "Untitled"
    units: str = "cm"
    notes: str = ""
    point_finetune: int = 2        # extra point-only passes after the calc
    min_end_finetune: int = 5      # end bundle: at least this many iterations
    max_end_finetune: int = 500    # ... and at most this many
    zoom_end_finetune: int = 1000   # end bundle iterations when a zoom curve is solved
    grid_size: float = 10.0        # 3D grid size in scene units, 0 = automatic
    clip_near_lineup: float = 10.0
    clip_far_lineup: float = 1e5
    clip_near_3d: float = 10.0
    clip_far_3d: float = 1e5
    mblur_samples: int = 20
    line_width: float = 1.5
    horizon_lines: bool = True
    horizon_crosses: bool = True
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
        where = self.__dict__.get("_where")      # find() remembers each point's place
        if where is not None and point_id in where:
            gi, pi = where[point_id]
            if 0 <= gi < len(self.groups):
                g = self.groups[gi]
                if pi < len(g.points) and g.points[pi].id == point_id:
                    return g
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

    def next_point_name(self, group: "PointGroup | None" = None) -> str:
        """3DE names a new point with the next number in its point group, two
        digits at least: "01" in an empty group, "151" when it has 150 points."""
        pts = list(group.points) if group is not None else list(self.points())
        taken = {n.name for n in pts}
        i = len(pts) + 1
        while f"{i:02d}" in taken:
            i += 1
        return f"{i:02d}"

    TDE_BASE = {"lens": "lens", "group": "pgroup", "camera": "seq"}

    def tde_name(self, kind: str, base: str = "") -> str:
        """3DE's name for a new lens / point group / camera: lens#2, pgroup#3,
        seq#2 (the next number after the ones there are)."""
        base = base or self.TDE_BASE.get(kind, kind)
        taken = {n.name for n in self.iter_nodes() if n.KIND == kind}
        i = len(taken) + 1
        while f"{base}#{i}" in taken:
            i += 1
        return f"{base}#{i}"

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
            ld_(m, mesh_look(d))
            m.params = {str(k): float(v) for k, v in d.get("params", {}).items()}
            m.lineup = list(d.get("lineup", []))
            m.geometry = copy.deepcopy(dict(d.get("geometry", {})))
            proj.meshes.append(m)
        return proj
