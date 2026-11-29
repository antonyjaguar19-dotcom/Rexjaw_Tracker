"""Scene model: project, cameras, lenses, point groups, points.

Every editable value on a node is described by an AttrSpec, so the attribute
editor and the SetAttr command can work on any node without special cases.
Pure Python and NumPy; no Qt.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator

import numpy as np

SCHEMA_VERSION = 1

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
SURVEY_KINDS = ("free", "approximate", "exact")
ROTATION_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
UNITS = ("mm", "cm", "m", "in", "ft")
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


@dataclass
class Node:
    KIND: ClassVar[str] = "node"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = ()

    id: str = field(default_factory=new_id)
    name: str = ""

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


@dataclass
class Camera(Node):
    KIND: ClassVar[str] = "camera"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("lens_id", "Lens", "ref", group="Camera", ref_kind="lens"),
        AttrSpec("footage", "Footage", "str", group="Footage"),
        AttrSpec("input_colorspace", "Colour space", "colorspace", group="Footage"),
        AttrSpec("layer", "EXR layer", "layer", group="Footage"),
        AttrSpec("first_frame", "First frame", "int", group="Footage", minimum=-1e7, maximum=1e7),
        AttrSpec("last_frame", "Last frame", "int", group="Footage", minimum=-1e7, maximum=1e7),
        AttrSpec("fps", "Frame rate", "float", "fps", "Footage", minimum=0.1, maximum=1000),
        AttrSpec("frame_offset", "Sync offset", "int", "frames", "Footage", minimum=-1e6, maximum=1e6),
        AttrSpec("filmback", "Filmback", "vec2", "mm", "Sensor", decimals=3),
        AttrSpec("pixel_aspect", "Pixel aspect", "float", "", "Sensor", minimum=0.1, maximum=4.0),
        AttrSpec("rolling_shutter", "Rolling shutter", "bool", group="Sensor"),
        AttrSpec("rs_readout", "Readout time", "float", "frame", "Sensor", minimum=0.0, maximum=1.0, decimals=4),
        # Image controls: viewing and tracking aids, never applied to the source files.
        AttrSpec("ic_exposure", "Exposure", "float", "stops", "Image controls", minimum=-20, maximum=20, hidden=True),
        AttrSpec("ic_gamma", "Gamma", "float", "", "Image controls", minimum=0.05, maximum=10, hidden=True),
        AttrSpec("ic_contrast", "Contrast", "float", "", "Image controls", minimum=0.0, maximum=10, hidden=True),
        AttrSpec("ic_saturation", "Saturation", "float", "", "Image controls", minimum=0.0, maximum=10, hidden=True),
        AttrSpec("ic_sharpen", "Sharpen", "float", "", "Image controls", minimum=0.0, maximum=5, hidden=True),
        AttrSpec("ic_channel", "Channel", "enum", group="Image controls", choices=CHANNELS, hidden=True),
        AttrSpec("ic_invert", "Invert", "bool", group="Image controls", hidden=True),
    )

    lens_id: str = ""
    footage: str = ""
    input_colorspace: str = ""
    layer: str = ""
    first_frame: int = 1
    last_frame: int = 100
    fps: float = 24.0
    frame_offset: int = 0
    filmback: tuple[float, float] = (36.0, 24.0)
    pixel_aspect: float = 1.0
    rolling_shutter: bool = False
    rs_readout: float = 0.0
    ic_exposure: float = 0.0
    ic_gamma: float = 1.0
    ic_contrast: float = 1.0
    ic_saturation: float = 1.0
    ic_sharpen: float = 0.0
    ic_channel: str = "rgb"
    ic_invert: bool = False


@dataclass
class Track2D:
    """2D track of one point in one camera. Pixel coordinates, top-left origin."""

    frames: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    valid: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, np.int32).reshape(-1)
        self.xy = np.asarray(self.xy, np.float64).reshape(-1, 2)
        self.valid = np.asarray(self.valid, bool).reshape(-1)
        if not (len(self.frames) == len(self.xy) == len(self.valid)):
            raise ValueError("Track2D arrays must have the same length")

    def copy(self) -> "Track2D":
        return Track2D(self.frames.copy(), self.xy.copy(), self.valid.copy())

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Track2D)
            and np.array_equal(self.frames, other.frames)
            and np.array_equal(self.xy, other.xy)
            and np.array_equal(self.valid, other.valid)
        )


@dataclass
class Point(Node):
    KIND: ClassVar[str] = "point"
    ATTRS: ClassVar[tuple[AttrSpec, ...]] = (
        _NAME,
        AttrSpec("color", "Colour", "color", group="Display"),
        AttrSpec("weight", "Weight", "float", group="Solve", minimum=0.0, maximum=100.0),
        AttrSpec("passive", "Passive", "bool", group="Solve"),
        AttrSpec("survey", "Survey", "enum", group="Survey", choices=SURVEY_KINDS),
        AttrSpec("survey_pos", "Survey position", "vec3", group="Survey", decimals=4),
    )

    color: str = "#ffcc33"
    weight: float = 1.0
    passive: bool = False
    survey: str = "free"
    survey_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tracks: dict[str, Track2D] = field(default_factory=dict)  # camera id -> track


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
    )

    kind: str = "object"
    camera_id: str = ""
    pivot_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pivot_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_order: str = "ZXY"
    pivot_parent_id: str = ""
    points: list[Point] = field(default_factory=list)


NODE_TYPES: dict[str, type[Node]] = {c.KIND: c for c in (Lens, Camera, PointGroup, Point)}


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

    # ----------------------------------------------------------------- lookup

    def iter_nodes(self) -> Iterator[Node]:
        yield self
        yield from self.lenses
        yield from self.cameras
        for g in self.groups:
            yield g
            yield from g.points

    def find(self, node_id: str) -> Node:
        for n in self.iter_nodes():
            if n.id == node_id:
                return n
        raise KeyError(f"no node with id {node_id!r}")

    def try_find(self, node_id: str) -> Node | None:
        try:
            return self.find(node_id)
        except KeyError:
            return None

    def container(self, kind: str, parent_id: str = "") -> list:
        """The list a node of `kind` lives in. Points live in their group."""
        if kind == "lens":
            return self.lenses
        if kind == "camera":
            return self.cameras
        if kind == "group":
            return self.groups
        if kind == "point":
            group = self.find(parent_id)
            if not isinstance(group, PointGroup):
                raise KeyError(f"{parent_id!r} is not a point group")
            return group.points
        raise KeyError(f"nodes of kind {kind!r} have no container")

    def locate(self, node_id: str) -> tuple[list, int, str]:
        """(container list, index, parent id) of a node. Parent id is '' at top level."""
        for lst in (self.lenses, self.cameras, self.groups):
            for i, n in enumerate(lst):
                if n.id == node_id:
                    return lst, i, ""
        for g in self.groups:
            for i, p in enumerate(g.points):
                if p.id == node_id:
                    return g.points, i, g.id
        raise KeyError(f"no node with id {node_id!r}")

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

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict. Track arrays are left out; project_io stores them."""
        def group_dict(g: PointGroup) -> dict[str, Any]:
            d = g.attr_dict()
            d["points"] = [p.attr_dict() | {"tracks": sorted(p.tracks)} for p in g.points]
            return d

        d = self.attr_dict()
        d["schema"] = SCHEMA_VERSION
        d["lenses"] = [l.attr_dict() | {"distortion": dict(l.distortion)} for l in self.lenses]
        d["cameras"] = [c.attr_dict() for c in self.cameras]
        d["groups"] = [group_dict(g) for g in self.groups]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        schema = int(data.get("schema", 0))
        if schema > SCHEMA_VERSION:
            raise ValueError(
                f"project was written by a newer RexJaw Tracker (schema {schema})"
            )
        proj = cls()
        proj.load_attrs(data)
        for ld in data.get("lenses", []):
            lens = Lens()
            lens.load_attrs(ld)
            lens.distortion = {str(k): float(v) for k, v in ld.get("distortion", {}).items()}
            proj.lenses.append(lens)
        for cd in data.get("cameras", []):
            cam = Camera()
            cam.load_attrs(cd)
            proj.cameras.append(cam)
        for gd in data.get("groups", []):
            g = PointGroup()
            g.load_attrs(gd)
            for pd in gd.get("points", []):
                p = Point()
                p.load_attrs(pd)
                g.points.append(p)
            proj.groups.append(g)
        return proj
