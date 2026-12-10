"""Scene exports to other packages.  No Qt in this package.

    from rexjaw.core.export import ExportOptions, export_scene, FORMATS
    result = export_scene(session.project, "maya", "shot.ma", ExportOptions(units="cm"))
    print(result.files)

Every format writes from one `Snapshot` (rexjaw.core.export.scene_eval), so
camera values are identical across targets.  Writers are pure functions of
the project and the options: the same inputs give byte-identical files, which
is what lets the command line and the Export dialog be compared in tests.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from rexjaw.core.scene import Project

__all__ = ["ExportOptions", "ExportResult", "ExportFormat", "FORMATS", "export_scene",
           "get_format", "register_format"]


@dataclass
class ExportOptions:
    """What to export and how.  Every field has a sensible default.

    camera_ids:   cameras to export (ids or names); empty = all cameras.
    first, last:  shot frame range; None = the first camera's range.
    frame_shift:  added to every frame written (e.g. 1000 to start a 1-based
                  shot at 1001 in the target).
    units:        target units (mm cm m in ft); "" = the format's default
                  (`ExportFormat.default_units`), or the scene units.
    scale:        extra scene scale multiplied into every length.
    plate_path:   plate shown behind the camera; "" = the camera footage.
                  Use an undistorted render here together with `overscan`.
    overscan:     (x, y) size factor of that plate relative to the original
                  plate; the filmback grows by the same factor so the camera
                  still lines up.
    resolution:   (w, h) plate size; None = read it from the footage.
    stmap_path:   Nuke: undistort STMap EXR (#### allowed) for the STMap route.
    ld_profile:   Nuke: JSON file mapping our lens models to the installed
                  lens-distortion plugin's node class and knob names.
    """

    camera_ids: list[str] = field(default_factory=list)
    first: int | None = None
    last: int | None = None
    frame_shift: int = 0
    units: str = ""
    scale: float = 1.0
    plate_path: str = ""
    overscan: tuple[float, float] = (1.0, 1.0)
    resolution: tuple[int, int] | None = None
    include_points: bool = True
    include_groups: bool = True
    include_meshes: bool = True
    solved_only: bool = False
    shot_name: str = ""
    stmap_path: str = ""
    redistort_stmap_path: str = ""
    ld_profile: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["overscan"] = list(self.overscan)
        d["resolution"] = list(self.resolution) if self.resolution else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ExportOptions":
        o = cls()
        for k, v in (d or {}).items():
            if hasattr(o, k):
                if k == "overscan" and v is not None:
                    v = (float(v[0]), float(v[1]))
                if k == "resolution" and v:
                    v = (int(v[0]), int(v[1]))
                setattr(o, k, v)
        return o


@dataclass
class ExportResult:
    files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"wrote {f}" for f in self.files] + [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


@dataclass
class ExportFormat:
    name: str                 # id used by the CLI: maya, nuke, ...
    label: str                # menu text
    extension: str            # main file extension
    default_units: str        # "" = scene units
    writer: Callable[..., ExportResult]
    description: str = ""


FORMATS: dict[str, ExportFormat] = {}


def register_format(fmt: ExportFormat) -> ExportFormat:
    FORMATS[fmt.name] = fmt
    return fmt


def get_format(name: str) -> ExportFormat:
    _load_writers()
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown export format {name!r}; choose from {sorted(FORMATS)}") from None


def formats() -> list[ExportFormat]:
    _load_writers()
    return list(FORMATS.values())


def _load_writers() -> None:
    from rexjaw.core.export import (  # noqa: F401  (registering imports)
        apps,
        blender,
        fbx,
        flame,
        houdini,
        maya,
        nuke,
        tde,
        tracks2d,
        usd,
    )


def export_scene(project: Project, fmt: str, path: str | os.PathLike,
                 options: ExportOptions | None = None) -> ExportResult:
    """Write `project` in format `fmt` to `path`.  Returns the files written."""
    from rexjaw.core.export.scene_eval import build_snapshot

    f = get_format(fmt)
    opts = ExportOptions.from_dict((options or ExportOptions()).to_dict())
    if not opts.units:
        opts.units = f.default_units or project.units
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snap = build_snapshot(project, opts)
    return f.writer(snap, path)


def save_preset(path: str | os.PathLike, fmt: str, options: ExportOptions) -> None:
    Path(path).write_text(json.dumps({"format": fmt, "options": options.to_dict()}, indent=2))


def load_preset(path: str | os.PathLike) -> tuple[str, ExportOptions]:
    d = json.loads(Path(path).read_text())
    return d["format"], ExportOptions.from_dict(d.get("options", {}))
