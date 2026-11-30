"""Lens library: lenses saved as JSON files, shared between shots and artists.

The library is a folder in the user config dir (<config>/lenses); a lens file
can also live anywhere on disk. A file holds the lens model, its static,
animated and dynamic distortion values and the lens attributes, plus the
filmback and pixel aspect it was calibrated for (informational).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData
from rexjaw.core.scene import LENS_MODELS, Curve, Lens

FORMAT = "rexjaw-lens"
VERSION = 1
SUFFIX = ".json"
_ATTRS = ("model", "focal_mm", "focus_m", "center_offset", "squeeze")


def library_dir() -> Path:
    from rexjaw.core.config import config_dir

    d = config_dir() / "lenses"
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_filename(name: str) -> str:
    s = re.sub(r"[^\w\-. ]+", "_", name).strip(" .") or "lens"
    return s[:120]


def lens_to_dict(lens: Lens, camera=None) -> dict[str, Any]:
    d: dict[str, Any] = {"format": FORMAT, "version": VERSION, "name": lens.name}
    for a in _ATTRS:
        v = getattr(lens, a)
        d[a] = list(v) if isinstance(v, tuple) else v
    d["distortion"] = dict(lens.distortion)
    d["dynamic"] = json.loads(json.dumps(lens.dynamic))
    d["curves"] = {ch: {"frames": c.frames.tolist(), "values": c.values.tolist(), "interp": c.interp}
                   for ch, c in lens.curves.items() if ch.startswith("dist:")}
    if camera is not None:
        d["filmback_mm"] = list(camera.filmback)
        d["pixel_aspect"] = camera.pixel_aspect
    return d


def save_lens_file(lens: Lens, path: str | os.PathLike, camera=None, name: str | None = None) -> Path:
    path = Path(path)
    if path.suffix.lower() != SUFFIX:
        path = path.with_name(path.name + SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    data = lens_to_dict(lens, camera)
    if name:
        data["name"] = name
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_lens_file(path: str | os.PathLike) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a RexJaw lens file")
    if int(data.get("version", 1)) > VERSION:
        raise ValueError(f"{path} was written by a newer RexJaw Tracker")
    if data.get("model", "none") not in LENS_MODELS:
        raise ValueError(f"unknown lens model {data.get('model')!r}")
    return data


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def apply_commands(lens: Lens, data: dict[str, Any], rename: bool = False) -> list[Command]:
    """Commands that make `lens` match a lens file (run them in one batch).
    Only what differs is changed: loading an identical lens gives no commands
    (and so no empty undo step)."""
    cmds: list[Command] = []
    for a in _ATTRS:
        if a in data and not _same(getattr(lens, a), data[a]):
            cmds.append(SetAttr(lens.id, a, data[a]))
    if rename and data.get("name") and data["name"] != lens.name:
        cmds.append(SetAttr(lens.id, "name", data["name"]))
    dist = {str(k): float(v) for k, v in data.get("distortion", {}).items()}
    if dist != lens.distortion:
        cmds.append(SetData(lens.id, "distortion", dist))
    dyn = dict(data.get("dynamic", {}))
    if dyn != lens.dynamic:
        cmds.append(SetData(lens.id, "dynamic", dyn))
    curves = data.get("curves", {})
    for ch in list(lens.curves):
        if ch.startswith("dist:") and ch not in curves:
            cmds.append(SetCurve(lens.id, ch, None))
    for ch, c in curves.items():
        new = Curve(c["frames"], c["values"], c.get("interp", "linear"))
        if lens.curves.get(ch) != new:
            cmds.append(SetCurve(lens.id, ch, new))
    return cmds


def list_library() -> list[tuple[str, Path]]:
    """(lens name, file) for every lens file in the library folder."""
    out = []
    for p in sorted(library_dir().glob("*" + SUFFIX)):
        try:
            out.append((str(read_lens_file(p).get("name") or p.stem), p))
        except (OSError, ValueError):
            continue
    return out
