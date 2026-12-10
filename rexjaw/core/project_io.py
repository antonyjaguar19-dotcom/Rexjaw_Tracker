"""Project files: <name>.rjt (JSON) plus <name>.rjt.npz (binary arrays).

The sidecar holds 2D tracks, per-frame errors and animation curves. Both files
are written to a temporary name first and then moved into place, so a crash
mid-save never leaves a half-written project.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np

from rexjaw.core.scene import Curve, Project, Track2D

FORMAT = "rexjaw-project"
EXTENSION = ".rjt"


def sidecar_path(path: str | os.PathLike) -> Path:
    return Path(str(path) + ".npz")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _key(point_id: str, camera_id: str, field: str) -> str:
    return f"{point_id}__{camera_id}__{field}"


def _ckey(node_id: str, channel: str, field: str) -> str:
    return f"c__{node_id}__{channel}__{field}"


def _ekey(point_id: str, camera_id: str, field: str) -> str:
    return f"e__{point_id}__{camera_id}__{field}"


def save_project(project: Project, path: str | os.PathLike) -> Path:
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        path = path.with_suffix(EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for n in project.iter_nodes():
        for ch, c in n.curves.items():
            arrays[_ckey(n.id, ch, "f")] = c.frames
            arrays[_ckey(n.id, ch, "v")] = c.values
            if c.tangents is not None:  # per-key tangent modes (graph editor), optional
                arrays[_ckey(n.id, ch, "t")] = c.tangents
            if c.slopes is not None:
                arrays[_ckey(n.id, ch, "s")] = c.slopes
    for p in project.points():
        for cam_id, trk in p.tracks.items():
            arrays[_key(p.id, cam_id, "frames")] = trk.frames
            arrays[_key(p.id, cam_id, "xy")] = trk.xy
            arrays[_key(p.id, cam_id, "valid")] = trk.valid
            arrays[_key(p.id, cam_id, "keyed")] = trk.keyed
        for cam_id, c in p.errors.items():
            arrays[_ekey(p.id, cam_id, "f")] = c.frames
            arrays[_ekey(p.id, cam_id, "v")] = c.values

    doc = {"format": FORMAT, "project": project.to_dict()}
    side = sidecar_path(path)
    if arrays:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        _atomic_write(side, buf.getvalue())
    elif side.exists():
        side.unlink()
    _atomic_write(path, json.dumps(doc, indent=2).encode("utf-8"))
    return path


def load_project(path: str | os.PathLike) -> Project:
    """Load a project. Any malformed file raises ValueError (or OSError /
    FileNotFoundError for unreadable files), never an unrelated exception, so
    File > Open can always report it (QA m11)."""
    try:
        return _load_project(Path(path))
    except (OSError, ValueError):
        raise
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"{Path(path).name} is not a valid RexJaw Tracker project "
                         f"({type(exc).__name__}: {exc})") from exc


def migrate(project: Project) -> Project:
    """Older projects: lenses with dynamic tables but no Dynamic Lens Distortion
    mode follow their tables; cameras whose lens animates the focus take it."""
    for lens in project.lenses:
        if lens.dynamic and getattr(lens, "dynamic_mode", "off") == "off":
            bys = {t.get("by", "focal") for t in lens.dynamic.values() if isinstance(t, dict)}
            lens.dynamic_mode = bys.pop() if len(bys) == 1 else "focal_focus"
    for cam in project.cameras:          # rigs solved with a convergence before Rotation Policy existed
        if cam.stereo_partner_id and getattr(cam, "stereo_policy", "") == "parallel" and abs(cam.convergence) > 1e-9:
            cam.stereo_policy = "converged"
    animated = {lens.id for lens in project.lenses if len(lens.curves.get("focus_m", ()))}
    for cam in project.cameras:
        if getattr(cam, "focus_mode", "") == "fixed" and cam.lens_id in animated:
            cam.focus_mode = "from_lens"
    return project


def _load_project(path: Path) -> Project:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not a RexJaw Tracker project")
    if not isinstance(doc.get("project"), dict):
        raise ValueError(f"{path.name} has no project data")
    project = migrate(Project.from_dict(doc["project"]))

    needs = any(n.curves for n in project.iter_nodes())
    pdocs = {pd["id"]: pd for gd in doc["project"].get("groups", []) for pd in gd.get("points", [])}
    needs = needs or any(pd.get("tracks") or pd.get("errors") for pd in pdocs.values())
    if not needs:
        return project
    side = sidecar_path(path)
    if not side.exists():
        raise FileNotFoundError(f"track data file is missing: {side.name}")
    with np.load(side) as npz:
        for n in project.iter_nodes():
            for ch, c in list(n.curves.items()):
                tk, sk = _ckey(n.id, ch, "t"), _ckey(n.id, ch, "s")
                n.curves[ch] = Curve(npz[_ckey(n.id, ch, "f")], npz[_ckey(n.id, ch, "v")], c.interp,
                                     npz[tk] if tk in npz.files else None,
                                     npz[sk] if sk in npz.files else None)
        for p in project.points():
            pd = pdocs.get(p.id, {})
            for cam_id in pd.get("tracks", []):
                kk = _key(p.id, cam_id, "keyed")
                p.tracks[cam_id] = Track2D(
                    npz[_key(p.id, cam_id, "frames")],
                    npz[_key(p.id, cam_id, "xy")],
                    npz[_key(p.id, cam_id, "valid")],
                    npz[kk] if kk in npz.files else None,
                )
            for cam_id in pd.get("errors", []):
                p.errors[cam_id] = Curve(npz[_ekey(p.id, cam_id, "f")], npz[_ekey(p.id, cam_id, "v")])
    return project
