"""Project files: <name>.rjt (JSON) plus <name>.rjt.npz (binary arrays).

The sidecar holds 2D tracks, per-frame errors and animation curves. Both files
are written completely under a temporary name first and then moved into place
together, so a crash or a full disk mid-save never leaves a half-written project.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

from rexjaw.core.scene import Curve, Project, Track2D

FORMAT = "rexjaw-project"
EXTENSION = ".rjt"


def sidecar_path(path: str | os.PathLike) -> Path:
    return Path(str(path) + ".npz")


def _write_temp(path: Path, data: bytes) -> Path:
    """Write `data` beside `path` and return the temporary file."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:                        # disk full, share gone: leave nothing behind
        _remove(tmp)
        raise
    return tmp


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _move(src: Path, dst: Path, wait: float = 1.5) -> None:
    """os.replace, trying again for a moment while another program (virus
    scanner, cloud sync, backup) holds the file; Windows refuses the move then."""
    end = time.monotonic() + wait
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.05)


def _set_aside(side: Path) -> Path:
    """Where the previous sidecar waits while a save moves its files in place."""
    return side.with_name(side.name + ".old")


def _move_pair(side: Path, side_tmp: Path | None, path: Path, path_tmp: Path) -> None:
    """Put a new sidecar and a new project file in place. They belong together:
    when the project file cannot be replaced, the old sidecar comes back.
    `side_tmp` None: the project has no arrays, an old sidecar goes."""
    old = _set_aside(side)
    try:
        if side.exists():
            _move(side, old)
        if side_tmp is not None:
            _move(side_tmp, side)
        _move(path_tmp, path)
    except OSError:
        if old.exists():
            try:
                os.replace(old, side)
            except OSError:
                pass                       # load_project also looks for it there
        for tmp in (side_tmp, path_tmp):
            if tmp is not None:
                _remove(tmp)
        raise
    _remove(old)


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

    doc = json.dumps({"format": FORMAT, "project": project.to_dict()}, indent=2).encode("utf-8")
    side = sidecar_path(path)
    side_tmp = None
    if arrays:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        side_tmp = _write_temp(side, buf.getvalue())
    try:
        path_tmp = _write_temp(path, doc)
    except OSError:
        if side_tmp is not None:
            _remove(side_tmp)
        raise
    _move_pair(side, side_tmp, path, path_tmp)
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
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:              # not JSON, or not even text
        raise ValueError(f"{path.name} is damaged or is not a RexJaw Tracker project ({exc})") from exc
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
    files = [p for p in (side, _set_aside(side)) if p.exists()]     # the second: a save was cut short
    if not files:
        raise FileNotFoundError(f"track data file is missing: {side.name}")
    first: Exception | None = None
    for p in files:
        try:
            _read_arrays(p, project, pdocs)
            return project
        except (KeyError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            first = first or exc
    raise ValueError(f"The track data file {side.name} is damaged or does not belong to {path.name} "
                     f"({type(first).__name__}). Use a backup, or an earlier copy of both files.") from first


def _read_arrays(side: Path, project: Project, pdocs: dict) -> None:
    """Fill curves, tracks and errors from the sidecar."""
    with np.load(side, allow_pickle=False) as npz:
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
