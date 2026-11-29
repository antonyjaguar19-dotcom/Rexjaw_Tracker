"""Project files: <name>.rjt (JSON) plus <name>.rjt.npz (binary track and curve data).

Both files are written to a temporary name first and then moved into place, so
a crash mid-save never leaves a half-written project.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np

from rexjaw.core.scene import Project, Track2D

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


def save_project(project: Project, path: str | os.PathLike) -> Path:
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        path = path.with_suffix(EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for g in project.groups:
        for p in g.points:
            for cam_id, trk in p.tracks.items():
                arrays[_key(p.id, cam_id, "frames")] = trk.frames
                arrays[_key(p.id, cam_id, "xy")] = trk.xy
                arrays[_key(p.id, cam_id, "valid")] = trk.valid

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
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not a RexJaw Tracker project")
    project = Project.from_dict(doc["project"])

    wanted = {
        (pd["id"], cam_id)
        for gd in doc["project"].get("groups", [])
        for pd in gd.get("points", [])
        for cam_id in pd.get("tracks", [])
    }
    if wanted:
        side = sidecar_path(path)
        if not side.exists():
            raise FileNotFoundError(f"track data file is missing: {side.name}")
        with np.load(side) as npz:
            for g in project.groups:
                for p in g.points:
                    for pid, cam_id in wanted:
                        if pid == p.id:
                            p.tracks[cam_id] = Track2D(
                                npz[_key(pid, cam_id, "frames")],
                                npz[_key(pid, cam_id, "xy")],
                                npz[_key(pid, cam_id, "valid")],
                            )
    return project
