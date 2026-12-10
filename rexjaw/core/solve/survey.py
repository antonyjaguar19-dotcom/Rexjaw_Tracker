"""Survey import (CSV name,x,y,z and OBJ vertices) and the outlier finder.

Everything returns undoable commands; nothing touches the project directly.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from rexjaw.core.commands import AddNode, Command, SetAttr
from rexjaw.core.scene import Point

UNIT_CM = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54, "ft": 30.48}


def unit_factor(from_unit: str, to_unit: str) -> float:
    """Multiply a length in ``from_unit`` by this to get ``to_unit``."""
    return UNIT_CM[from_unit] / UNIT_CM[to_unit]


def read_csv(path_or_text) -> list[tuple[str, tuple[float, float, float]]]:
    """Rows of name,x,y,z. Comma, semicolon, tab or space separated; a header
    row and lines starting with # are skipped."""
    text = _text(path_or_text)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    try:
        dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t ")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    out = []
    for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim, skipinitialspace=True):
        row = [c.strip() for c in row if c.strip() != ""]
        if len(row) < 4:
            continue
        try:
            xyz = tuple(float(v) for v in row[1:4])
        except ValueError:
            continue  # header
        out.append((row[0], xyz))
    return out


def read_obj(path_or_text, prefix: str = "v") -> list[tuple[str, tuple[float, float, float]]]:
    """OBJ vertices as survey points named ``v1``, ``v2``... (OBJ numbering).
    A vertex preceded by a comment ``# name <text>`` takes that name."""
    out, name, n = [], None, 0
    for ln in _text(path_or_text).splitlines():
        s = ln.strip()
        if s.startswith("# name "):
            name = s[7:].strip()
        elif s.startswith("v "):
            n += 1
            parts = s.split()
            xyz = tuple(float(v) for v in parts[1:4])
            out.append((name or f"{prefix}{n}", xyz))
            name = None
    return out


def _text(path_or_text) -> str:
    if isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "\n" not in path_or_text
                                          and Path(path_or_text).exists()):
        return Path(path_or_text).read_text(encoding="utf-8", errors="replace")
    return str(path_or_text)


def survey_commands(project, entries, unit: str, group_id: str, kind: str = "exact",
                    weight: float = 1.0, create_missing: bool = True) -> list[Command]:
    """Commands that set survey positions on points of ``group_id`` matched by
    name (case-insensitive), converting from ``unit`` to the project's units.
    Unmatched names become new points when ``create_missing``."""
    grp = project.find(group_id)
    f = unit_factor(unit, project.units)
    by_name = {p.name.lower(): p for p in grp.points}
    cmds: list[Command] = []
    for name, xyz in entries:
        pos = tuple(float(v) * f for v in xyz)
        pt = by_name.get(name.lower())
        if pt is None:
            if not create_missing:
                continue
            pt = Point(name=name, survey=kind, survey_pos=pos, survey_weight=float(weight))
            cmds.append(AddNode(pt, group_id))
            by_name[name.lower()] = pt
            continue
        cmds += [SetAttr(pt.id, "survey", kind), SetAttr(pt.id, "survey_pos", pos),
                 SetAttr(pt.id, "survey_weight", float(weight))]
    return cmds


def import_survey(project, path, unit: str, group_id: str, kind: str = "exact", weight: float = 1.0,
                  create_missing: bool = True) -> list[Command]:
    """Read a .csv/.txt or .obj survey file and return the commands."""
    ext = Path(path).suffix.lower()
    entries = read_obj(Path(path)) if ext == ".obj" else read_csv(Path(path))
    return survey_commands(project, entries, unit, group_id, kind, weight, create_missing)


# ----------------------------------------------------------------- outliers

def export_survey_text(project, path, point_ids=None) -> int:
    """Survey Textfile: one "name x y z" line per surveyed point (survey
    position in its group's space, scene units), readable by import_survey.
    Returns how many points were written."""
    want = set(point_ids) if point_ids else None
    lines = [f"# RexJaw survey points, units {project.units}", "# name x y z"]
    n = 0
    for g in project.groups:
        for p in g.points:
            if p.survey == "free" or (want is not None and p.id not in want):
                continue
            name = (p.name or p.id).replace(" ", "_")
            lines.append(f"{name} " + " ".join(f"{float(v):.10g}" for v in p.survey_pos))
            n += 1
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def find_outliers(project, threshold_px: float = 2.0, camera_id: str = "") -> list[tuple[str, str, float]]:
    """Solved, non-passive points whose average error is over the threshold:
    [(point id, name, error px)], worst first."""
    out = []
    for p in project.points():
        if not p.solved or p.passive or p.survey == "lineup":
            continue
        if camera_id:
            c = p.errors.get(camera_id)
            err = float(np.mean(c.values)) if c is not None and len(c) else 0.0
        else:
            err = float(p.error_px)
        if err > threshold_px:
            out.append((p.id, p.name, err))
    return sorted(out, key=lambda t: -t[2])


def find_frame_outliers(project, threshold_px: float = 3.0):
    """Single tracked frames over the threshold: [(point id, camera id, frame, px)]."""
    out = []
    for p in project.points():
        for cid, c in p.errors.items():
            m = c.values > threshold_px
            for f, v in zip(c.frames[m], c.values[m]):
                out.append((p.id, cid, int(f), float(v)))
    return sorted(out, key=lambda t: -t[3])


def disable_commands(point_ids) -> list[Command]:
    """One-click disable: the points become passive (still triangulated and
    shown with their error, no longer used to solve cameras)."""
    return [SetAttr(pid, "passive", True) for pid in point_ids]


def disable_frames_commands(project, items) -> list[Command]:
    """Mark tracked frames invalid: items are (point id, camera id, frame)."""
    from rexjaw.core.commands import SetTrack
    by_track: dict[tuple[str, str], list[int]] = {}
    for pid, cid, f in items:
        by_track.setdefault((pid, cid), []).append(int(f))
    cmds: list[Command] = []
    for (pid, cid), frames in by_track.items():
        tr = project.find(pid).tracks.get(cid)
        if tr is None:
            continue
        t = tr.copy()
        t.valid[np.isin(t.frames, frames)] = False
        cmds.append(SetTrack(pid, cid, t, "Disable outlier frames"))
    return cmds
