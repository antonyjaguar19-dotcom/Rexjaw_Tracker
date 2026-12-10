"""3D Orientation window tools (3DE's 3D Models and Constraints menu entries,
written for RexJaw): reset model transforms, export models as OBJ in world
space, plane constraint point lists, points linked by constraints, copies of
survey points.

Each function returns undoable commands (or writes a file); no Qt.
"""
from __future__ import annotations

from pathlib import Path

from rexjaw.core.commands import Command, SetAttr, SetData
from rexjaw.core.geometry import xform


def reset_transform_cmds(meshes) -> list[Command]:
    """Translate 0, rotate 0, scale 1 for every model that is not there yet."""
    out: list[Command] = []
    for m in meshes:
        for attr, value in (("translate", (0.0, 0.0, 0.0)), ("rotate", (0.0, 0.0, 0.0)), ("scale", (1.0, 1.0, 1.0))):
            if tuple(getattr(m, attr)) != value:
                out.append(SetAttr(m.id, attr, value))
    return out


def export_obj(project, meshes, path, frame: float = 0.0) -> int:
    """Write the models into one OBJ file, each as its own object ("o name"),
    vertices in world space at `frame`. Returns how many models were written."""
    from rexjaw.core.geometry.loader import try_mesh_data

    lines = ["# RexJaw Tracker: 3D models in world space"]
    base = 1
    n = 0
    for m in meshes:
        data = try_mesh_data(project, m, frame)
        if data is None or not len(data.vertices):
            continue
        V = xform.apply(xform.mesh_to_world(project, m, frame), data.vertices)
        lines.append(f"o {m.name.replace(' ', '_') or 'model'}")
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
        lines += ["f " + " ".join(str(int(i) + base) for i in tri) for tri in data.tris]
        if not len(data.tris):
            lines += [f"l {int(a) + base} {int(b) + base}" for a, b in data.edges]
        base += len(V)
        n += 1
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def plane_points_cmds(constraint, point_ids, add: bool) -> list[Command]:
    """Add points to (or remove them from) a plane constraint's point list."""
    if constraint is None or constraint.kind != "plane":
        return []
    ids = list(constraint.point_ids)
    if add:
        new = ids + [p for p in point_ids if p not in ids]
    else:
        drop = set(point_ids)
        new = [p for p in ids if p not in drop]
    if new == ids:
        return []
    return [SetData(constraint.id, "point_ids", new, "Plane constraint points")]


def linked_points(constraints) -> list[str]:
    """Ids of the points the constraints use, in order, without repeats."""
    out: list[str] = []
    for c in constraints:
        for pid in c.point_ids:
            if pid not in out:
                out.append(pid)
    return out


def duplicate_survey_points(project, point_ids):
    """Copies of the surveyed points (survey position and mode kept), without
    2D tracks or calculated positions. (commands, new points)."""
    from rexjaw.core.browser_edit import duplicate_points

    pts = [project.try_find(i) for i in point_ids]
    ids = [q.id for q in pts if q is not None and getattr(q, "survey", "free") != "free"]
    cmds, new = duplicate_points(project, ids)
    for q in new:
        q.tracks, q.errors, q.weighting = {}, {}, {}
        q.solved, q.pos, q.error_px = False, (0.0, 0.0, 0.0), 0.0
        q.curves = {}
    return cmds, new
