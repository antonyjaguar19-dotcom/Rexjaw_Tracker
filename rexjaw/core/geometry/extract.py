"""Extract points from a 3D model: one vertex, the ends of an edge, or the
corners of a face. No Qt.

Each spot becomes a point surveyed "lineup" (3DE's "Lineup Only Surveyed"), as
3DE does: in the Lineup view (F5) it can be dragged onto the plate and the
camera (or object) follows; the calc leaves it out. Set its survey to
"exact" to let a model of known size drive the camera solve. A spot that
already is a point of the group is reused instead of doubled.

With one tracked point selected, Extract Vertex instead puts that point on
the vertex (``assign_commands``): its survey position becomes the vertex, as
Project Points on 3D Models does along the camera ray.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import AddNode, Command
from rexjaw.core.geometry import xform
from rexjaw.core.scene import LINEUP_COLOR, Point

KINDS = ("vertex", "edge", "face")


def face_triangles(md, tri: int) -> list[int]:
    """Triangles of the polygon that triangle belongs to: neighbours across a
    diagonal (a triangle side that is not an outline edge of the model).
    Worked out once for the whole model (rexjaw.core.geometry.heavy)."""
    from rexjaw.core.geometry import heavy

    return heavy.face_triangles(md, tri)


def face_vertices(md, tri: int) -> list[int]:
    """Corner vertices of the polygon of a triangle, in order around it."""
    nxt: dict[int, int] = {}
    count: dict[tuple[int, int], int] = {}
    tris = [md.tris[k] for k in face_triangles(md, tri)]
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            count[(int(min(a, b)), int(max(a, b)))] = count.get((int(min(a, b)), int(max(a, b))), 0) + 1
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if count[(int(min(a, b)), int(max(a, b)))] == 1:
                nxt[int(a)] = int(b)
    if not nxt:
        return [int(v) for v in md.tris[tri]]
    start = min(nxt)
    ring, v = [start], nxt[start]
    while v != start and v in nxt and len(ring) <= len(nxt):
        ring.append(v)
        v = nxt[v]
    return ring


def nearest_edge_screen(a: np.ndarray, b: np.ndarray, at, radius: float, alive=None) -> int:
    """Index of the 2D segment (a[i], b[i]) nearest a spot within radius, or -1."""
    if not len(a):
        return -1
    at = np.asarray(at, np.float64)
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", at - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
    dist = np.linalg.norm(a + t[:, None] * d - at, axis=1)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    if alive is not None:
        dist = np.where(alive, dist, np.inf)
    k = int(np.argmin(dist))
    return k if dist[k] <= radius else -1


def visible(view_center, tris: np.ndarray, pts, rel: float = 1e-3) -> np.ndarray:
    """Which world points no triangle hides from the camera position."""
    from rexjaw.core.geometry import raycast

    out = []
    for p in np.asarray(pts, np.float64).reshape(-1, 3):
        v = p - view_center
        dist = float(np.linalg.norm(v))
        if dist <= 0:
            out.append(True)
            continue
        h = raycast.ray_triangles(view_center, v / dist, tris)
        out.append(h is None or h.t >= dist * (1 - rel))
    return np.array(out, bool)


def spots(md, kind: str, vertex: int = -1, edge: int = -1, tri: int = -1) -> list[int]:
    """Vertex indices of a picked vertex, edge or face."""
    if kind == "vertex":
        return [int(vertex)] if vertex >= 0 else []
    if kind == "edge":
        return [int(v) for v in md.edges[edge]] if edge >= 0 else []
    if kind == "face":
        return face_vertices(md, tri) if tri >= 0 else []
    raise ValueError(f"kind must be one of {KINDS}")


def target_group(project, mesh, camera):
    """The object group a model is attached to, else the camera group in use."""
    if mesh.group_id:
        g = project.try_find(mesh.group_id)
        if g is not None:
            return g
    groups = [g for g in project.groups if g.kind == "camera"]
    for g in groups:
        if camera is not None and g.camera_id in ("", camera.id):
            return g
    return groups[0] if groups else None


def is_tracked(point) -> bool:
    """A 3D track: a point with 2D positions in some camera (not one made from a model)."""
    return any(len(t.frames) and bool(np.asarray(t.valid).any()) for t in point.tracks.values())


def assign_commands(project, point, mesh, md, mesh_world, vertex: int, frame) -> list[Command]:
    """Put a point on a model's vertex: exact survey there, and its solved position."""
    from rexjaw.core.commands import SetAttr, SetResult
    from rexjaw.core.geometry import snap

    world = xform.apply(mesh_world, md.vertices[[int(vertex)]])[0]
    pos = snap._to_group(project, point, world, frame)
    return [SetResult(point.id, "pos", pos), SetResult(point.id, "solved", True),
            SetAttr(point.id, "survey_pos", pos), SetAttr(point.id, "survey", "exact"),
            SetResult(point.id, "survey_source", f"vertex {int(vertex)} of {mesh.name}")]


def extract_commands(project, mesh, md, mesh_world, vertices, group, frame, names: str = ""):
    """(commands, ids of the points): one lineup-surveyed point per vertex."""
    M = np.linalg.inv(xform.group_to_world(project, group, frame))
    W = xform.apply(mesh_world, md.vertices[list(vertices)])
    local = xform.apply(M, W)
    size = float(np.linalg.norm(np.ptp(xform.apply(mesh_world, md.vertices), axis=0))) or 1.0
    cmds: list[Command] = []
    ids: list[str] = []
    taken = {p.name for p in project.points()}
    for v, x in zip(vertices, local):
        same = next((p for p in group.points if p.survey in ("exact", "lineup")
                     and np.linalg.norm(np.asarray(p.survey_pos) - x) < 1e-6 * size), None)
        if same is not None:
            ids.append(same.id)
            continue
        base = f"{names or mesh.name} {v}"
        name, i = base, 2
        while name in taken:
            name, i = f"{base} ({i})", i + 1
        taken.add(name)
        pos = tuple(float(c) for c in x)
        pt = Point(name=name, survey="lineup", survey_pos=pos, pos=pos, solved=True, color=LINEUP_COLOR,
                   survey_source=f"extracted from {mesh.name}, vertex {v}")
        cmds.append(AddNode(pt, group.id))
        ids.append(pt.id)
    return cmds, ids
