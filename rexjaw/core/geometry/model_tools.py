"""3D Orientation window tools (3DE's 3D Models and Constraints menu entries,
written for RexJaw): reset model transforms, export models as OBJ in world
space, plane constraint point lists, points linked by constraints, copies of
survey points.

Each function returns undoable commands (or writes a file); no Qt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetData
from rexjaw.core.geometry import xform
from rexjaw.core.solve import transforms as T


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


# ------------------------------------------------------------ transforms


def similarity(src, dst, scale: bool = True, rotate: bool = True, translate: bool = True) -> np.ndarray:
    """4x4 s*R*x + t taking points src onto dst in the least-squares sense
    (Umeyama); each part can be held (scale 1, no rotation, no move)."""
    A, B = np.asarray(src, float).reshape(-1, 3), np.asarray(dst, float).reshape(-1, 3)
    ca, cb = (A.mean(0), B.mean(0)) if translate else (np.zeros(3), np.zeros(3))
    a, b = A - ca, B - cb
    R = np.eye(3)
    if rotate and len(A) >= 2:
        U, S, Vt = np.linalg.svd(b.T @ a)
        d = np.sign(np.linalg.det(U @ Vt)) or 1.0
        D = np.diag([1.0, 1.0, d])
        R = U @ D @ Vt
    s = 1.0
    if scale:
        den = float((a ** 2).sum())
        s = float(np.einsum("ij,ij->", b, a @ R.T) / den) if den > 0 else 1.0
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = cb - s * R @ ca if translate else 0.0
    return M


def set_local_cmds(mesh, M: np.ndarray) -> list[Command]:
    """Commands giving a model the local matrix M (translate, rotate ZXY, scale)."""
    from rexjaw.core.export.transforms import decompose

    t, r, s = decompose(np.asarray(M, float), "ZXY")
    out: list[Command] = []
    for attr, v in (("translate", t), ("rotate", r), ("scale", s)):
        v = tuple(float(x) for x in v)
        if not np.allclose(v, getattr(mesh, attr), atol=1e-12):
            out.append(SetAttr(mesh.id, attr, v))
    return out


def _parent(project, mesh, frame: float) -> np.ndarray:
    if mesh.group_id:
        g = project.try_find(mesh.group_id)
        if g is not None and g.KIND == "group":
            return xform.group_to_world(project, g, frame)
    return np.eye(4)


def _world_vertices(project, mesh, frame: float) -> np.ndarray:
    from rexjaw.core.geometry.loader import mesh_data

    return xform.apply(xform.mesh_to_world(project, mesh, frame), mesh_data(project, mesh, frame).vertices)


def _nearest(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Index into B of the nearest point for each row of A."""
    from scipy.spatial import cKDTree

    return cKDTree(B).query(A)[1]


def align_model_to_points_cmds(project, mesh, points, frame: float = 0.0, iterations: int = 20,
                               scale: bool = True) -> list[Command]:
    """Align Model to Points: each calculated point is paired with the nearest
    model vertex and the model is moved, turned (and scaled) onto the points;
    repeated until the pairs stop changing. Needs 3 points."""
    P = np.array([xform.point_world(project, p, frame) for p in points if p.solved])
    if len(P) < 3:
        raise ValueError("Align Model to Points needs three calculated points.")
    V = _world_vertices(project, mesh, frame)
    S, pairs = np.eye(4), None
    for _ in range(iterations):
        Vw = xform.apply(S, V)
        idx = _nearest(P, Vw)
        if pairs is not None and np.array_equal(idx, pairs):
            break
        pairs = idx
        S = similarity(V[idx], P, scale=scale)
    Pm = _parent(project, mesh, frame)
    M = T.invert(Pm) @ S @ Pm @ xform.mesh_local_matrix(mesh)
    return set_local_cmds(mesh, M)


def attach_to_point_pair_cmds(project, mesh, a, b, frame: float = 0.0) -> list[Command]:
    """Attach 3D Model to Point Pair: the two model vertices nearest the two
    points are put onto them (moved, scaled and turned the shortest way)."""
    P = np.array([xform.point_world(project, p, frame) for p in (a, b)])
    V = _world_vertices(project, mesh, frame)
    i, j = _nearest(P, V)
    if i == j:
        raise ValueError("Both points are nearest to the same model vertex.")
    u, w = V[j] - V[i], P[1] - P[0]
    s = float(np.linalg.norm(w) / max(np.linalg.norm(u), 1e-12))
    from rexjaw.core.geometry.lineup_pose import rot_between

    R = rot_between(u, w)
    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = P[0] - s * R @ V[i]
    Pm = _parent(project, mesh, frame)
    return set_local_cmds(mesh, T.invert(Pm) @ S @ Pm @ xform.mesh_local_matrix(mesh))


def align_model_to_model_cmds(project, mesh, target, frame: float = 0.0, scale: bool = False,
                              rotate: bool = True, translate: bool = True, iterations: int = 50,
                              samples: int = 256) -> list[Command]:
    """Align 3D Model to 3D Model: ICP of the model's vertices onto the other
    model's (both roughly the same shape); starts from the centres of mass."""
    A = _world_vertices(project, mesh, frame)
    B = _world_vertices(project, target, frame)
    if len(A) < 3 or len(B) < 3:
        raise ValueError("Both models need vertices.")
    rng = np.random.default_rng(0)
    sub = A if len(A) <= samples else A[rng.choice(len(A), samples, replace=False)]
    S = np.eye(4)
    if translate:
        S[:3, 3] = B.mean(0) - A.mean(0)
    from scipy.spatial import cKDTree

    tree = cKDTree(B)
    prev = np.inf
    for _ in range(iterations):
        X = xform.apply(S, sub)
        d, idx = tree.query(X)
        S = similarity(sub, B[idx], scale, rotate, translate) if (rotate or scale) else S
        if not (rotate or scale):
            S[:3, 3] += (B[idx] - X).mean(0)
        err = float(np.mean(d ** 2))
        if abs(prev - err) < 1e-12 * max(prev, 1.0):
            break
        prev = err
    Pm = _parent(project, mesh, frame)
    return set_local_cmds(mesh, T.invert(Pm) @ S @ Pm @ xform.mesh_local_matrix(mesh))


# ------------------------------------------------------------ vertices kept in the project


def _inline_cmds(mesh, data, label: str) -> list[Command]:
    from rexjaw.core.geometry.loader import geometry_of

    out: list[Command] = [SetData(mesh.id, "geometry", geometry_of(data), label)]
    if not mesh.source.startswith("inline:"):
        out.append(SetAttr(mesh.id, "source", "inline:"))
    return out


def bake_cmds(project, mesh, pivot=(0.0, 0.0, 0.0), label: str = "Bake 3D model") -> list[Command]:
    """The model's own translate/rotate/scale baked into its vertices, which
    are kept in the project; its pivot (local origin) is put at `pivot` (in
    the space the model sits in). The model does not move."""
    from rexjaw.core.geometry.loader import mesh_data
    from rexjaw.core.geometry.mesh import MeshData

    md = mesh_data(project, mesh)
    c = np.asarray(pivot, float)
    v = xform.apply(xform.mesh_local_matrix(mesh), md.vertices) - c
    out = _inline_cmds(mesh, MeshData(v, md.tris, md.edges, md.name), label)
    for attr, val in (("translate", tuple(float(x) for x in c)), ("rotate", (0.0, 0.0, 0.0)),
                      ("scale", (1.0, 1.0, 1.0))):
        if tuple(getattr(mesh, attr)) != val:
            out.append(SetAttr(mesh.id, attr, val))
    return out


def pivot_to_point_cmds(project, mesh, point, frame: float = 0.0) -> list[Command]:
    """Move 3D Model Pivot to Point (in the space the model sits in)."""
    P = xform.point_world(project, point, frame)
    local = xform.apply(T.invert(_parent(project, mesh, frame)), P[None])[0]
    return bake_cmds(project, mesh, local, "Move 3D model pivot to point")


def merge_cmds(project, meshes, name: str = "Merged Model") -> tuple[list[Command], object]:
    """Merge 3D Models: one model (vertices kept in the project) holding the
    geometry of all of them in the space of the first one's group; the others
    are removed. (commands, new mesh)."""
    from rexjaw.core.commands import AddNode, RemoveNode
    from rexjaw.core.geometry.loader import geometry_of, mesh_data
    from rexjaw.core.geometry.mesh import MeshData
    from rexjaw.core.scene import Mesh

    first = meshes[0]
    to_first = T.invert(_parent(project, first, 0.0))
    parts = []
    for m in meshes:
        md = mesh_data(project, m)
        W = _parent(project, m, 0.0) @ xform.mesh_local_matrix(m)
        parts.append(MeshData(xform.apply(to_first @ W, md.vertices), md.tris, md.edges, m.name))
    data = MeshData.merge(parts, name)
    new = Mesh(name=name, source="inline:", visible=first.visible, color=first.color, alpha=first.alpha,
               show_polygons=first.show_polygons, show_lines=first.show_lines, group_id=first.group_id,
               geometry=geometry_of(data))
    return [AddNode(new)] + [RemoveNode(m.id) for m in meshes], new


def decimate(data, keep: float):
    """Vertex clustering: about `keep` (0..1] of the vertices stay."""
    from rexjaw.core.geometry.mesh import MeshData

    V = data.vertices
    if keep >= 1.0 or len(V) < 8:
        return data
    lo, hi = V.min(0), V.max(0)
    size = float(np.max(hi - lo)) or 1.0
    target = max(4, int(len(V) * keep))
    cells = max(1, int(round(target ** (1 / 3))))
    for _ in range(30):
        q = np.floor((V - lo) / (size / cells + 1e-12)).astype(np.int64)
        keys, inv = np.unique(q, axis=0, return_inverse=True)
        if len(keys) >= target or cells > 4096:
            break
        cells = int(cells * 1.2) + 1
    inv = inv.reshape(-1)
    nv = np.zeros((len(keys), 3))
    np.add.at(nv, inv, V)
    nv /= np.bincount(inv, minlength=len(keys))[:, None]
    t = inv[data.tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    t = np.unique(np.sort(t, 1), axis=0) if len(t) else t.reshape(0, 3)
    e = inv[data.edges] if len(data.edges) else data.edges
    e = e[e[:, 0] != e[:, 1]] if len(e) else e.reshape(0, 2)
    e = np.unique(np.sort(e, 1), axis=0) if len(e) else e.reshape(0, 2)
    return MeshData(nv, t.reshape(-1, 3), e.reshape(-1, 2), data.name)


def refine(data, times: int = 1):
    """Refine Polygons: every triangle split in four (edge midpoints)."""
    from rexjaw.core.geometry.mesh import MeshData

    V, Tr = data.vertices.copy(), data.tris.copy()
    edges = {tuple(e) for e in np.sort(data.edges, 1).tolist()} if len(data.edges) else set()
    for _ in range(max(1, int(times))):
        mid: dict[tuple[int, int], int] = {}
        newV = [V]
        nxt = len(V)

        def m(a, b):
            nonlocal nxt
            k = (min(a, b), max(a, b))
            if k not in mid:
                mid[k] = nxt
                newV.append(((V[a] + V[b]) / 2)[None])
                nxt += 1
            return mid[k]
        nt, ne = [], set()
        for a, b, c in Tr.tolist():
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nt += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        for a, b in edges:
            k = m(a, b)
            ne |= {(min(a, k), max(a, k)), (min(k, b), max(k, b))}
        V, Tr, edges = np.concatenate(newV), np.array(nt, np.int64).reshape(-1, 3), ne
    E = np.array(sorted(edges), np.int64).reshape(-1, 2)
    return MeshData(V, Tr, E, data.name)


def geometry_edit_cmds(project, mesh, fn, label: str) -> list[Command]:
    """Bake the model, then replace its vertices with fn(MeshData)."""
    from rexjaw.core.geometry.loader import mesh_data

    md = mesh_data(project, mesh)
    return _inline_cmds(mesh, fn(md), label)


# ------------------------------------------------------------ survey points


def transform_survey_cmds(project, points, scale=(1, 1, 1), rotate=(0, 0, 0), pivot=(0, 0, 0),
                          offset=(0, 0, 0)) -> list[Command]:
    """Transform Survey Points: survey positions scaled and turned (ZXY,
    degrees) about the pivot, then moved by the offset."""
    R = T.euler_to_matrix(np.asarray(rotate, float), "ZXY") @ np.diag(np.asarray(scale, float))
    c, o = np.asarray(pivot, float), np.asarray(offset, float)
    out: list[Command] = []
    for p in points:
        if p.survey == "free":
            continue
        x = R @ (np.asarray(p.survey_pos, float) - c) + c + o
        out.append(SetAttr(p.id, "survey_pos", tuple(float(v) for v in x)))
    return out


def bake_scene_cmds(project) -> list[Command]:
    """Bake Scene: every calculated point becomes exactly surveyed at its
    calculated position."""
    out: list[Command] = []
    for g in project.groups:
        for p in g.points:
            if not p.solved:
                continue
            pos = tuple(float(v) for v in p.pos)
            if p.survey != "exact":
                out.append(SetAttr(p.id, "survey", "exact"))
            if tuple(p.survey_pos) != pos:
                out.append(SetAttr(p.id, "survey_pos", pos))
    return out


def align_plane_cmds(constraint, point_ids) -> list[Command]:
    """Align Plane Constraint to Selected Points: the plane now runs through
    exactly these points."""
    if constraint is None or constraint.kind != "plane" or len(point_ids) < 3:
        return []
    ids = list(dict.fromkeys(point_ids))
    return [] if ids == list(constraint.point_ids) else [SetData(constraint.id, "point_ids", ids, "Align plane")]


def subdivide_points_mesh_cmds(project, mesh, a, b) -> tuple[list[Command], object]:
    """Subdivide Point Mesh: a new calculated point half way between two
    points of a points mesh, added to the mesh. (commands, new point)."""
    from rexjaw.core.commands import AddNode, SetResult
    from rexjaw.core.geometry import build
    from rexjaw.core.scene import Point

    ids = build.ids_from_source(mesh.source)
    if a.id not in ids or b.id not in ids:
        raise ValueError("Both points must belong to the selected points mesh.")
    ga, gb = project.group_of(a.id), project.group_of(b.id)
    if ga is not gb:
        raise ValueError("Both points must be in the same point group.")
    mid = tuple(float(v) for v in (np.asarray(a.pos) + np.asarray(b.pos)) / 2)
    q = Point(name=project.unique_name("point", f"{a.name}_{b.name}"), color=a.color)
    cmds = [AddNode(q, ga.id), SetResult(q.id, "pos", mid), SetResult(q.id, "solved", True),
            SetAttr(mesh.id, "source", build.source_for(ids + [q.id]))]
    return cmds, q


def toggle_survey_cmds(project, meshes) -> list[Command]:
    """Toggle 3D Model Survey Mode: each model's "contains survey data" flag is
    flipped; its own transformation is baked into its vertices first, so a
    survey model sits in its group's space with no move of its own."""
    out: list[Command] = []
    for m in meshes:
        if not m.survey:
            out += bake_cmds(project, m, label="Toggle 3D model survey mode")
        out.append(SetAttr(m.id, "survey", not m.survey))
    return out
