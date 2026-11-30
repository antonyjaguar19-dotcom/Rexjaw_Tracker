"""Rough meshes from 3D points. No Qt.

A built mesh is stored as ``Mesh.source = "points:<id>,<id>,..."``: its
geometry is rebuilt from the current point positions, so it follows a
re-solve. Points of one object group give a mesh attached to that group (in
its rest space); otherwise positions are taken in world at the build frame.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry.mesh import MeshData

PREFIX = "points:"


def triangulate_points(xyz: np.ndarray, max_edge_ratio: float = 4.0) -> np.ndarray:
    """Triangles over points spread on a surface (2.5D Delaunay in their best-fit plane).

    Long thin triangles on the outline (edges more than max_edge_ratio times the
    median edge) are dropped, so concave outlines are not filled in.
    """
    from scipy.spatial import Delaunay

    p = np.asarray(xyz, np.float64)
    if len(p) < 3:
        return np.zeros((0, 3), np.int64)
    c = p.mean(0)
    _, s, vt = np.linalg.svd(p - c)
    uv = (p - c) @ vt[:2].T
    if s[1] < 1e-9 * max(s[0], 1e-300):
        return np.zeros((0, 3), np.int64)  # collinear
    if len(p) == 3:
        tris = np.array([[0, 1, 2]])
    else:
        try:
            tris = Delaunay(uv).simplices.astype(np.int64)
        except Exception:
            return np.zeros((0, 3), np.int64)
    if len(tris) > 2 and max_edge_ratio > 0:
        e = np.stack([np.linalg.norm(p[tris[:, i]] - p[tris[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
        med = np.median(e)
        keep = e.max(1) <= max_edge_ratio * med
        if keep.sum() >= 1:
            tris = tris[keep]
    # orient towards the plane normal so shading is consistent
    n = vt[2]
    a, b, cc = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    flip = np.einsum("ij,j->i", np.cross(b - a, cc - a), n) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def source_for(point_ids) -> str:
    return PREFIX + ",".join(point_ids)


def ids_from_source(source: str) -> list[str]:
    return [s for s in source[len(PREFIX):].split(",") if s] if source.startswith(PREFIX) else []


def points_mesh(project, source: str, frame: float = 0.0) -> MeshData:
    """MeshData for a "points:" source, in the space described in the module doc."""
    from rexjaw.core.geometry import xform

    pts, groups = [], []
    for pid in ids_from_source(source):
        n = project.try_find(pid)
        if n is not None and n.KIND == "point":
            pts.append(n)
            groups.append(project.group_of(pid))
    if not pts:
        return MeshData(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64), "points")
    same = all(g is groups[0] for g in groups)
    if same:
        xyz = np.array([p.pos for p in pts], np.float64)
    else:
        xyz = np.array([xform.point_world(project, p, frame, g) for p, g in zip(pts, groups)])
    tris = triangulate_points(xyz)
    return MeshData.from_polygons(xyz, tris.tolist(), "points")


def common_group(project, point_ids) -> str:
    """Object group id if all points belong to the same object group, else ''."""
    gs = {project.group_of(pid).id for pid in point_ids if project.try_find(pid) is not None}
    if len(gs) == 1:
        g = project.find(gs.pop())
        return g.id if g.kind != "camera" else ""
    return ""
