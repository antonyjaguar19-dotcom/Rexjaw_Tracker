"""Geo objects (3DE's 3D Orientation Geo menu, written for RexJaw): lines and
locators drawn through points, that follow the points when they move.

A geo object is a Mesh whose source is ``geo:<kind>:<id>,<id>,...``:

  locators  a small three-axis cross on every point (size: params["size"])
  strip     a line through the points in order
  loop      the same, closed back to the first point

It has no faces; the 3D views draw its edges. Like a points mesh it sits in
the points' group space when they share one group, in world otherwise. No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry.mesh import MeshData

PREFIX = "geo:"
KINDS = ("locators", "strip", "loop")


def source_for(kind: str, point_ids) -> str:
    if kind not in KINDS:
        raise ValueError(f"geo kind must be one of {KINDS}")
    return f"{PREFIX}{kind}:" + ",".join(point_ids)


def parse(source: str) -> tuple[str, list[str]]:
    if not source.startswith(PREFIX):
        return "", []
    kind, _, ids = source[len(PREFIX):].partition(":")
    return kind, [s for s in ids.split(",") if s]


def is_geo(mesh) -> bool:
    return (getattr(mesh, "source", "") or "").startswith(PREFIX)


def geo_points(project, mesh, frame: float = 0.0) -> np.ndarray:
    from rexjaw.core.geometry import xform

    _kind, ids = parse(mesh.source)
    pts, groups = [], []
    for pid in ids:
        n = project.try_find(pid)
        if n is not None and n.KIND == "point":
            pts.append(n)
            groups.append(project.group_of(pid))
    if not pts:
        return np.zeros((0, 3))
    if all(g is groups[0] for g in groups):
        return np.array([p.pos for p in pts], np.float64)
    return np.array([xform.point_world(project, p, frame, g) for p, g in zip(pts, groups)])


def geo_mesh(project, mesh, frame: float = 0.0) -> MeshData:
    kind, _ids = parse(mesh.source)
    P = geo_points(project, mesh, frame)
    none_t = np.zeros((0, 3), np.int64)
    if kind == "locators":
        s = float(mesh.params.get("size", 5.0)) / 2.0
        v, e = [], []
        for x in P:
            for ax in np.eye(3):
                e.append((len(v), len(v) + 1))
                v += [x - ax * s, x + ax * s]
        return MeshData(np.array(v).reshape(-1, 3), none_t, np.array(e, np.int64).reshape(-1, 2), mesh.name)
    n = len(P)
    e = [(i, i + 1) for i in range(n - 1)]
    if kind == "loop" and n > 2:
        e.append((n - 1, 0))
    return MeshData(P.reshape(-1, 3), none_t, np.array(e, np.int64).reshape(-1, 2), mesh.name)
