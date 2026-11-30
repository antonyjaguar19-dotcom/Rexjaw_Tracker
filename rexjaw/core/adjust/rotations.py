"""Orientation helpers for the pivot editor.

Euler angles use the solver's convention (``rexjaw.core.solve.transforms``):
degrees, the order string lists the axes in application order ("ZXY" is
Ry @ Rx @ Rz). The columns of a rotation are its local axes in parent space.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.solve.transforms import euler_to_matrix, group_to_world, invert, matrix_to_euler  # noqa: F401

AXES = {"X": 0, "Y": 1, "Z": 2}
ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


# --------------------------------------------------------- frames from points

def _orthonormal(primary_axis: int, primary: np.ndarray, secondary_axis: int, secondary: np.ndarray) -> np.ndarray:
    """Rotation whose `primary_axis` column is along `primary` and whose
    `secondary_axis` column is the part of `secondary` perpendicular to it."""
    p = np.asarray(primary, float)
    n = np.linalg.norm(p)
    if n < 1e-12:
        raise ValueError("the picked points coincide")
    p = p / n
    q = np.asarray(secondary, float) - np.dot(secondary, p) * p
    if np.linalg.norm(q) < 1e-9:
        raise ValueError("the picked points are in line with the reference direction")
    q = q / np.linalg.norm(q)
    third = 3 - primary_axis - secondary_axis
    cols = [None, None, None]
    cols[primary_axis] = p
    cols[secondary_axis] = q
    # right-handed: x = y cross z, y = z cross x, z = x cross y
    a, b = (third + 1) % 3, (third + 2) % 3
    cols[third] = np.cross(cols[a], cols[b])
    return np.column_stack(cols)


def frame_from_two_points(a, b, axis: str = "X", up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Orientation whose `axis` points from a to b.

    For axis X or Z the local Y axis stays as close to `up` as possible; for
    axis Y the local Z axis stays close to world Z. When the direction is
    parallel to that reference another world axis is used instead.
    """
    ax = AXES[axis.upper()]
    d = np.asarray(b, float) - np.asarray(a, float)
    if ax == 1:
        sec, refs = 2, ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    else:
        sec, refs = 1, (up, (0.0, 0.0, 1.0) if ax == 0 else (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    for ref in refs:
        try:
            return _orthonormal(ax, d, sec, np.asarray(ref, float))
        except ValueError as exc:
            if "coincide" in str(exc):
                raise
    raise ValueError("could not build an orientation from these points")  # pragma: no cover


_PLANE_SECOND = {0: 1, 1: 0, 2: 0}  # normal X -> Y along a->b, normal Y or Z -> X along a->b


def frame_from_plane(a, b, c, normal_axis: str = "Y") -> np.ndarray:
    """Orientation whose `normal_axis` is the normal of the plane through a, b,
    c (on the side of (b - a) x (c - a)), with the next in-plane axis (X, or Y
    when the normal is X) pointing along a->b."""
    a, b, c = (np.asarray(v, float) for v in (a, b, c))
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("the three points are in line")
    ax = AXES[normal_axis.upper()]
    return _orthonormal(ax, n, _PLANE_SECOND[ax], b - a)


def point_world(project, point_id: str, frame: float) -> np.ndarray:
    """World position of a solved point (or of a mesh used as a locator) at a frame."""
    node = project.find(point_id)
    if node.KIND == "mesh":
        return np.asarray(node.translate, float)
    g = project.group_of(point_id)
    M = group_to_world(project, g, frame)
    return M[:3, :3] @ np.asarray(node.pos, float) + M[:3, 3]


def to_group_rest(project, group, point_id: str, frame: float) -> np.ndarray:
    """A point's (or locator's) position in `group`'s rest space at a frame.

    A point of the same group is used as stored (rest space, frame-independent);
    anything else goes through world space at `frame`."""
    node = project.find(point_id)
    if node.KIND == "point" and project.group_of(point_id).id == group.id:
        return np.asarray(node.pos, float)
    X = point_world(project, point_id, frame)
    M = invert(group_to_world(project, group, frame))
    return M[:3, :3] @ X + M[:3, 3]
