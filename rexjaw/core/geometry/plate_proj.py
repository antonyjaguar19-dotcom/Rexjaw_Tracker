"""Geometry over the plate and the plate onto geometry, through the solved camera. No Qt.

Everything here works in full-resolution plate pixels (distorted, as the plate
shows them), through ``CameraView.project`` (pinhole + ``rexjaw.core.lens.distort``).
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry.xform import CameraView


def project_vertices(view: CameraView, verts_world) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distorted plate px (N, 2), depth (N,), in-front mask) of world vertices."""
    v = np.asarray(verts_world, np.float64).reshape(-1, 3)
    pc = v @ view.world2cam[:3, :3].T + view.world2cam[:3, 3]
    depth = -pc[:, 2]
    px, front = view.project(v)
    return px, depth, front


def edge_samples(verts: np.ndarray, edges: np.ndarray, k: int) -> np.ndarray:
    """(E * k, 2, 3) sub-segments of each edge, so distorted lines can bend."""
    if len(edges) == 0:
        return np.zeros((0, 2, 3))
    a, b = verts[edges[:, 0]], verts[edges[:, 1]]
    t = np.linspace(0, 1, k + 1)
    pts = a[:, None, :] + (b - a)[:, None, :] * t[None, :, None]       # (E, k+1, 3)
    return np.stack([pts[:, :-1], pts[:, 1:]], 2).reshape(-1, 2, 3)


def wire_on_plate(view: CameraView, verts_world, edges, k: int | None = None) -> np.ndarray:
    """(S, 2, 2) plate-pixel segments of a mesh's edges (behind-camera pieces dropped)."""
    if k is None:
        k = 8 if view.distorting else 1
    seg = edge_samples(np.asarray(verts_world, np.float64), np.asarray(edges), k)
    if not len(seg):
        return np.zeros((0, 2, 2))
    px, front = view.project(seg.reshape(-1, 3))
    px = px.reshape(-1, 2, 2)
    ok = front.reshape(-1, 2).all(1) & np.all(np.isfinite(px), (1, 2))
    return px[ok]


def texture_coords(view: CameraView, verts_world, normals=None) -> np.ndarray:
    """(N, 4) plate texture coordinates (x / W, y / H, valid, projector depth) for
    projecting the plate (the renderer interpolates them projectively).

    valid is 1 for vertices in front of the camera inside a small margin around the
    plate (and, with normals, facing the camera), else 0.
    """
    v = np.asarray(verts_world, np.float64).reshape(-1, 3)
    px, front = view.project(v)
    uv = px / np.array([view.width, view.height], np.float64)
    ok = front & np.all(np.isfinite(uv), 1) & np.all((uv > -0.25) & (uv < 1.25), 1)
    if normals is not None:
        to_cam = view.center - v
        ok &= np.einsum("ij,ij->i", np.asarray(normals), to_cam) > 0
    pc = v @ view.world2cam[:3, :3].T + view.world2cam[:3, 3]
    out = np.zeros((len(v), 4))
    out[:, :2] = np.where(np.isfinite(uv), uv, 0)
    out[:, 2] = ok
    out[:, 3] = np.where(ok, np.maximum(-pc[:, 2], 1e-9), 1.0)
    return out


def plate_grid(view: CameraView, nx: int = 33, ny: int = 19) -> tuple[np.ndarray, np.ndarray]:
    """Ideal-pixel grid over the plate and the plate texture coords it samples
    (the distorted position of each ideal pixel), to show an undistorted plate."""
    xs = np.linspace(0, view.width, nx)
    ys = np.linspace(0, view.height, ny)
    gx, gy = np.meshgrid(xs, ys)
    ideal = np.stack([gx.ravel(), gy.ravel()], 1)
    dist = view.distort(ideal)
    return ideal, dist / np.array([view.width, view.height], np.float64)
