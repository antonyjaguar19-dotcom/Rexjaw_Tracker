"""Ray casting and closest points on triangle meshes (vectorised NumPy). No Qt."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hit:
    t: float                 # distance along the (unit) ray
    point: np.ndarray        # world hit position
    tri: int                 # triangle index
    bary: np.ndarray         # (w0, w1, w2) barycentric weights of the triangle corners


def ray_triangles(origin, direction, tris: np.ndarray, two_sided: bool = True) -> Hit | None:
    """Nearest hit of one ray with (M, 3, 3) triangles (Moller-Trumbore)."""
    o = np.asarray(origin, np.float64)
    d = np.asarray(direction, np.float64)
    if len(tris) == 0:
        return None
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12 if two_sided else det > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    good = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
    if not good.any():
        return None
    idx = np.where(good)[0]
    k = idx[np.argmin(t[idx])]
    return Hit(float(t[k]), o + t[k] * d, int(k), np.array([1 - u[k] - v[k], u[k], v[k]]))


def closest_point_triangles(x, tris: np.ndarray) -> tuple[np.ndarray, int, np.ndarray, float]:
    """Closest surface point to x over (M, 3, 3) triangles: (point, tri, bary, distance)."""
    x = np.asarray(x, np.float64)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, ac, ap = b - a, c - a, x - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = x - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = x - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    n = len(tris)
    w = np.zeros((n, 3))
    done = np.zeros(n, bool)

    def put(mask, w0, w1, w2):
        m = mask & ~done
        w[m, 0], w[m, 1], w[m, 2] = w0[m] if np.ndim(w0) else w0, w1[m] if np.ndim(w1) else w1, \
            w2[m] if np.ndim(w2) else w2
        done[m] = True

    one, zero = np.ones(n), np.zeros(n)
    put((d1 <= 0) & (d2 <= 0), one, zero, zero)
    put((d3 >= 0) & (d4 <= d3), zero, one, zero)
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - tv, tv, zero)
        put((d6 >= 0) & (d5 <= d6), zero, zero, one)
        vb = d5 * d2 - d1 * d6
        tw = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - tw, zero, tw)
        va = d3 * d6 - d5 * d4
        tu = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), zero, 1 - tu, tu)
        den = va + vb + vc
        den = np.where(np.abs(den) > 1e-300, den, 1.0)
        put(np.ones(n, bool), 1 - vb / den - vc / den, vb / den, vc / den)
    pts = w[:, :1] * a + w[:, 1:2] * b + w[:, 2:3] * c
    dist = np.linalg.norm(pts - x, axis=1)
    k = int(np.argmin(dist))
    return pts[k], k, w[k], float(dist[k])


def nearest_vertex_screen(screen_xy: np.ndarray, target, radius: float) -> int:
    """Index of the screen point nearest target within radius, or -1."""
    if len(screen_xy) == 0:
        return -1
    d = np.linalg.norm(np.asarray(screen_xy) - np.asarray(target, np.float64), axis=1)
    d = np.where(np.isfinite(d), d, np.inf)
    k = int(np.argmin(d))
    return k if d[k] <= radius else -1
