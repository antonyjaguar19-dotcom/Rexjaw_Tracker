"""Hot loops of the solver: C++ (rexjaw._solve) when built, NumPy otherwise.

Both paths give the same numbers (tests/test_phase5_native.py checks it).
Set REXJAW_SOLVE_NUMPY=1 to force the NumPy path.
"""
from __future__ import annotations

import os

import numpy as np

_mod = None
if not os.environ.get("REXJAW_SOLVE_NUMPY"):
    try:
        from rexjaw import _solve as _mod  # type: ignore[attr-defined,no-redef]
    except ImportError:  # pragma: no cover - depends on the local build
        _mod = None


def available() -> bool:
    return _mod is not None


def project_numpy(R, C, intr, X):
    xc = np.einsum("nji,nj->ni", R, X - C)      # R^T (X - C)
    depth = -xc[:, 2]
    safe = np.where(np.abs(depth) < 1e-300, 1e-300, depth)
    u = intr[:, 2] + intr[:, 0] * xc[:, 0] / safe
    v = intr[:, 3] - intr[:, 1] * xc[:, 1] / safe
    return np.stack([u, v], 1), depth


def project(R, C, intr, X):
    """Pinhole projection per observation.

    R (n,3,3) camera-to-world rotation, C (n,3) camera centre, intr (n,4)
    fx fy cx cy, X (n,3) world points. Camera looks down -Z, pixel y down.
    Returns uv (n,2) and depth (n,) (positive in front of the camera).
    """
    if _mod is not None and len(X) > 256:
        uvd = _mod.project(np.ascontiguousarray(R, np.float64), np.ascontiguousarray(C, np.float64),
                           np.ascontiguousarray(intr, np.float64), np.ascontiguousarray(X, np.float64))
        return uvd[:, :2], uvd[:, 2]
    return project_numpy(R, C, intr, X)


def point_blocks_numpy(JE_vals, pt, n_pts):
    """Sum of J^T J 3x3 blocks per point. JE_vals (m, 2, 3) per observation."""
    blk = np.einsum("nai,naj->nij", JE_vals, JE_vals)
    out = np.zeros((n_pts, 3, 3))
    np.add.at(out, pt, blk)
    return out


def point_blocks(JE_vals, pt, n_pts):
    if _mod is not None and len(pt) > 256:
        return _mod.point_blocks(np.ascontiguousarray(JE_vals, np.float64),
                                 np.ascontiguousarray(pt, np.int64), int(n_pts))
    return point_blocks_numpy(JE_vals, pt, n_pts)
