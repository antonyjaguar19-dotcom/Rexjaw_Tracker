"""Radial distortion of the QC shots ("3DE4 Radial - Standard, Degree 4" with
only c2 and c4), written from the model's published definition and checked
against 3DE's removeDistortion2D (tools/qc/check_model.py).

Pixel coordinates are continuous, origin at the top-left image corner, y down.
"""
from __future__ import annotations

import numpy as np

from shots import FB_H, FB_W, H, W

R_FB = 0.5 * float(np.hypot(FB_W, FB_H))      # mm, half filmback diagonal


def px_to_dn(x, y, w=W, h=H):
    return (np.asarray(x) - w / 2) * (FB_W / w) / R_FB, (h / 2 - np.asarray(y)) * (FB_H / h) / R_FB


def dn_to_px(u, v, w=W, h=H):
    return np.asarray(u) * R_FB * (w / FB_W) + w / 2, h / 2 - np.asarray(v) * R_FB * (h / FB_H)


def undistort_dn(u, v, c2, c4):
    r2 = u * u + v * v
    k = 1 + c2 * r2 + c4 * r2 * r2
    return u * k, v * k


def distort_dn(u, v, c2, c4, iters=30):
    """Inverse of undistort_dn (Newton on the radius)."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    ru = np.hypot(u, v)
    r = ru.copy()
    for _ in range(iters):
        f = r * (1 + c2 * r * r + c4 * r ** 4) - ru
        df = 1 + 3 * c2 * r * r + 5 * c4 * r ** 4
        r = r - f / df
    s = np.where(ru > 1e-12, r / np.maximum(ru, 1e-12), 1.0)
    return u * s, v * s


def undistort_px(x, y, c2, c4):
    return dn_to_px(*undistort_dn(*px_to_dn(x, y), c2, c4))


def distort_px(x, y, c2, c4):
    return dn_to_px(*distort_dn(*px_to_dn(x, y), c2, c4))
