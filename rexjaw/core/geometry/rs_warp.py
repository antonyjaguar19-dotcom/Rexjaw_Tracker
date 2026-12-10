"""Remove Rolling Shutter (3DE's View menus): the plate as a global-shutter
camera would have seen it at the frame's time.

A rolling-shutter plate exposes row y at frame + readout * (y / H - 0.5).
With the solved camera path, a pixel of the global-shutter image at the
frame looks along a ray; the scene there is taken at the camera's Content
Distance (Attribute Editor, Rolling Shutter Compensation) or, when that is
0, at the median depth of the solved points. Where that world point lands on
the rolling-shutter plate is where the pixel's colour comes from.
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import xform


def content_depth(project, cam, frame: float) -> float:
    d = float(getattr(cam, "rs_content_distance", 0.0))
    if d > 0:
        return d
    view = xform.camera_view(project, cam, frame)
    _pts, X = xform.solved_points_world(project, frame)
    X = np.asarray(X, float).reshape(-1, 3)
    if len(X):
        z = (X - view.center) @ view.cam2world[:3, 2] * -1.0
        z = z[z > 0]
        if len(z):
            return float(np.median(z))
    return 1000.0


def active(cam) -> bool:
    return bool(getattr(cam, "rolling_shutter", False)) and float(getattr(cam, "rs_readout", 0.0)) > 0 \
        and xform.has_motion(cam)


def plate_of_global(project, cam, frame: float, xy, depth: float | None = None) -> np.ndarray:
    """Rolling-shutter plate pixels showing what global-shutter pixels `xy` see."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    view = xform.camera_view(project, cam, frame)
    d = content_depth(project, cam, frame) if depth is None else depth
    o, dirs = view.ray(xy, distorted=True)
    fwd = -view.cam2world[:3, 2]
    cosang = np.clip(dirs @ fwd, 1e-6, None)
    X = o + dirs * (d / cosang)[:, None]
    px, _front = xform.rolling_shutter_project(project, cam, frame, X)
    return px


def global_of_plate(project, cam, frame: float, px, depth: float | None = None, iterations: int = 4) -> np.ndarray:
    """Inverse of plate_of_global (fixed-point iteration)."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    g = px.copy()
    for _ in range(iterations):
        g = g - (plate_of_global(project, cam, frame, g, depth) - px)
    return g


def warp_map(project, cam, frame: float, step: int = 8) -> np.ndarray:
    """(h, w, 2) plate texture coordinates (x / W, y / H) of the global-shutter
    image on a grid every `step` pixels (texel centres)."""
    W, H = int(cam.width), int(cam.height)
    nx, ny = max(2, W // step), max(2, H // step)
    xs = (np.arange(nx) + 0.5) * W / nx
    ys = (np.arange(ny) + 0.5) * H / ny
    gx, gy = np.meshgrid(xs, ys)
    d = content_depth(project, cam, frame)
    px = plate_of_global(project, cam, frame, np.stack([gx.ravel(), gy.ravel()], 1), d)
    uv = np.stack([px[:, 0] / W, px[:, 1] / H], 1).reshape(ny, nx, 2)
    return np.nan_to_num(uv, nan=-1.0).astype(np.float32)
