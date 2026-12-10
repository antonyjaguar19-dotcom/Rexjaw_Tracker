"""Long-Lat Conversion (camera, Attribute Editor): footage shot as a long-lat
(equirectangular) image, worked on as a regular perspective image.

The long-lat image (W x H) covers longitude -180..180 degrees across and
latitude 90..-90 degrees down. The regular image (llc_resolution) looks
along longitude 0, latitude 0 with llc_hangle degrees across. Both are in
plate pixels, top-left origin. No Qt.
"""
from __future__ import annotations

import numpy as np


def _focal(rw: float, hangle: float) -> float:
    return rw / (2.0 * np.tan(np.radians(hangle) / 2.0))


def regular_to_longlat(xy, W: float, H: float, rw: float, rh: float, hangle: float) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    f = _focal(rw, hangle)
    x = (xy[:, 0] - rw / 2) / f
    y = -(xy[:, 1] - rh / 2) / f
    lon = np.arctan2(x, 1.0)
    lat = np.arctan2(y, np.hypot(x, 1.0))
    return np.stack([(lon / (2 * np.pi) + 0.5) * W, (0.5 - lat / np.pi) * H], 1)


def longlat_to_regular(xy, W: float, H: float, rw: float, rh: float, hangle: float) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    lon = (xy[:, 0] / W - 0.5) * 2 * np.pi
    lat = (0.5 - xy[:, 1] / H) * np.pi
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], 1)
    f = _focal(rw, hangle)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = d[:, 0] / d[:, 2] * f + rw / 2
        y = -d[:, 1] / d[:, 2] * f + rh / 2
    out = np.stack([x, y], 1)
    out[d[:, 2] <= 1e-9] = np.nan                     # behind the regular camera
    return out


def params(cam) -> tuple[float, float, float, float, float]:
    rw, rh = (float(v) for v in cam.llc_resolution)
    return float(cam.width or 1), float(cam.height or 1), rw, rh, float(cam.llc_hangle)


def convert_tracks_cmds(project, cam, points, to_regular: bool) -> list:
    """Convert Long-Lat Conversion to Regular (to_regular) / Regular to Long-Lat
    Conversion: the selected points' 2D tracks on `cam` moved between the two
    images. Positions behind the regular camera become invalid."""
    from rexjaw.core.commands import SetTrack
    from rexjaw.core.scene import Track2D

    W, H, rw, rh, ha = params(cam)
    out = []
    for p in points:
        t = p.tracks.get(cam.id)
        if t is None or not len(t.frames):
            continue
        xy = (longlat_to_regular if to_regular else regular_to_longlat)(t.xy, W, H, rw, rh, ha)
        ok = np.all(np.isfinite(xy), 1)
        xy = np.where(ok[:, None], xy, t.xy)
        out.append(SetTrack(p.id, cam.id, Track2D(t.frames.copy(), xy, t.valid & ok, t.keyed.copy())))
    return out


def warp_map(cam, step: int = 4) -> np.ndarray:
    """(h, w, 2) long-lat texture coords (x / W, y / H) of the regular image,
    sampled on the plate's own size (the regular image stretched to it)."""
    W, H, rw, rh, ha = params(cam)
    nx, ny = max(2, int(W) // step), max(2, int(H) // step)
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * rw / nx, (np.arange(ny) + 0.5) * rh / ny)
    ll = regular_to_longlat(np.stack([gx.ravel(), gy.ravel()], 1), W, H, rw, rh, ha)
    return np.stack([ll[:, 0] / W, ll[:, 1] / H], 1).reshape(ny, nx, 2).astype(np.float32)
