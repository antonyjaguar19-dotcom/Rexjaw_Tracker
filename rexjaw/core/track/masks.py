"""Occlusion masks: polygons on the plate that pause tracking where they cover a point.

Stored in ``Project.extra["track"]["masks"][mask_id]``::

    {"name": "Pole", "camera_id": "...", "enabled": true,
     "first": 1001, "last": 1100,          # frames where the mask is active
     "keys": {"1001": [[x, y], ...], ...}}  # plate pixels, one polygon per key frame

Autotracking masks carry ``"auto": true``: they tell the autotracker where
not to look and never pause manual tracking. A spline mask
(``"spline": true``) is drawn and tested through a closed Catmull-Rom curve
of its vertices (CVs); ``"linear": [bool per CV]`` makes a CV a corner.
``"visible": false`` hides a mask in the view.

All keys of a mask have the same number of vertices. Between key frames the
vertices are interpolated linearly; before the first and after the last key
the shape holds. A point whose centre lies inside an active mask is not
matched on that frame: the frame is written as invalid (at the predicted
position) and tracking resumes when the point comes out.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from rexjaw.core.scene import Project, new_id
from rexjaw.core.track.data import SetTrackExtra, track_extra


def masks_for(project: Project, camera_id: str, auto: bool | None = None) -> dict[str, dict[str, Any]]:
    """Masks of a camera; auto=True only autotracking masks, False only
    occlusion masks, None both."""
    return {k: m for k, m in track_extra(project).get("masks", {}).items()
            if m.get("camera_id") == camera_id and (auto is None or bool(m.get("auto")) == auto)}


def outline(mask: dict[str, Any], poly: np.ndarray | None, samples: int = 8) -> np.ndarray | None:
    """The drawn / tested shape: the CVs themselves, or a spline mask's closed
    Catmull-Rom curve through them (linear CVs stay corners)."""
    if poly is None or not mask.get("spline") or len(poly) < 3:
        return poly
    n = len(poly)
    lin = list(mask.get("linear", [])) + [False] * n
    out = []
    for i in range(n):
        p0, p1, p2, p3 = poly[(i - 1) % n], poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        if lin[i] or lin[(i + 1) % n]:
            out.append(p1)
            continue
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.asarray(out, np.float64)


def map_keys(mask: dict[str, Any], fn) -> dict[str, Any]:
    """Copy of a mask with fn(polygon (N, 2)) -> polygon applied to every key."""
    m = {**mask, "keys": {k: np.asarray(fn(np.asarray(v, float)), float).tolist()
                          for k, v in mask.get("keys", {}).items()}}
    return m


def delete_cvs(mask: dict[str, Any], idx) -> dict[str, Any] | None:
    """Mask without the CVs `idx` (None when fewer than 3 would be left)."""
    idx = set(int(i) for i in idx)
    n = len(next(iter(mask.get("keys", {}).values()), []))
    keep = [i for i in range(n) if i not in idx]
    if len(keep) < 3:
        return None
    m = map_keys(mask, lambda p: p[keep])
    if "linear" in mask:
        lin = list(mask["linear"]) + [False] * n
        m["linear"] = [lin[i] for i in keep]
    return m


def sync_keys(masks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synchronize Keyframes: every mask keyed at every key frame of any of them
    (the shape there as it is now)."""
    frames = sorted({int(k) for m in masks for k in m.get("keys", {})})
    out = []
    for m in masks:
        mm = {**m, "keys": dict(m.get("keys", {}))}
        for f in frames:
            if str(f) not in mm["keys"]:
                poly = mask_polygon(m, f)
                if poly is not None:
                    mm["keys"][str(f)] = poly.tolist()
        out.append(mm)
    return out


def join(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Join Masks: one mask around both (their convex hull at each key frame)."""
    from scipy.spatial import ConvexHull

    frames = sorted({int(k) for m in (a, b) for k in m.get("keys", {})})
    keys = {}
    n = 0
    hulls = {}
    for f in frames:
        P = np.vstack([mask_polygon(a, f), mask_polygon(b, f)])
        h = P[ConvexHull(P).vertices]
        hulls[f] = h
        n = max(n, len(h))
    for f, h in hulls.items():       # same CV count on every key: resample along the outline
        keys[str(f)] = _resample(h, n).tolist()
    return {**a, "name": f"{a.get('name', 'Mask')}+{b.get('name', 'Mask')}", "keys": keys,
            "first": min(int(a.get("first", 0)), int(b.get("first", 0))),
            "last": max(int(a.get("last", 0)), int(b.get("last", 0))), "linear": [False] * n}


def _resample(poly: np.ndarray, n: int) -> np.ndarray:
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def split(mask: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Split Masks: two masks, each holding one half of the CVs (closed again)."""
    n = len(next(iter(mask.get("keys", {}).values()), []))
    if n < 6:
        return None
    h = n // 2
    a = map_keys(mask, lambda p: p[: h + 1])
    b = map_keys(mask, lambda p: np.vstack([p[h:], p[:1]]))
    lin = list(mask.get("linear", [])) + [False] * n
    a["linear"], b["linear"] = lin[: h + 1], lin[h:] + lin[:1]
    a["name"], b["name"] = f"{mask.get('name', 'Mask')} a", f"{mask.get('name', 'Mask')} b"
    return a, b


def mask_visible_at(mask: dict[str, Any], frame: int) -> bool:
    """Whether a mask is visible/active at `frame`, following keyed visibility."""
    vk = mask.get("vis_keys")
    if vk:
        keys = sorted(int(k) for k in vk)
        prior = [k for k in keys if k <= frame]
        if prior:
            return bool(vk[str(prior[-1])])
    return bool(mask.get("visible", True))


def mask_shape(mask: dict[str, Any], frame: int) -> np.ndarray | None:
    """(N, 2) polygon at a frame, or None when the mask is inactive there."""
    if not mask.get("enabled", True) or not mask_visible_at(mask, frame):
        return None
    if not (int(mask.get("first", -10**9)) <= frame <= int(mask.get("last", 10**9))):
        return None
    return mask_polygon(mask, frame)


def mask_polygon(mask: dict[str, Any], frame: int) -> np.ndarray | None:
    """Interpolated polygon at a frame, ignoring the active range."""
    keys = mask.get("keys", {})
    if not keys:
        return None
    kf = sorted(int(k) for k in keys)
    if frame <= kf[0]:
        return np.asarray(keys[str(kf[0])], np.float64)
    if frame >= kf[-1]:
        return np.asarray(keys[str(kf[-1])], np.float64)
    i = int(np.searchsorted(kf, frame, side="right")) - 1
    a, b = kf[i], kf[i + 1]
    pa, pb = np.asarray(keys[str(a)], np.float64), np.asarray(keys[str(b)], np.float64)
    t = (frame - a) / (b - a)
    return pa * (1 - t) + pb * t


def inside(poly: np.ndarray, x: float, y: float) -> bool:
    """Even-odd point-in-polygon test."""
    n = len(poly)
    if n < 3:
        return False
    xs, ys = poly[:, 0], poly[:, 1]
    j = np.roll(np.arange(n), 1)
    cond = (ys > y) != (ys[j] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = (xs[j] - xs) * (y - ys) / (ys[j] - ys) + xs
    return bool(np.count_nonzero(cond & (x < xc)) % 2)


class MaskSet:
    """Fast lookup: is plate point (x, y) covered on a frame?"""

    def __init__(self, masks: list[dict[str, Any]]):
        self.masks = [m for m in masks if m.get("keys")]

    def covered(self, frame: int, x: float, y: float) -> bool:
        for m in self.masks:
            poly = outline(m, mask_shape(m, frame))
            if poly is not None and inside(poly, x, y):
                return True
        return False


def new_mask(camera_id: str, polygon, frame: int, first: int, last: int, name: str = "Mask") -> dict:
    return {"name": name, "camera_id": camera_id, "enabled": True, "first": int(first),
            "last": int(last), "keys": {str(int(frame)): np.asarray(polygon, float).tolist()}}


def add_mask_cmd(mask: dict, mask_id: str = "") -> tuple[str, SetTrackExtra]:
    mid = mask_id or new_id()
    return mid, SetTrackExtra(("masks", mid), mask, "Add mask")


def set_mask_cmd(mask_id: str, mask: dict | None, label: str = "Edit mask") -> SetTrackExtra:
    return SetTrackExtra(("masks", mask_id), mask, label if mask is not None else "Delete mask")


def keyed_mask(mask: dict, frame: int, polygon) -> dict:
    """Copy of a mask with its shape keyed at a frame."""
    m = {**mask, "keys": dict(mask.get("keys", {}))}
    m["keys"][str(int(frame))] = np.asarray(polygon, float).tolist()
    return m
