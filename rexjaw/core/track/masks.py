"""Occlusion masks: polygons on the plate that pause tracking where they cover a point.

Stored in ``Project.extra["track"]["masks"][mask_id]``::

    {"name": "Pole", "camera_id": "...", "enabled": true,
     "first": 1001, "last": 1100,          # frames where the mask is active
     "keys": {"1001": [[x, y], ...], ...}}  # plate pixels, one polygon per key frame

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


def masks_for(project: Project, camera_id: str) -> dict[str, dict[str, Any]]:
    return {k: m for k, m in track_extra(project).get("masks", {}).items()
            if m.get("camera_id") == camera_id}


def mask_shape(mask: dict[str, Any], frame: int) -> np.ndarray | None:
    """(N, 2) polygon at a frame, or None when the mask is inactive there."""
    if not mask.get("enabled", True):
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
            poly = mask_shape(m, frame)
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
