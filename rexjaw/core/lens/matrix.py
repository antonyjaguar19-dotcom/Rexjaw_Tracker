"""The distortion matrix of the Distortion Grid window (F3): a grid of points
snapped onto the corners of a calibration chart on a frame, from which the
lens is calibrated.

Stored in ``Project.extra["dgrid"][camera_id]``::

    {"frames": {"<frame>": {"cols": C, "rows": R,
                            "pts": [[x, y], ...],          # plate px, row by row (R * C)
                            "status": ["released" | "manual" | "auto", ...],
                            "enabled": [true, ...]}}}

Point (i, j) (column i, row j) sits on chart corner (i, j): its chart
coordinates are (i, j) in squares. "released" points have not been placed
yet, "manual" were dragged by the artist, "auto" were snapped onto the
chart's corner. Only enabled, placed (manual / auto) points go into the
calibration. No Qt.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from rexjaw.core.commands import Command, SetData

KEY = "dgrid"
STATUSES = ("released", "manual", "auto")


def all_matrices(project) -> dict:
    return (project.extra or {}).get(KEY, {})


def matrix(project, cam_id: str, frame: int) -> dict | None:
    m = all_matrices(project).get(cam_id, {}).get("frames", {}).get(str(int(frame)))
    return copy.deepcopy(m) if m is not None else None


def set_cmd(project, cam_id: str, frame: int, m: dict | None, label: str = "Edit distortion matrix") -> Command:
    extra = copy.deepcopy(project.extra or {})
    cams = extra.setdefault(KEY, {})
    frames = cams.setdefault(cam_id, {}).setdefault("frames", {})
    if m is None:
        frames.pop(str(int(frame)), None)
    else:
        frames[str(int(frame))] = _clean(m)
    return SetData(project.id, "extra", extra, label)


def _clean(m: dict) -> dict:
    n = m["cols"] * m["rows"]
    return {"cols": int(m["cols"]), "rows": int(m["rows"]),
            "pts": np.asarray(m["pts"], float).reshape(n, 2).tolist(),
            "status": list(m["status"])[:n], "enabled": [bool(e) for e in m["enabled"]][:n]}


def regular(cols: int, rows: int, w: float, h: float, margin: float = 0.1) -> dict:
    """Reset Distortion Grid: a regular matrix over the image."""
    xs = np.linspace(w * margin, w * (1 - margin), cols)
    ys = np.linspace(h * margin, h * (1 - margin), rows)
    gx, gy = np.meshgrid(xs, ys)
    n = cols * rows
    return {"cols": cols, "rows": rows, "pts": np.stack([gx.ravel(), gy.ravel()], 1).tolist(),
            "status": ["released"] * n, "enabled": [True] * n}


def grid(m: dict) -> np.ndarray:
    return np.asarray(m["pts"], float).reshape(m["rows"], m["cols"], 2)


def _arr(m: dict, key: str) -> np.ndarray:
    return np.asarray(m[key], dtype=object if key == "status" else bool).reshape(m["rows"], m["cols"])


def _pack(P: np.ndarray, S: np.ndarray, E: np.ndarray) -> dict:
    r, c = P.shape[:2]
    return {"cols": c, "rows": r, "pts": P.reshape(-1, 2).tolist(), "status": [str(s) for s in S.ravel()],
            "enabled": [bool(e) for e in E.ravel()]}


def add_side(m: dict, side: str) -> dict:
    """Add Points: one more column (left / right) or row (top / bottom),
    continued from the two nearest ones."""
    P, S, E = grid(m), _arr(m, "status"), _arr(m, "enabled")
    if side in ("left", "right"):
        if P.shape[1] < 2:
            return m
        a, b = (P[:, 0], P[:, 1]) if side == "left" else (P[:, -1], P[:, -2])
        new = (2 * a - b)[:, None]
        nS, nE = np.full((P.shape[0], 1), "released", object), np.ones((P.shape[0], 1), bool)
        P = np.concatenate([new, P] if side == "left" else [P, new], 1)
        S = np.concatenate([nS, S] if side == "left" else [S, nS], 1)
        E = np.concatenate([nE, E] if side == "left" else [E, nE], 1)
    else:
        if P.shape[0] < 2:
            return m
        a, b = (P[0], P[1]) if side == "top" else (P[-1], P[-2])
        new = (2 * a - b)[None]
        nS, nE = np.full((1, P.shape[1]), "released", object), np.ones((1, P.shape[1]), bool)
        P = np.concatenate([new, P] if side == "top" else [P, new], 0)
        S = np.concatenate([nS, S] if side == "top" else [S, nS], 0)
        E = np.concatenate([nE, E] if side == "top" else [E, nE], 0)
    return _pack(P, S, E)


def delete_side(m: dict, side: str) -> dict:
    """Delete Points: the outer column or row."""
    P, S, E = grid(m), _arr(m, "status"), _arr(m, "enabled")
    sl = {"left": (slice(None), slice(1, None)), "right": (slice(None), slice(None, -1)),
          "top": (slice(1, None), slice(None)), "bottom": (slice(None, -1), slice(None))}[side]
    if (side in ("left", "right") and P.shape[1] <= 2) or (side in ("top", "bottom") and P.shape[0] <= 2):
        return m
    return _pack(P[sl], S[sl], E[sl])


def set_status(m: dict, idx, status: str) -> dict:
    m = copy.deepcopy(m)
    for i in idx:
        m["status"][i] = status
    return m


def set_enabled(m: dict, idx, on: bool) -> dict:
    m = copy.deepcopy(m)
    for i in idx:
        m["enabled"][i] = bool(on)
    return m


def move(m: dict, i: int, xy) -> dict:
    m = copy.deepcopy(m)
    m["pts"][i] = [float(xy[0]), float(xy[1])]
    m["status"][i] = "manual"
    return m


def transform(m: dict, idx, dx=0.0, dy=0.0, s=1.0, r=0.0) -> dict:
    """Transform Matrix Points: move, scale and rotate points about their centre."""
    m = copy.deepcopy(m)
    idx = list(idx) or list(range(len(m["pts"])))
    P = np.asarray(m["pts"], float)
    c = P[idx].mean(0)
    a = np.radians(r)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    P[idx] = (P[idx] - c) @ R.T + c + (dx, dy)
    m["pts"] = P.tolist()
    return m


def spacing(m: dict) -> float:
    P = grid(m)
    d = []
    if P.shape[1] > 1:
        d.append(np.linalg.norm(np.diff(P, axis=1), axis=2).ravel())
    if P.shape[0] > 1:
        d.append(np.linalg.norm(np.diff(P, axis=0), axis=2).ravel())
    return float(np.median(np.concatenate(d))) if d else 20.0


def snap(m: dict, img: np.ndarray, idx=None, noise: float = 0.2) -> tuple[dict, int]:
    """Snap: move matrix points onto the chart corner nearest to them
    (sub-pixel corner refinement). A point that would move further than
    `noise` times the matrix spacing is left where it is. Returns the matrix
    and how many points snapped."""
    import cv2

    from rexjaw.core.lens.calib_grid import to_gray8

    m = copy.deepcopy(m)
    g = to_gray8(img)
    sp = spacing(m)
    win = int(np.clip(sp * 0.3, 3, 25))
    idx = list(range(len(m["pts"]))) if idx is None else list(idx)
    idx = [i for i in idx if m["enabled"][i]]
    if not idx:
        return m, 0
    P = np.asarray([m["pts"][i] for i in idx], np.float32).reshape(-1, 1, 2) - 0.5
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    try:
        Q = cv2.cornerSubPix(g, P.copy(), (win, win), (-1, -1), crit).reshape(-1, 2) + 0.5
    except cv2.error:
        return m, 0
    n = 0
    for i, q, p0 in zip(idx, Q, P.reshape(-1, 2) + 0.5):
        h, w = g.shape[:2]
        if not (0 <= q[0] < w and 0 <= q[1] < h) or np.linalg.norm(q - p0) > max(1.0, noise * sp * 2.5):
            continue
        m["pts"][i] = [float(q[0]), float(q[1])]
        m["status"][i] = "auto"
        n += 1
    return m, n


def from_detection(det) -> dict:
    """A matrix from a found chart (GridDetection): every corner placed (auto)."""
    c, r = det.pattern
    P = np.full((r, c, 2), np.nan)
    for (bx, by), xy in zip(np.asarray(det.board, float), np.asarray(det.corners, float)):
        P[int(round(by)), int(round(bx))] = xy
    S = np.where(np.isnan(P[..., 0]), "released", "auto").astype(object)
    P = np.nan_to_num(P)
    return _pack(P, S, np.ones((r, c), bool))


def to_detection(m: dict, frame: int):
    """The placed, enabled points as a GridDetection for the calibration."""
    from rexjaw.core.lens.calib_grid import GridDetection

    P = grid(m)
    S, E = _arr(m, "status"), _arr(m, "enabled")
    ok = (S != "released") & E
    jj, ii = np.nonzero(ok)
    if len(ii) < 6:
        return None
    return GridDetection(int(frame), (m["cols"], m["rows"]), P[jj, ii].astype(np.float64),
                         np.stack([ii, jj], 1).astype(np.float64))


def distorted_regular(m: dict, model, params, ctx) -> dict:
    """Smart Reset Matrix: the matrix's corner points placed through the
    current lens distortion (a straight chart seen through the lens)."""
    P = grid(m).reshape(-1, 2)
    c0, c1 = P[0], P[-1]
    r, c = m["rows"], m["cols"]
    xs = np.linspace(c0[0], c1[0], c)
    ys = np.linspace(c0[1], c1[1], r)
    gx, gy = np.meshgrid(xs, ys)
    flat = np.stack([gx.ravel(), gy.ravel()], 1)
    D = model.distort(flat, params, ctx)
    out = _pack(np.asarray(D, float).reshape(r, c, 2), np.full((r, c), "released", object),
                np.asarray(m["enabled"], bool).reshape(r, c))
    return out


def from_stmap(st: np.ndarray, cols: int, rows: int, margin: float = 0.05) -> dict:
    """Convert stMap Image File to Matrix: an ST map gives, for every pixel of
    the undistorted image, where to read the distorted plate. The matrix is a
    regular grid in the undistorted image, placed where the map sends it."""
    h, w = st.shape[:2]
    xs = np.linspace(w * margin, w * (1 - margin), cols)
    ys = np.linspace(h * margin, h * (1 - margin), rows)
    out = np.zeros((rows, cols, 2))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            s, t = st[min(h - 1, int(y)), min(w - 1, int(x)), :2]
            out[j, i] = (float(s) * w, (1.0 - float(t)) * h)
    return _pack(out, np.full((rows, cols), "auto", object), np.ones((rows, cols), bool))


def nearest(m: dict, xy, radius: float) -> int | None:
    P = np.asarray(m["pts"], float)
    d = np.linalg.norm(P - np.asarray(xy, float), axis=1)
    i = int(np.argmin(d))
    return i if d[i] <= radius else None


def to_points_cmds(project, cam, group, m: dict, frame: int, prefix: str = "matrix") -> tuple[list[Command], list]:
    """Create Regular Points from Matrix: a 2D point (key at the frame) for
    every placed, enabled matrix point."""
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Point, Track2D

    taken = {p.name for p in project.points()}
    cmds, made = [], []
    for k, (xy, s, e) in enumerate(zip(m["pts"], m["status"], m["enabled"])):
        if s == "released" or not e:
            continue
        name = f"{prefix}_{k // m['cols']:02d}_{k % m['cols']:02d}"
        while name in taken:
            name += "_"
        taken.add(name)
        p = Point(name=name)
        p.tracks[cam.id] = Track2D(np.array([frame]), np.array([xy], float), np.array([True]), np.array([True]))
        cmds.append(AddNode(p, group.id))
        made.append(p)
    return cmds, made


def summary(m: dict | None) -> dict[str, Any]:
    if m is None:
        return {"points": 0}
    st = list(m["status"])
    return {"points": len(st), "auto": st.count("auto"), "manual": st.count("manual"),
            "released": st.count("released"), "disabled": sum(1 for e in m["enabled"] if not e)}
