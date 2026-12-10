"""Make Position Curves Consistent (3DE's Curve Editor Calc entry, written for
RexJaw): the rotation curves of a point group stay as they are and the
position curves are recalculated, frame by frame, so the group's calculated
points land on their 2D tracks again.

With the rotation held the position is linear: every tracked point gives a
ray, and the camera centre (or the object's offset) that best meets all rays
is one small least-squares solve per frame. Frames that see fewer than two
calculated points keep their position. No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command
from rexjaw.core.geometry import lineup_pose as LP
from rexjaw.core.geometry import xform
from rexjaw.core.solve import geometry as geo
from rexjaw.core.solve import transforms as T


def _skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rays(project, cam, group, frame: float):
    """(rest positions, unit rays in camera space) of the group's calculated
    points tracked at the frame."""
    view = xform.camera_view(project, cam, frame)
    intr = (view.fx, view.fy, view.cx, view.cy)
    X, D = [], []
    for p in group.points:
        if not p.solved:
            continue
        t = p.tracks.get(cam.id)
        if t is None:
            continue
        i = np.searchsorted(t.frames, int(round(frame)))
        if i >= len(t.frames) or t.frames[i] != int(round(frame)) or not t.valid[i]:
            continue
        uv = np.asarray(t.xy[i], float).reshape(1, 2)
        if view.distorting:
            uv = view.undistort(uv)
        if not np.all(np.isfinite(uv)):
            continue
        X.append(p.pos)
        D.append(geo.rays(uv, intr)[0])
    return np.asarray(X, float).reshape(-1, 3), np.asarray(D, float).reshape(-1, 3)


def consistent_offset(R: np.ndarray, X: np.ndarray, D: np.ndarray) -> np.ndarray | None:
    """t with R X + t on the rays D (camera space) in the least-squares sense."""
    if len(X) < 2:
        return None
    A = np.vstack([_skew(d) for d in D])
    b = np.concatenate([-_skew(d) @ (R @ x) for x, d in zip(X, D)])
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[-1] < 1e-9 * max(sv[0], 1e-300):
        return None
    return t


def position_consistent_cmds(project, cam, group) -> tuple[list[Command], int]:
    """Commands rewriting the position channels of the camera (camera group)
    or of the object group, on its keyed frames. (commands, frames changed)."""
    node = cam if group.kind == "camera" else group
    if not xform.has_motion(node):
        return [], 0
    frames = LP._frames(node, 0)
    worlds, changed = [], 0
    for f in frames:
        f = float(f)
        C = T.camera_to_world(cam, f)
        G = T.group_to_world(project, group, f) if node is group else np.eye(4)
        H = T.invert(C) @ G                         # rest -> camera
        X, D = _rays(project, cam, group, f)
        t = consistent_offset(H[:3, :3], X, D)
        if t is None:
            worlds.append(C if node is cam else G)
            continue
        Hn = H.copy()
        Hn[:3, 3] = t
        changed += 1
        worlds.append(T.invert(Hn) if node is cam else C @ Hn)
    if not changed:
        return [], 0
    if node is cam:
        rows, prev = [], None
        for f, M in zip(frames, worlds):
            if prev is None:
                prev = np.array([cam.value(c, float(f), 0.0) for c in LP.CH])
            prev = T.channels_from_transform(M, cam.rotation_order, prev)
            rows.append(prev)
        rows = np.array(rows)
    else:
        rows = LP._group_rows(project, group, frames, worlds)
    # rotations stay exactly as they were
    for k, name in enumerate(LP.CH[3:], start=3):
        rows[:, k] = [node.value(name, float(f), 0.0) for f in frames]
    return LP._channel_commands(node, frames, rows), changed
