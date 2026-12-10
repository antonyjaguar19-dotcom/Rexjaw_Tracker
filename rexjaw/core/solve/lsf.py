"""LSF (least squares fit) of the Calc menu: the pose of the camera, or of an
object point group, fitted frame by frame to the 2D tracks of points whose 3D
positions are held (calculated or surveyed), the rest of the scene unchanged.

* Calc LSF - Single Frame Only: the camera at the current frame;
* Calc LSF - Current Point Group: the camera (camera group) or the object
  group over a frame range;
* LSF Sequence Tool: the same over a chosen range, keying every frame.

Each frame needs 4 or more points with a valid track and a 3D position. The
fit is a perspective-n-point solve on lens-corrected (ideal) pixels, refined
by Levenberg-Marquardt. No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import lineup_pose as LP
from rexjaw.core.geometry import xform
from rexjaw.core.solve import transforms as T

F = np.diag([1.0, -1.0, -1.0])
MIN_POINTS = 4


def _pos3d(p) -> np.ndarray | None:
    if p.solved:
        return np.asarray(p.pos, float)
    if p.survey != "free":
        return np.asarray(p.survey_pos, float)
    return None


def observations(project, cam, frame: int, group) -> tuple[np.ndarray, np.ndarray]:
    """(rest-space 3D (n, 3), ideal pixels (n, 2)) of the group's points at a frame."""
    view = xform.camera_view(project, cam, float(frame))
    X, uv = [], []
    for p in group.points:
        t = p.tracks.get(cam.id)
        X0 = _pos3d(p)
        if t is None or X0 is None:
            continue
        i = np.searchsorted(t.frames, frame)
        if i >= len(t.frames) or int(t.frames[i]) != int(frame) or not t.valid[i]:
            continue
        X.append(X0)
        uv.append(view.undistort(t.xy[i][None])[0])
    return np.array(X).reshape(-1, 3), np.array(uv).reshape(-1, 2)


def fit_world_to_cam(X: np.ndarray, uv: np.ndarray, view, guess: np.ndarray | None = None) -> np.ndarray:
    """4x4 transform of X (n, 3) into our camera space (y up, looking down -z)
    that best projects them onto uv."""
    import cv2

    K = np.array([[view.fx, 0, view.cx], [0, view.fy, view.cy], [0, 0, 1]], float)
    X = np.ascontiguousarray(X, np.float64)
    uv = np.ascontiguousarray(uv, np.float64)
    if guess is not None:
        R0, t0 = F @ guess[:3, :3], F @ guess[:3, 3]
        rv, _ = cv2.Rodrigues(np.ascontiguousarray(R0))
        ok, rv, tv = cv2.solvePnP(X, uv, K, None, rv, t0.reshape(3, 1).copy(), True,
                                  cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rv, tv = cv2.solvePnP(X, uv, K, None, flags=cv2.SOLVEPNP_SQPNP if len(X) >= 3 else
                                  cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("no fit")
    rv, tv = cv2.solvePnPRefineLM(X, uv, K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = F @ R, F @ tv.ravel()
    return M


def rms(X, uv, M, view) -> float:
    pc = X @ M[:3, :3].T + M[:3, 3]
    d = -pc[:, 2]
    pr = np.stack([view.cx + view.fx * pc[:, 0] / d, view.cy - view.fy * pc[:, 1] / d], 1)
    return float(np.sqrt(np.mean(np.sum((pr - uv) ** 2, 1))))


def lsf_cmds(project, cam, group, frames, whole_path: bool = False) -> tuple[list, dict]:
    """Commands keying the fitted pose on each frame; ({frame: rms px} of the
    frames fitted, frames skipped listed under key "skipped")."""
    from rexjaw.core.commands import SetCurve

    report: dict = {"skipped": []}
    camera_group = group.kind == "camera"
    node = cam if camera_group else group
    curves = {c: node.curves.get(c) for c in LP.CH}
    prev_row = None
    for f in [int(f) for f in frames]:
        X, uv = observations(project, cam, f, group)
        if len(X) < MIN_POINTS:
            report["skipped"].append(f)
            continue
        view = xform.camera_view(project, cam, float(f))
        if camera_group:
            guess = T.invert(T.camera_to_world(cam, float(f)))
        else:
            guess = T.invert(T.camera_to_world(cam, float(f))) @ T.group_to_world(project, group, float(f))
        try:
            M = fit_world_to_cam(X, uv, view, guess)
        except Exception:
            report["skipped"].append(f)
            continue
        report[f] = rms(X, uv, M, view)
        if camera_group:
            near = prev_row if prev_row is not None else np.array([cam.value(c, f, 0.0) for c in LP.CH])
            row = T.channels_from_transform(T.invert(M), cam.rotation_order, near)
        else:
            G = T.camera_to_world(cam, float(f)) @ M
            row = LP._group_rows(project, group, [f], [G])[0]
        prev_row = row
        for k, c in enumerate(LP.CH):
            curves[c] = LP._set_key(curves[c], f, float(row[k]))
    cmds = [SetCurve(node.id, c, curves[c]) for c in LP.CH if curves[c] is not None]
    if all(k == "skipped" for k in report):
        cmds = []
    return cmds, report
