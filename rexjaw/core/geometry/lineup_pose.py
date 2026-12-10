"""Interactive lineup in the 2D view (3DE-style): move the camera or an object
point group by dragging over the plate, and line up from surveyed points.

Everything here works on the pose at one frame and turns a new pose into
undoable curve commands:

* camera: ``camera_commands`` either moves the whole camera path rigidly
  (``whole_shot``; the solved path keeps its shape) or keys the current frame.
* object point group: ``object_commands`` moves the object the same way, in
  the camera's view, on every key (or keys the current frame).

Gestures (``gesture_pose``) are computed in ideal (undistorted) pixels, so the
3D point under the mouse follows the mouse whatever the lens:

* rotate (pan / tilt): the scene under the cursor follows the cursor; with a
  pivot, the camera orbits the pivot and the pivot stays put on the plate;
* pan: the camera slides parallel to the image plane, the scene at the pivot's
  (or the scene's) depth follows the cursor;
* dolly: the camera moves along its view axis (towards the pivot with one);
* roll: rotation about the view axis (about the ray through the pivot).

Survey lineup (``survey_lineup``): surveyed points (survey "exact",
"approximate" or "lineup", 3DE's "Lineup Only Surveyed") with a 2D position at the frame fix the pose: 1 or 2 points
turn the camera only, 3 or more give the full pose, 4 or more can solve the
focal length too. ``drag_targets`` builds the targets for dragging one
surveyed point while the others stay on their 2D tracks (3DE's "lineup only"
point drag).

Conventions: camera-to-world C, camera looks down -Z, +Y up; ``H`` is the
transform from a group's rest coordinates to camera coordinates
(``inv(C)`` for the camera group, ``inv(C) @ G`` for an object group).

No Qt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexjaw.core.commands import Command, SetCurve
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T

CH = ("tx", "ty", "tz", "rx", "ry", "rz")


# ------------------------------------------------------------------ helpers


def rot(axis, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    n = np.linalg.norm(a)
    if n < 1e-15 or abs(angle_rad) < 1e-15:
        return np.eye(3)
    return T.rotvec_to_matrix(a / n * angle_rad)


def rot_between(a, b) -> np.ndarray:
    """Smallest rotation taking direction a to direction b."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    ax = np.cross(a, b)
    s, c = np.linalg.norm(ax), float(np.dot(a, b))
    if s < 1e-15:
        return np.eye(3)
    return rot(ax, np.arctan2(s, c))


def about_point(R3: np.ndarray, p) -> np.ndarray:
    """4x4 rotation R3 about the point p."""
    M = np.eye(4)
    M[:3, :3] = R3
    M[:3, 3] = np.asarray(p, np.float64) - R3 @ np.asarray(p, np.float64)
    return M


def cam_dir(view, uv) -> np.ndarray:
    """Camera-space direction (z = -1) through an ideal pixel."""
    u, v = float(uv[0]), float(uv[1])
    return np.array([(u - view.cx) / view.fx, -(v - view.cy) / view.fy, -1.0])


def depth_of(view, p_world) -> float:
    pc = xform.apply(view.world2cam, np.asarray(p_world, np.float64).reshape(1, 3))[0]
    return float(-pc[2])


def scene_depth(project, view, frame) -> float:
    """Median depth of the solved points in front of the camera (100 if none)."""
    _pts, X = xform.solved_points_world(project, frame)
    if len(X):
        pc = xform.apply(view.world2cam, X)
        z = -pc[:, 2]
        z = z[z > 1e-6]
        if len(z):
            return float(np.median(z))
    return 100.0


# ------------------------------------------------------------------ gestures


def gesture_pose(view, kind: str, uv0, uv1, *, pivot=None, depth: float = 100.0,
                 deg_per_px: float = 0.15, dolly_per_px: float = 0.004) -> np.ndarray:
    """New camera-to-world matrix at the view's frame for a drag from ideal pixel
    uv0 to uv1. kind: rotate | pan | dolly | roll."""
    C = np.array(view.cam2world, np.float64)
    R = C[:3, :3]
    d0, d1 = cam_dir(view, uv0), cam_dir(view, uv1)
    dx, dy = float(uv1[0] - uv0[0]), float(uv1[1] - uv0[1])
    # screen pixels of the drag (ideal px / zoom does not matter for angles)
    if kind == "rotate":
        if pivot is None:
            # the world direction under the cursor at the press is under it now
            Q = rot_between(d1, d0)
            out = C.copy()
            out[:3, :3] = R @ Q
            return out
        a = np.radians(deg_per_px)
        Rw = rot(R[:, 1], -dx * a) @ rot(R[:, 0], -dy * a)
        return about_point(Rw, pivot) @ C
    if kind == "pan":
        z = depth_of(view, pivot) if pivot is not None else depth
        z = max(z, 1e-6)
        t = (d0 - d1) * z
        t[2] = 0.0
        out = C.copy()
        out[:3, 3] = C[:3, 3] + R @ t
        return out
    if kind == "dolly":
        z = depth_of(view, pivot) if pivot is not None else depth
        z = max(z, 1e-6)
        s = dx * dolly_per_px * z           # drag right: move in
        if pivot is not None:
            pc = xform.apply(view.world2cam, np.asarray(pivot, np.float64).reshape(1, 3))[0]
            axis = pc / np.linalg.norm(pc)
        else:
            axis = np.array([0.0, 0.0, -1.0])
        out = C.copy()
        out[:3, 3] = C[:3, 3] + R @ (axis * s)
        return out
    if kind == "roll":
        if pivot is not None:
            pc = xform.apply(view.world2cam, np.asarray(pivot, np.float64).reshape(1, 3))[0]
            axis = pc / np.linalg.norm(pc)
            centre = np.array([view.cx + view.fx * pc[0] / -pc[2], view.cy - view.fy * pc[1] / -pc[2]])
        else:
            axis = np.array([0.0, 0.0, -1.0])
            centre = np.array([view.cx, view.cy])
        a0 = np.arctan2(uv0[1] - centre[1], uv0[0] - centre[0])
        a1 = np.arctan2(uv1[1] - centre[1], uv1[0] - centre[0])
        ang = float(np.angle(np.exp(1j * (a1 - a0))))
        # image y runs down: turning the drag clockwise on screen turns the scene clockwise
        Q = rot(axis, -ang if axis[2] < 0 else ang)
        out = C.copy()
        out[:3, :3] = R @ Q
        return out
    raise ValueError(f"unknown gesture {kind!r}")


# ------------------------------------------------------------------ commands


def _set_key(c: Curve | None, frame: int, value: float) -> Curve:
    if c is None or not len(c):
        return Curve([frame], [value], c.interp if c is not None else "linear")
    new = c.copy()
    i = int(np.searchsorted(new.frames, frame))
    if i < len(new.frames) and new.frames[i] == frame:
        new.values[i] = value
        return new
    tang = None if new.tangents is None else np.insert(new.tangents, i, 0)
    slopes = None if new.slopes is None else np.insert(new.slopes, i, [np.nan, np.nan], axis=0)
    return Curve(np.insert(new.frames, i, frame), np.insert(new.values, i, value), new.interp, tang, slopes)


def _channel_commands(node, frames, rows) -> list[Command]:
    """SetCurve commands writing channel rows (n, 6) at frames on tx..rz."""
    frames = np.asarray(frames, np.int64)
    out = []
    for k, name in enumerate(CH):
        old = node.curves.get(name)
        interp = old.interp if old is not None else "linear"
        if old is not None and len(old) == len(frames) and np.array_equal(old.frames, frames):
            new = old.copy()
            new.values = np.asarray(rows[:, k], np.float64).copy()
        else:
            new = Curve(frames, rows[:, k], interp)
        out.append(SetCurve(node.id, name, new))
    return out


def _key_frame_commands(node, frame: int, row) -> list[Command]:
    return [SetCurve(node.id, name, _set_key(node.curves.get(name), int(frame), float(row[k])))
            for k, name in enumerate(CH)]


def _frames(node, frame) -> np.ndarray:
    fr = xform.frames_of([node], CH)
    if not len(fr):
        return np.array([int(round(frame))])
    return np.asarray(fr, np.int64)


def camera_commands(cam, frame: float, new_C: np.ndarray, whole_shot: bool = True) -> list[Command]:
    """Commands that give the camera the pose new_C at `frame`: the whole path is
    moved rigidly (whole_shot) or only the frame is keyed."""
    f0 = int(round(frame))
    old = T.camera_to_world(cam, float(f0))
    if not whole_shot or not xform.has_motion(cam):
        near = np.array([cam.value(c, f0, 0.0) for c in CH])
        row = T.channels_from_transform(new_C, cam.rotation_order, near)
        return _key_frame_commands(cam, f0, row)
    D = np.asarray(new_C, np.float64) @ T.invert(old)
    frames = _frames(cam, f0)
    rows, prev = [], None
    for f in frames:
        M = D @ T.camera_to_world(cam, float(f))
        if prev is None:
            prev = np.array([cam.value(c, float(f), 0.0) for c in CH])
        prev = T.channels_from_transform(M, cam.rotation_order, prev)
        rows.append(prev)
    return _channel_commands(cam, frames, np.array(rows))


def _group_rows(project, group, frames, new_world) -> np.ndarray:
    """Motion channel rows of a group for new world transforms G' (one per frame)."""
    P0 = T.pivot_frame(group)
    rows, prev = [], None
    for f, Gn in zip(frames, new_world):
        G = T.group_to_world(project, group, float(f))
        L = T.group_local_to_parent(group, float(f))
        parent = G @ T.invert(L)
        Ln = T.invert(parent) @ Gn
        Mo = T.invert(P0) @ Ln @ P0
        if prev is None:
            prev = np.array([group.value(c, float(f), 0.0) for c in CH])
        prev = T.channels_from_transform(Mo, group.rotation_order, prev)
        rows.append(prev)
    return np.array(rows)


def object_commands(project, group, cam, frame: float, new_C: np.ndarray, whole_shot: bool = True
                    ) -> list[Command]:
    """Move an object point group so that it looks, through the (unchanged)
    camera, as the scene would through a camera at new_C: G' = C inv(Δ) inv(C) G
    with Δ = inv(C) new_C (the camera-space move), on every key or at the frame."""
    f0 = int(round(frame))
    C0 = T.camera_to_world(cam, float(f0))
    delta_inv = T.invert(T.invert(C0) @ np.asarray(new_C, np.float64))
    frames = _frames(group, f0) if whole_shot and xform.has_motion(group) else np.array([f0])
    new_world = []
    for f in frames:
        C = T.camera_to_world(cam, float(f))
        new_world.append(C @ delta_inv @ T.invert(C) @ T.group_to_world(project, group, float(f)))
    rows = _group_rows(project, group, frames, new_world)
    if len(frames) == 1 and not (whole_shot and xform.has_motion(group)):
        return _key_frame_commands(group, f0, rows[0])
    return _channel_commands(group, frames, rows)


def object_pose_commands(project, group, frame: float, new_G: np.ndarray, whole_shot: bool = True
                         ) -> list[Command]:
    """Commands that give an object group the world pose new_G at `frame`
    (moving the whole object path rigidly in the world, or keying the frame)."""
    f0 = int(round(frame))
    G0 = T.group_to_world(project, group, float(f0))
    if whole_shot and xform.has_motion(group):
        frames = _frames(group, f0)
        D = np.asarray(new_G, np.float64) @ T.invert(G0)
        rows = _group_rows(project, group, frames,
                           [D @ T.group_to_world(project, group, float(f)) for f in frames])
        return _channel_commands(group, frames, rows)
    rows = _group_rows(project, group, [f0], [np.asarray(new_G, np.float64)])
    return _key_frame_commands(group, f0, rows[0])


# ------------------------------------------------------------------ survey


@dataclass
class Constraint:
    point_id: str
    local: np.ndarray       # survey position, in the group's rest coordinates (world for the camera group)
    uv: np.ndarray          # ideal pixel it must land on
    from_track: bool
    weight: float = 1.0     # how much it counts (surveyed tracks far more than a gesture's wish)


def surveyed(group) -> list:
    return [p for p in group.points if p.survey in ("exact", "approximate", "lineup")]


SURVEY_KINDS = ("exact", "approximate", "lineup")


def survey_constraints(project, cam, frame: float, group, view=None, kinds=SURVEY_KINDS) -> list[Constraint]:
    """Surveyed points of a group (survey mode in ``kinds``) with a valid 2D
    track at the frame."""
    view = view or xform.camera_view(project, cam, frame)
    out = []
    for p in surveyed(group):
        if p.survey not in kinds:
            continue
        t = p.tracks.get(cam.id)
        xy = t.at(int(round(frame))) if t is not None else None
        if xy is None:
            continue
        uv = view.undistort(np.array([xy], np.float64))[0]
        if np.all(np.isfinite(uv)):
            out.append(Constraint(p.id, np.asarray(p.survey_pos, np.float64), uv, True))
    return out


def rest_to_camera(project, cam, frame: float, group) -> np.ndarray:
    """H: rest coordinates of a group to camera coordinates at a frame."""
    C = T.camera_to_world(cam, float(frame))
    return T.invert(C) @ T.group_to_world(project, group, float(frame))


def drag_targets(project, cam, frame: float, group, point_id: str, uv_mouse, view=None) -> list[Constraint]:
    """Targets while dragging one surveyed point: it goes to the mouse, every
    other surveyed point stays on its 2D track at the frame or, without one,
    where it is projected now."""
    view = view or xform.camera_view(project, cam, frame)
    H = rest_to_camera(project, cam, frame, group)
    tracked = {c.point_id: c for c in survey_constraints(project, cam, frame, group, view)}
    out = []
    for p in surveyed(group):
        X = np.asarray(p.survey_pos, np.float64)
        if p.id == point_id:
            out.append(Constraint(p.id, X, np.asarray(uv_mouse, np.float64), False))
        elif p.id in tracked:
            out.append(tracked[p.id])
        else:
            pc = xform.apply(H, X.reshape(1, 3))[0]
            if pc[2] < -1e-6:
                uv = np.array([view.cx + view.fx * pc[0] / -pc[2], view.cy - view.fy * pc[1] / -pc[2]])
                out.append(Constraint(p.id, X, uv, False))
    return out


def _project(H, X, fx, fy, cx, cy):
    pc = X @ H[:3, :3].T + H[:3, 3]
    z = -pc[:, 2]
    zs = np.where(np.abs(z) > 1e-9, z, 1e-9)
    return np.stack([cx + fx * pc[:, 0] / zs, cy - fy * pc[:, 1] / zs], 1), z


def solve_pose(view, H0: np.ndarray, cons: list[Constraint], mode: str = "auto", focal: bool = False,
               iterations: int = 40, focal_min: int = 4) -> tuple[np.ndarray, float, float]:
    """Refine H (rest -> camera) so the constraints land on their pixels.

    mode: "rotate" (turn the camera about its centre only), "rotz" (turn it
    and move it along its view axis), "full", or "auto" (rotate for 1-2
    constraints, full for 3+). focal: also scale the focal length (with at
    least ``focal_min`` constraints). Returns (H, focal scale, rms px)."""
    if not cons:
        return np.array(H0, np.float64), 1.0, float("nan")
    X = np.array([c.local for c in cons], np.float64)
    uv = np.array([c.uv for c in cons], np.float64)
    wt = np.repeat(np.array([c.weight for c in cons], np.float64), 2)
    if mode == "auto":
        mode = "rotate" if len(cons) < 3 else "full"
    focal = focal and len(cons) >= focal_min
    nt = 3 if mode == "full" else 1 if mode == "rotz" else 0
    n = 3 + nt + (1 if focal else 0)
    Xc0 = X @ H0[:3, :3].T + H0[:3, 3]

    def H_of(x):
        Hn = np.eye(4)
        Rr = T.rotvec_to_matrix(x[:3])
        t = x[3:6] if mode == "full" else np.array([0.0, 0.0, x[3]]) if mode == "rotz" else np.zeros(3)
        Hn[:3, :3] = Rr @ H0[:3, :3]
        Hn[:3, 3] = Rr @ H0[:3, 3] + t
        return Hn

    def resid(x):
        s = float(np.exp(x[-1])) if focal else 1.0
        p, z = _project(H_of(x), X, view.fx * s, view.fy * s, view.cx, view.cy)
        r = (p - uv).ravel() * wt
        r = np.where(np.repeat(z, 2) > 1e-9, r, 1e4 * wt)
        return r

    # scale translation steps by the scene's depth so the problem is well conditioned
    depth = float(np.median(np.abs(Xc0[:, 2]))) if len(Xc0) else 1.0
    scale = np.ones(n)
    if nt:
        scale[3:3 + nt] = max(depth, 1e-6)
    x = np.zeros(n)
    lam = 1e-3
    r = resid(x)
    cost = float(r @ r)
    for _ in range(iterations):
        J = np.empty((len(r), n))
        for k in range(n):
            h = 1e-6 * scale[k]
            xp = x.copy()
            xp[k] += h
            J[:, k] = (resid(xp) - r) / h
        Js = J * scale
        A = Js.T @ Js
        g = Js.T @ r
        improved = False
        for _ in range(10):
            step = -np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(n)), g) * scale
            xn = x + step
            rn = resid(xn)
            cn = float(rn @ rn)
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam * 0.3, 1e-9)
                improved = True
                break
            lam *= 10
        if not improved or np.linalg.norm(step / scale) < 1e-12:
            break
    rms = float(np.sqrt(cost / max(len(cons), 1)))
    return H_of(x), (float(np.exp(x[-1])) if focal else 1.0), rms


def survey_lineup(project, cam, frame: float, group=None, focal: bool = False, mode: str = "auto",
                  kinds=SURVEY_KINDS):
    """(new pose, focal scale, rms px, number of points) lining a group up with its
    surveyed points' 2D tracks at the frame. The pose is a camera-to-world matrix
    for the camera group, the group's world matrix for an object group. None when
    no surveyed point has a 2D position at the frame."""
    group = group or next((g for g in project.groups if g.kind == "camera"), None)
    if group is None:
        return None
    view = xform.camera_view(project, cam, frame)
    cons = survey_constraints(project, cam, frame, group, view, kinds)
    if not cons:
        return None
    H0 = rest_to_camera(project, cam, frame, group)
    H, s, rms = solve_pose(view, H0, cons, mode, focal)
    C = T.camera_to_world(cam, float(frame))
    pose = T.invert(H) if group.kind == "camera" else C @ H
    return pose, s, rms, len(cons)


# ------------------------------------------------------------------ locks


def locked_at(node, frame: float) -> np.ndarray:
    """(6,) True for the motion channels (tx..rz) of a camera / object group
    that are locked at a frame: the whole channel, or a locked frame range."""
    from rexjaw.core.curves.frame_locks import mask

    return np.array([name in node.locked or bool(mask(node, name, [frame])[0]) for name in CH])


def focal_locked(project, cam, frame: float) -> bool:
    from rexjaw.core.curves.frame_locks import mask

    if "focal" in cam.locked or bool(mask(cam, "focal", [frame])[0]):
        return True
    lens = xform.lens_of(project, cam)
    return lens is not None and not (cam.curves.get("focal") is not None and len(cam.curves["focal"])) \
        and "focal_mm" in lens.locked


def respect_locks(project, cmds: list[Command]) -> list[Command]:
    """The commands with locked channels left alone: a SetCurve on a locked
    channel is dropped, and on a channel with locked frame ranges the locked
    frames keep their current values; a SetAttr on a locked attribute is dropped."""
    from rexjaw.core.commands import SetAttr
    from rexjaw.core.curves.frame_locks import mask, ranges

    out: list[Command] = []
    for c in cmds:
        node = project.try_find(getattr(c, "node_id", ""))
        if node is None:
            out.append(c)
            continue
        if isinstance(c, SetCurve):
            if c.channel in node.locked:
                continue
            old = node.curves.get(c.channel)
            if ranges(node, c.channel) and c.curve is not None and old is not None and len(old):
                lk_old = mask(node, c.channel, old.frames)
                fr = np.union1d(c.curve.frames, old.frames[lk_old]).astype(np.int64)
                vals = np.asarray(c.curve.evaluate(fr.astype(np.float64)), np.float64)
                lk = mask(node, c.channel, fr)
                vals[lk] = old.evaluate(fr[lk].astype(np.float64))
                c = SetCurve(node.id, c.channel, Curve(fr, vals, c.curve.interp))
            out.append(c)
        elif isinstance(c, SetAttr):
            if c.attr not in node.locked:
                out.append(c)
        else:
            out.append(c)
    return out


def _pose_from_row(project, node, cam, frame: float, row) -> np.ndarray:
    """Camera-to-world (camera node) or group-to-world (object group) for a channel row at a frame."""
    if node is cam:
        return T.transform_from_channels(row, cam.rotation_order)
    G = T.group_to_world(project, node, float(frame))
    L = T.group_local_to_parent(node, float(frame))
    parent = G @ T.invert(L)
    P0 = T.pivot_frame(node)
    return parent @ P0 @ T.transform_from_channels(row, node.rotation_order) @ T.invert(P0)


def solve_pose_locked(project, cam, frame: float, group, cons: list[Constraint], focal: bool = False,
                      iterations: int = 60):
    """Line up through the free channels only: like solve_pose, but the
    parameters are the camera's (camera group) or the object's motion channels
    at the frame, and locked ones (whole channel or locked frames) stay.

    Returns (pose, focal scale, rms px), pose as in survey_lineup, or None when
    every channel is locked or there are no constraints."""
    if not cons:
        return None
    node = cam if group.kind == "camera" else group
    f = float(frame)
    view = xform.camera_view(project, cam, frame)
    row0 = np.array([node.value(c, f, 0.0) for c in CH])
    free = ~locked_at(node, f)
    focal = focal and len(cons) >= 4 and not focal_locked(project, cam, f)
    idx = np.nonzero(free)[0]
    if not len(idx) and not focal:
        return None
    X = np.array([c.local for c in cons], np.float64)
    uv = np.array([c.uv for c in cons], np.float64)
    wt = np.repeat(np.array([c.weight for c in cons], np.float64), 2)
    C0 = T.camera_to_world(cam, f)
    n = len(idx) + (1 if focal else 0)

    def H_of(x):
        row = row0.copy()
        row[idx] = x[:len(idx)]
        P = _pose_from_row(project, node, cam, f, row)
        return T.invert(P) if node is cam else T.invert(C0) @ P

    def resid(x):
        s = float(np.exp(x[-1])) if focal else 1.0
        p, z = _project(H_of(x), X, view.fx * s, view.fy * s, view.cx, view.cy)
        r = (p - uv).ravel() * wt
        return np.where(np.repeat(z, 2) > 1e-9, r, 1e4 * wt)

    Xc0 = X @ H_of(np.r_[row0[idx], 0.0][:n])[:3, :3].T
    depth = float(np.median(np.abs(Xc0[:, 2]))) if len(Xc0) else 1.0
    scale = np.array([max(depth, 1e-6) * 0.01 if k < 3 else 1.0 for k in idx] + ([0.01] if focal else []))
    x = np.r_[row0[idx], 0.0][:n].astype(np.float64)
    lam = 1e-3
    r = resid(x)
    cost = float(r @ r)
    for _ in range(iterations):
        J = np.empty((len(r), n))
        for k in range(n):
            h = 1e-5 * scale[k]
            xp = x.copy()
            xp[k] += h
            J[:, k] = (resid(xp) - r) / h
        Js = J * scale
        A = Js.T @ Js
        g = Js.T @ r
        improved = False
        for _ in range(10):
            step = -np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(n)), g) * scale
            xn = x + step
            rn = resid(xn)
            cn = float(rn @ rn)
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam * 0.3, 1e-9)
                improved = True
                break
            lam *= 10
        if not improved or np.linalg.norm(step / scale) < 1e-10:
            break
    rms = float(np.sqrt(cost / max(len(cons), 1)))
    row = row0.copy()
    row[idx] = x[:len(idx)]
    pose = _pose_from_row(project, node, cam, f, row)
    return pose, (float(np.exp(x[-1])) if focal else 1.0), rms


def has_locks(project, cam, frame: float, group) -> bool:
    node = cam if group is None or group.kind == "camera" else group
    return bool(locked_at(node, frame).any())


def virtual_constraints(project, cam, frame: float, group, new_C: np.ndarray, view, depth: float = 100.0
                        ) -> list[Constraint]:
    """Where a gesture wants things on the plate: a 3x3 grid of points at the
    scene depth (camera group), or the object's points, seen through the
    gesture's camera new_C. Used to line up through free channels only."""
    f = float(frame)
    C0 = T.camera_to_world(cam, f)
    Hv = T.invert(np.asarray(new_C, np.float64))
    if group is None or group.kind == "camera":
        uvs = [(view.width * a, view.height * b) for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)]
        X = np.array([C0[:3, :3] @ (cam_dir(view, uv) * depth) + C0[:3, 3] for uv in uvs])
        H_now = np.eye(4)
    else:
        X = np.array([p.pos for p in group.points if p.solved], np.float64).reshape(-1, 3)
        if len(X) < 3:
            uvs = [(view.width * a, view.height * b) for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)]
            Xw = np.array([C0[:3, :3] @ (cam_dir(view, uv) * depth) + C0[:3, 3] for uv in uvs])
            X = xform.apply(T.invert(T.group_to_world(project, group, f)), Xw)
        H_now = T.group_to_world(project, group, f)
    Xw = X @ H_now[:3, :3].T + H_now[:3, 3]
    uv, z = _project(Hv, Xw, view.fx, view.fy, view.cx, view.cy)
    return [Constraint("", X[i], uv[i], False) for i in range(len(X)) if z[i] > 1e-9]


# ------------------------------------------------------- gestures held by survey

SURVEY_WEIGHT = 1000.0      # a surveyed track counts this much more than a pixel of the gesture


def held_gesture(project, cam, frame: float, group, new_C: np.ndarray, view, depth: float = 100.0,
                 locks: bool = False, weight: float = SURVEY_WEIGHT):
    """A Shift+drag gesture (``gesture_pose`` -> new_C) that keeps the surveyed
    points on their 2D tracks (3DE: once points are surveyed / projected, the
    lineup moves only what they leave free). One point: the camera turns and
    moves about it; two: about the line through them; three or more fix the
    pose, so the gesture only slides along what is still loose.

    group: the object point group being moved, or None / the camera group.
    The gesture is a 3x3 grid at the scene depth (camera) or the object's
    points, as seen through new_C (``virtual_constraints``); the surveyed
    tracks weigh `weight` times more. locks: move the free channels only.

    Returns (pose, rms px of the surveyed tracks, number of tracks): pose a
    camera-to-world matrix for the camera, the group's world matrix for an
    object. None when no surveyed point has a 2D position at the frame."""
    target = group if group is not None and group.kind != "camera" else         next((g for g in project.groups if g.kind == "camera"), None)
    if target is None:
        return None
    hard = survey_constraints(project, cam, frame, target, view)
    if not hard:
        return None
    for c in hard:
        c.weight = weight
    obj = target if target.kind != "camera" else None
    soft = virtual_constraints(project, cam, frame, obj, new_C, view, depth)
    f = float(frame)
    C = T.camera_to_world(cam, f)
    if locks:
        res = solve_pose_locked(project, cam, frame, target, hard + soft)
        if res is None:
            return None
        pose = res[0]
        H = T.invert(pose) if obj is None else T.invert(C) @ pose
    else:
        H, _s, _r = solve_pose(view, rest_to_camera(project, cam, frame, target), hard + soft, mode="full")
        pose = T.invert(H) if obj is None else C @ H
    X = np.array([c.local for c in hard], np.float64)
    uv = np.array([c.uv for c in hard], np.float64)
    p, _z = _project(H, X, view.fx, view.fy, view.cx, view.cy)
    rms = float(np.sqrt(np.mean(np.sum((p - uv) ** 2, 1))))
    return pose, rms, len(hard)


# ------------------------------------------------------------ object z distance


def object_z_distance(project, cam, group, frame: float) -> float:
    """Distance of an object point group's pivot from the camera along its
    view axis at the frame (3DE's Object PGroup Z Distance)."""
    C = T.camera_to_world(cam, float(frame))
    P = xform.pivot_world(project, group, float(frame))
    pc = T.invert(C) @ P
    return float(-pc[2, 3])


def object_z_scale_commands(project, cam, group, s: float) -> list[Command]:
    """Scale an object point group about the camera by `s`: its points (rest
    space) and its path in camera space grow by s, so every point still
    projects where it did on every frame; only its distance changes."""
    from rexjaw.core.commands import SetAttr, SetResult

    s = float(s)
    if s <= 0 or s == 1.0 or group.kind != "object":
        return []
    frames = _frames(group if xform.has_motion(group) else cam, 0)
    worlds = []
    for f in frames:
        C = T.camera_to_world(cam, float(f))
        H = T.invert(C) @ T.group_to_world(project, group, float(f))
        H[:3, 3] *= s
        worlds.append(C @ H)
    out: list[Command] = _channel_commands(group, frames, _group_rows(project, group, frames, worlds))
    for p in group.points:
        if p.solved:
            out.append(SetResult(p.id, "pos", tuple(float(v) * s for v in p.pos)))
        if p.survey != "free":
            out.append(SetAttr(p.id, "survey_pos", tuple(float(v) * s for v in p.survey_pos)))
    return out
