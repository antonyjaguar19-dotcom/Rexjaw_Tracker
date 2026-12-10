"""Lineup adjustments (3DE-style Camera Roll / Focal Length / Distortion
sliders): read the value at a frame and build the undoable commands that set it.

* Camera roll: rotation about the camera's own view axis or, as in 3DE when
  one point with a 3D position is tracked in the frame, about the axis from
  the camera to that point. ``whole_shot`` rolls every key by the same amount
  (R' = R @ Q on every key, the camera path keeps its shape); otherwise only
  the current frame is keyed (3DE's behaviour).
* Focal length: the camera's "focal" curve when it has one (the whole curve
  is offset, or with ``whole_shot`` off the frame is keyed), else the lens
  focal length.
* Distortion: the lens model's first parameter (the degree-2 term), its curve
  offset or keyed when animated, else its static value.
* ``consistent_commands``: 3DE's Options > Modify Focal Length/Distortion.
  After a focal or distortion change the camera turns ("rot") or turns and
  moves ("rotpos") so the points with a 3D position stay where they were seen.

No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData
from rexjaw.core.geometry import xform
from rexjaw.core.lens import get_model, lens_params
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T

ROT = ("rx", "ry", "rz")


# ------------------------------------------------------------------- roll


def camera_roll(cam, frame: float) -> float:
    """Roll in degrees (ZXY rz of the camera-to-world rotation), -180..180."""
    R = T.camera_to_world(cam, float(frame))[:3, :3]
    r = float(T.matrix_to_euler(R, "ZXY")[2])
    return (r + 180.0) % 360.0 - 180.0


def _axis_rotation(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    return T.rotvec_to_matrix(a * np.radians(deg))


def roll_axis(cam, frame: float, point_world) -> np.ndarray | None:
    """Roll axis in camera coordinates: towards `point_world` (signed like +Z,
    the view axis being -Z), None when the point is behind or at the camera."""
    if point_world is None:
        return None
    C = T.camera_to_world(cam, float(frame))
    d = C[:3, :3].T @ (np.asarray(point_world, np.float64) - C[:3, 3])
    n = float(np.linalg.norm(d))
    if n < 1e-9 or d[2] >= 0:
        return None
    return -d / n


def roll_commands(cam, frame: float, new_roll: float, whole_shot: bool = True, axis_point=None) -> list[Command]:
    """Roll so the roll at `frame` becomes `new_roll`: every key (whole_shot) or
    only the frame, about the view axis or the axis through `axis_point`."""
    delta = float(new_roll) - camera_roll(cam, frame)
    if abs(delta) < 1e-12:
        return []
    axis = roll_axis(cam, frame, axis_point)
    if axis is None:
        Q = T.euler_to_matrix([0.0, 0.0, delta], "ZXY")
    else:
        Q = _axis_rotation(axis, delta)
    if not whole_shot or not xform.has_motion(cam):
        from rexjaw.core.geometry.lineup_pose import camera_commands

        M = T.camera_to_world(cam, float(frame))
        M[:3, :3] = M[:3, :3] @ Q
        return camera_commands(cam, frame, M, whole_shot=False)
    if axis is None and cam.rotation_order == "ZXY":
        c = cam.curves.get("rz")
        if c is None or not len(c):
            return [SetCurve(cam.id, "rz", Curve([float(frame)], [delta]))]
        new = c.copy()
        new.values = new.values + delta
        return [SetCurve(cam.id, "rz", new)]
    # other rotation orders: re-express every key
    frames = xform.frames_of([cam], ROT)
    if not len(frames):
        frames = np.array([float(frame)])
    out, prev = [], None
    vals = []
    for f in frames:
        M = T.camera_to_world(cam, float(f))
        M[:3, :3] = M[:3, :3] @ Q
        ch = T.channels_from_transform(M, cam.rotation_order, prev)
        vals.append(ch[3:])
        prev = ch
    vals = np.array(vals)
    for k, name in enumerate(ROT):
        old = cam.curves.get(name)
        interp = old.interp if old is not None else "linear"
        out.append(SetCurve(cam.id, name, Curve(np.asarray(frames, float), vals[:, k], interp)))
    return out


# ------------------------------------------------------------------ focal


def focal(project, cam, frame: float) -> float:
    return float(xform.focal_mm(cam, xform.lens_of(project, cam), float(frame)))


def _key(c: Curve, frame: float, value: float) -> Curve:
    from rexjaw.core.geometry.lineup_pose import _set_key

    return _set_key(c, int(round(frame)), float(value))


def focal_commands(project, cam, frame: float, new_mm: float, whole_shot: bool = True) -> list[Command]:
    new_mm = max(0.1, float(new_mm))
    c = cam.curves.get("focal")
    if c is not None and len(c):
        if not whole_shot:
            return [SetCurve(cam.id, "focal", _key(c, frame, new_mm))]
        new = c.copy()
        new.values = np.maximum(0.1, new.values + (new_mm - focal(project, cam, frame)))
        return [SetCurve(cam.id, "focal", new)]
    lens = xform.lens_of(project, cam)
    if lens is None:
        return [SetCurve(cam.id, "focal", Curve([float(frame)], [new_mm]))]
    return [SetAttr(lens.id, "focal_mm", new_mm)]


# ------------------------------------------------------------- distortion


def distortion_param(lens) -> str | None:
    """The parameter the Distortion slider drives (the model's first one)."""
    if lens is None or lens.model in ("", "none"):
        return None
    try:
        params = get_model(lens.model).params
    except (KeyError, ValueError):
        return None
    return params[0].name if params else None


def distortion(lens, cam, frame: float) -> float | None:
    name = distortion_param(lens)
    if name is None:
        return None
    return float(lens_params(lens, float(frame), cam).get(name, 0.0))


def distortion_commands(lens, cam, frame: float, new_value: float, whole_shot: bool = True) -> list[Command]:
    name = distortion_param(lens)
    if name is None:
        return []
    c = lens.curves.get(f"dist:{name}")
    if c is not None and len(c):
        if not whole_shot:
            return [SetCurve(lens.id, f"dist:{name}", _key(c, frame, new_value))]
        new = c.copy()
        new.values = new.values + (float(new_value) - distortion(lens, cam, frame))
        return [SetCurve(lens.id, f"dist:{name}", new)]
    return [SetData(lens.id, "distortion", dict(lens.distortion, **{name: float(new_value)}), "Set distortion")]


# ------------------------------------------------- consistent after a change


def _seen_points(project, cam, frame: float):
    """(world positions, track pixels or None) of the camera group's points with
    a 3D position (calculated, else surveyed)."""
    out = []
    f = int(round(frame))
    for g in project.groups:
        if g.kind != "camera":
            continue
        for p in g.points:
            if p.solved:
                X = np.asarray(p.pos, np.float64)
            elif p.survey in ("exact", "approximate", "lineup"):
                X = np.asarray(p.survey_pos, np.float64)
            else:
                continue
            t = p.tracks.get(cam.id)
            xy = t.at(f) if t is not None else None
            out.append((p.id, X, None if xy is None else np.asarray(xy, np.float64)))
    return out


def translate_consistent(project, cam, frame: float, new_C: np.ndarray, mode: str):
    """3DE's Options > Translate Camera: after the camera was moved to new_C,
    turn it ("rot"), turn it and move it along its view axis ("rotz"), or turn
    it and change the focal length ("focal") so the points tracked in the frame
    stay on their tracks. (pose, focal scale), or None for "keep" or with no
    tracked point."""
    if mode not in ("rot", "rotz", "focal"):
        return None
    from rexjaw.core.geometry import lineup_pose as LP

    view = xform.camera_view(project, cam, frame)
    cons = []
    for pid, X, xy in _seen_points(project, cam, frame):
        if xy is None:
            continue
        uv = view.undistort(xy.reshape(1, 2))[0] if view.distorting else xy
        if np.all(np.isfinite(uv)):
            cons.append(LP.Constraint(pid, X, uv, True))
    if not cons:
        return None
    H0 = T.invert(np.asarray(new_C, np.float64))
    pose_mode = {"rot": "rotate", "rotz": "rotz", "focal": "rotate"}[mode]
    H, s, _rms = LP.solve_pose(view, H0, cons, pose_mode, focal=mode == "focal", focal_min=2)
    return T.invert(H), s


def consistent_commands(project, cam, frame: float, cmds: list[Command], mode: str,
                        whole_shot: bool = True) -> list[Command]:
    """`cmds` (a focal or distortion change) plus the camera pose change that
    keeps the points tracked in the frame on their tracks (with none tracked:
    the points where they are seen now): "rot" turns the camera, "rotpos"
    turns and moves it (needs 3 points, else it only turns). "keep" or no point:
    `cmds` unchanged."""
    if mode not in ("rot", "rotpos") or not cmds:
        return cmds
    from rexjaw.core.geometry import lineup_pose as LP

    seen = _seen_points(project, cam, frame)
    if not seen:
        return cmds
    view0 = xform.camera_view(project, cam, frame)
    H0 = T.invert(T.camera_to_world(cam, float(frame)))
    before = {}
    for pid, X, _xy in seen:        # where each point is seen now, in plate pixels
        pc = H0[:3, :3] @ X + H0[:3, 3]
        if pc[2] < -1e-6:
            uv = np.array([view0.cx + view0.fx * pc[0] / -pc[2], view0.cy - view0.fy * pc[1] / -pc[2]])
            before[pid] = view0.distort(uv.reshape(1, 2))[0] if view0.distorting else uv
    for c in cmds:
        c.do(project)
    try:
        view1 = xform.camera_view(project, cam, frame)
        cons = []
        tracked = any(xy is not None for _pid, _X, xy in seen)
        for pid, X, xy in seen:
            # tracked points stay on their tracks; only without any, points stay where they were seen
            px = xy if tracked else before.get(pid)
            if px is None:
                continue
            uv = view1.undistort(px.reshape(1, 2))[0] if view1.distorting else px
            if np.all(np.isfinite(uv)):
                cons.append(LP.Constraint(pid, X, uv, xy is not None))
        if not cons:
            return cmds
        pose_mode = "full" if mode == "rotpos" and len(cons) >= 3 else "rotate"
        H, _s, _rms = LP.solve_pose(view1, H0, cons, pose_mode)
    finally:
        for c in reversed(cmds):
            c.undo(project)
    return list(cmds) + LP.camera_commands(cam, frame, T.invert(H), whole_shot)
