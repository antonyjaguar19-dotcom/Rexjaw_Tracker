"""Orientation tools: move, rotate and scale the whole solved scene. No Qt.

A scene transform is a similarity ``S: X -> s R X + t`` applied to the world.
``scene_transform_commands`` re-expresses everything so that every camera sees
exactly what it saw before (reprojection is unchanged, the pinhole is
scale-invariant):

* Cameras with curves: at every key frame of their tx..rz curves,
  ``C' = s R C + t`` and ``R_cam' = R R_cam`` (Euler angles kept continuous).
  Stereo interocular and the nodal offset scale by s; the nodal pivot moves.
* Camera-group points (world space) and mocap points: ``X' = S X``
  (``pos``, ``survey_pos``, ``pos_x/y/z`` curves).
* Object groups (solver model ``parent @ P0 @ M @ inv(P0)`` from
  ``rexjaw.core.solve.transforms``): the rest space is carried along
  (``X_rest' = S X_rest``), the static pivot becomes ``P0' = Q @ P0_s`` (``Q`` the
  rigid part of S, ``_s`` = translation times s) and the motion keeps its
  rotations with its translation curves times s. So ``world' = S @ world``
  for every frame, at the keys and between them.
* Meshes (world or attached to a group's rest space): ``S @ T R Sc`` gives
  translate ``s R t + t_S``, rotate ``R R_m`` (ZXY), scale ``s * scale``.
* Constraints: distance values times s, camera planes moved with the world;
  camera height is kept consistent when R keeps the Y axis; ``camera_axis``
  constraints are left as they are (reported).
* Lineup entries (mesh-local spots and plate pixels) need no change.

Everything is returned as commands for ONE ``session.batch`` (one undo step).
Locked channels are rewritten too: this is a change of coordinates, not a solve.
"""
from __future__ import annotations

import copy
import logging

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData, SetResult
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T

log = logging.getLogger("rexjaw.geometry")

CH = ("tx", "ty", "tz", "rx", "ry", "rz")


def similarity(s: float = 1.0, R=None, t=(0, 0, 0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = float(s) * (np.eye(3) if R is None else np.asarray(R, np.float64))
    m[:3, 3] = t
    return m


def decompose(S: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) of a similarity 4x4 (uniform scale, proper rotation)."""
    A = np.asarray(S, np.float64)[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    if s <= 0:
        raise ValueError("scene transform must keep handedness and have a positive scale")
    R = A / s
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    return s, R, np.asarray(S, np.float64)[:3, 3].copy()


def about(S: np.ndarray, pivot) -> np.ndarray:
    """S applied about a pivot point instead of the origin."""
    p = np.eye(4)
    p[:3, 3] = pivot
    return p @ S @ np.linalg.inv(p)


def rotation_between(a, b) -> np.ndarray:
    """Smallest rotation taking direction a onto direction b."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degrees about any axis perpendicular to a
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


# ----------------------------------------------------------------- tool maths

AXES = {"x": (1.0, 0, 0), "y": (0, 1.0, 0), "z": (0, 0, 1.0),
        "-x": (-1.0, 0, 0), "-y": (0, -1.0, 0), "-z": (0, 0, -1.0)}


def origin_at(p) -> np.ndarray:
    """Move the world so point p becomes the origin."""
    return similarity(1.0, None, -np.asarray(p, np.float64))


def axis_through(p1, p2, axis: str = "x") -> np.ndarray:
    """Rotate the world (about the origin) so the direction p1 -> p2 lies along an axis."""
    d = np.asarray(p2, np.float64) - np.asarray(p1, np.float64)
    if np.linalg.norm(d) < 1e-12:
        raise ValueError("the two points are at the same place")
    return similarity(1.0, rotation_between(d, AXES[axis]), (0, 0, 0))


def ground_plane(points, up_hint=None) -> np.ndarray:
    """Rotate the best-fit plane of 3+ points to the ground (normal +Y) and move it
    to y = 0. up_hint: points that should end up above the ground (camera centres)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if len(p) < 3:
        raise ValueError("a ground plane needs three or more points")
    c = p.mean(0)
    _, sv, vt = np.linalg.svd(p - c)
    if sv[1] < 1e-9 * max(sv[0], 1e-300):
        raise ValueError("the points are on one line")
    n = vt[2]
    if up_hint is not None and len(up_hint):
        side = (np.asarray(up_hint, np.float64).reshape(-1, 3) - c) @ n
        if np.sum(np.sign(side)) < 0:
            n = -n
    elif n[1] < 0:
        n = -n
    R = rotation_between(n, (0, 1.0, 0))
    y = (R @ c)[1]
    return similarity(1.0, R, (0, -y, 0))


def scale_from_distance(p1, p2, distance: float) -> np.ndarray:
    """Scale the world about the origin so |p1 - p2| becomes `distance`."""
    d = float(np.linalg.norm(np.asarray(p2, np.float64) - np.asarray(p1, np.float64)))
    if d < 1e-12 or distance <= 0:
        raise ValueError("need two distinct points and a positive distance")
    return similarity(distance / d)


# ------------------------------------------------------------------ commands


def _curve_like(old: Curve | None, frames, values, interp: str = "linear") -> Curve:
    return Curve(frames, values, old.interp if old is not None else interp)


def _scale_curve(node, ch, s) -> Command | None:
    c = node.curves.get(ch)
    if c is None or not len(c):
        return None
    return SetCurve(node.id, ch, Curve(c.frames, c.values * s, c.interp))


def _camera_commands(cam, s, R, t) -> list[Command]:
    frames = xform.frames_of([cam])
    if not len(frames):
        return []
    old = np.array([[cam.value(c, f, 0.0) for c in CH] for f in frames])
    M = T.transform_from_channels(old, cam.rotation_order)
    new = np.zeros_like(old)
    prev = None
    for i in range(len(frames)):
        Mi = np.eye(4)
        Mi[:3, :3] = R @ M[i, :3, :3]
        Mi[:3, 3] = s * (R @ M[i, :3, 3]) + t
        near = prev if prev is not None else old[i]
        new[i] = T.channels_from_transform(Mi, cam.rotation_order, near)
        prev = new[i]
    cmds: list[Command] = [SetCurve(cam.id, ch, _curve_like(cam.curves.get(ch), frames, new[:, k]))
                           for k, ch in enumerate(CH)]
    if s != 1.0 and getattr(cam, "stereo_partner_id", ""):
        cmds.append(SetAttr(cam.id, "interocular", float(cam.interocular) * s))
    return cmds


def _apply_pts(S, pts) -> np.ndarray:
    return xform.apply(S, pts)


def scene_transform_commands(project, S: np.ndarray, report: list[str] | None = None) -> list[Command]:
    """Commands that move/rotate/scale the whole scene by similarity S (see module doc)."""
    s, R, t = decompose(S)
    S = similarity(s, R, t)
    Q = similarity(1.0, R, t)
    rep = report if report is not None else []
    cmds: list[Command] = []
    for cam in project.cameras:
        cmds += _camera_commands(cam, s, R, t)
    for g in project.groups:
        if g.kind == "object":
            P0 = T.pivot_frame(g)
            P0s = P0.copy()
            P0s[:3, 3] *= s
            P0n = Q @ P0s
            rot = T.matrix_to_euler(P0n[:3, :3], g.rotation_order, near=np.asarray(g.pivot_rot))
            cmds.append(SetAttr(g.id, "pivot_pos", tuple(float(v) for v in P0n[:3, 3])))
            cmds.append(SetAttr(g.id, "pivot_rot", tuple(float(v) for v in rot)))
            if s != 1.0:
                for ch in ("tx", "ty", "tz"):
                    c = _scale_curve(g, ch, s)
                    if c is not None:
                        cmds.append(c)
        for p in g.points:
            cmds.append(SetResult(p.id, "pos", tuple(float(v) for v in _apply_pts(S, p.pos)[0])))
            if tuple(p.survey_pos) != (0.0, 0.0, 0.0) or p.survey != "free":
                cmds.append(SetAttr(p.id, "survey_pos", tuple(float(v) for v in _apply_pts(S, p.survey_pos)[0])))
            if all(len(p.curves.get(c, ())) for c in ("pos_x", "pos_y", "pos_z")):
                cx, cy, cz = (p.curves[c] for c in ("pos_x", "pos_y", "pos_z"))
                fr = sorted(set(cx.frames) | set(cy.frames) | set(cz.frames))
                X = np.stack([cx.evaluate(np.array(fr, float)), cy.evaluate(np.array(fr, float)),
                              cz.evaluate(np.array(fr, float))], 1)
                Xn = _apply_pts(S, X)
                for k, (ch, c) in enumerate((("pos_x", cx), ("pos_y", cy), ("pos_z", cz))):
                    cmds.append(SetCurve(p.id, ch, Curve(fr, Xn[:, k], c.interp)))
    for m in project.meshes:
        Mm = xform.mesh_local_matrix(m)
        tn = s * (R @ np.asarray(m.translate, np.float64)) + t
        rn = T.matrix_to_euler(R @ xform.euler_to_matrix(m.rotate, "ZXY"), "ZXY", near=np.asarray(m.rotate))
        del Mm
        cmds.append(SetAttr(m.id, "translate", tuple(float(v) for v in tn)))
        cmds.append(SetAttr(m.id, "rotate", tuple(float(v) for v in rn)))
        if s != 1.0:
            cmds.append(SetAttr(m.id, "scale", tuple(float(v) * s for v in m.scale)))
    for c in project.constraints:
        if c.kind == "distance" and s != 1.0:
            cmds.append(SetAttr(c.id, "value", float(c.value) * s))
        elif c.kind == "camera_height":
            if np.allclose(R[:, 1], (0, 1, 0), atol=1e-9):
                cmds.append(SetAttr(c.id, "value", float(c.value) * s + float(t[1])))
            else:
                rep.append(f"Constraint {c.name}: camera height kept (the world was tilted)")
        elif c.kind in ("camera_plane", "plane") and "normal" in c.extra:
            n = np.asarray(c.extra["normal"], np.float64)
            off = float(c.extra.get("offset", c.value))
            n2 = R @ n
            ex = copy.deepcopy(c.extra)
            ex["normal"] = [float(v) for v in n2]
            ex["offset"] = s * off + float(n2 @ t)
            cmds.append(SetData(c.id, "extra", ex))
        elif c.kind == "camera_axis":
            rep.append(f"Constraint {c.name}: camera axis value kept")
    ex = copy.deepcopy(project.extra or {})
    nodal = ex.get("solve", {}).get("nodal")
    if nodal:
        for cid, d in ex["solve"]["nodal"].items():
            if "pivot" in d:
                d["pivot"] = [float(v) for v in _apply_pts(S, d["pivot"])[0]]
            if "offset" in d:
                d["offset"] = [float(v) * s for v in np.atleast_1d(d["offset"])]
    # the scene transformation so far (3DE's Pos / Rot / Scale fields in 3D Orientation)
    ex["scene_xform"] = (S @ scene_xform(project)).tolist()
    cmds.append(SetData(project.id, "extra", ex))
    return cmds


def scene_xform(project) -> np.ndarray:
    """All scene transformations applied so far, as one 4x4 matrix (identity at first)."""
    m = (project.extra or {}).get("scene_xform")
    try:
        M = np.asarray(m, np.float64).reshape(4, 4) if m is not None else np.eye(4)
    except ValueError:
        M = np.eye(4)
    return M


def apply_scene_transform(session, S: np.ndarray, label: str = "Transform scene") -> list[str]:
    """Run the scene transform as one undo step. Returns notes for the artist."""
    notes: list[str] = []
    if (session.project.extra or {}).get("scene_locked"):
        log.info("Scene transformation is locked: %s not done", label)
        return ["The scene transformation is locked (3D Orientation: Locked)."]
    cmds = scene_transform_commands(session.project, S, notes)
    session.batch(label, cmds)
    for n in notes:
        log.info("%s", n)
    return notes


PLANE_NORMALS = {"xy": "z", "xz": "y", "yz": "x"}


def onto_plane(p, plane: str = "xz") -> np.ndarray:
    """Move the world (no rotation) so point p lies on a world plane: "xy", "xz" or "yz"
    (3DE: Move 1 Point To XY / XZ / YZ Plane)."""
    axis = "xyz".index(PLANE_NORMALS[plane])
    t = np.zeros(3)
    t[axis] = -float(np.asarray(p, np.float64).reshape(3)[axis])
    return similarity(1.0, None, t)


def align_plane(points, plane: str = "xz", up_hint=None) -> np.ndarray:
    """Rotate the best-fit plane of 3+ points onto a world plane through the origin's
    level ("xy", "xz" or "yz"; 3DE: Align 3 Points To / Align Multiple Points)."""
    S = ground_plane(points, up_hint)
    n = PLANE_NORMALS[plane]
    if n == "y":
        return S
    return similarity(1.0, rotation_between((0, 1.0, 0), AXES[n]), (0, 0, 0)) @ S
