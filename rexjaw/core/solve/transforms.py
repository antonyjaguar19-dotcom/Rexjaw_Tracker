"""Rotation and transform maths shared by the solver, the pivot engine and exporters.

Conventions (docs/CONVENTIONS.md):

* Angles are degrees in the scene, radians inside these helpers only where the
  name says so (``*_rad``).
* A rotation order string lists the axes in the order they are APPLIED to a
  point (the Maya convention): ``"ZXY"`` rotates about Z first, then X, then Y,
  so the matrix is ``R = Ry @ Rx @ Rz`` for column vectors.
* Camera channels ``tx ty tz rx ry rz`` form the camera-to-world transform:
  ``X_world = R @ X_cam + C`` with ``C = (tx, ty, tz)``. The camera looks down
  its local -Z, +Y up.
* Object group motion (pivot solver): with static pivot frame
  ``P0 = T(pivot_pos) @ R(pivot_rot)`` and per-frame motion
  ``M = T(tx, ty, tz) @ R(rx, ry, rz)`` expressed in the pivot's own axes, the
  group maps its rest-space points to its parent's space with
  ``P0 @ M @ inv(P0)``. Points (``Point.pos``) are stored in rest space, which
  coincides with the parent space when all channels are zero, so moving the
  pivot never moves the points: only the curves are re-expressed
  (see :func:`convert_pivot_curves`).

All functions accept arrays: angle inputs of shape (..., 3) give matrices of
shape (..., 3, 3).
"""
from __future__ import annotations

import numpy as np

ROTATION_ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
_AX = {"X": 0, "Y": 1, "Z": 2}


# --------------------------------------------------------------- elementary


def axis_matrix(axis: int, angle_rad) -> np.ndarray:
    """Rotation about one axis (0=X, 1=Y, 2=Z) by angle (radians), batched."""
    a = np.asarray(angle_rad, np.float64)
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(a.shape + (3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    out[..., axis, axis] = 1.0
    out[..., i, i] = c
    out[..., j, j] = c
    out[..., i, j] = -s
    out[..., j, i] = s
    return out


def euler_to_matrix(angles_deg, order: str = "ZXY") -> np.ndarray:
    """Rotation matrix from (rx, ry, rz) degrees applied in ``order``."""
    ang = np.radians(np.asarray(angles_deg, np.float64))
    R = None
    for ch in order:  # first applied axis is the right-most factor
        ax = _AX[ch]
        m = axis_matrix(ax, ang[..., ax])
        R = m if R is None else m @ R
    return R


def _decompose(R: np.ndarray, order: str, first_hint=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angles (radians) a_first, a_mid, a_last with R = R_last R_mid R_first.

    The first and middle angles come from the last-applied axis's row of R;
    the last angle is then read from what remains, R @ inv(R_mid R_first),
    so the three always rebuild R exactly, also at or near gimbal lock where
    the first angle is ill-determined (QA N1: a rest pose of exactly 90 deg
    about X decomposed into angles 2 off in matrix terms). At gimbal lock the
    first angle is free: it is taken from ``first_hint`` (radians) when given,
    else 0, and the last axis carries the rest of the rotation.
    """
    k, j, i = (_AX[c] for c in order)       # first, middle, last applied
    # parity of (i, j, k) as a permutation of (0, 1, 2)
    s = 1.0 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.0
    cb = np.hypot(R[..., i, i], R[..., i, j])
    mid = np.arctan2(s * R[..., i, k], cb)
    first = np.arctan2(-s * R[..., i, j], R[..., i, i])
    degenerate = cb < 1e-9
    if np.any(degenerate):
        hint = 0.0 if first_hint is None else np.asarray(first_hint, np.float64)
        first = np.where(degenerate, hint, first)
    rest = R @ np.swapaxes(axis_matrix(j, mid) @ axis_matrix(k, first), -1, -2)
    a, b = [(1, 2), (2, 0), (0, 1)][i]
    last = np.arctan2(rest[..., b, a], rest[..., a, a])
    return first, mid, last


def matrix_to_euler(R, order: str = "ZXY", near=None) -> np.ndarray:
    """(rx, ry, rz) degrees for rotation matrix R in ``order``.

    With ``near`` (degrees, same shape as the result) the solution closest to
    it is returned: of the two Euler solutions for R, with every angle shifted
    by multiples of 360, the one nearest ``near``. This is the unwrapping step
    that keeps animation curves free of 360-degree jumps and gimbal flips.
    """
    R = np.asarray(R, np.float64)
    k, j, i = (_AX[c] for c in order)
    hint = None if near is None else np.radians(np.asarray(near, np.float64)[..., k])
    first, mid, last = _decompose(R, order, hint)
    sol1 = np.zeros(R.shape[:-2] + (3,))
    sol1[..., k], sol1[..., j], sol1[..., i] = first, mid, last
    sol1 = np.degrees(sol1)
    if near is None:
        return sol1
    near = np.asarray(near, np.float64)
    sol2 = sol1.copy()
    sol2[..., k] += 180.0
    sol2[..., j] = 180.0 - sol1[..., j]
    sol2[..., i] += 180.0
    best = []
    for sol in (sol1, sol2):
        sol = sol + 360.0 * np.round((near - sol) / 360.0)
        best.append(sol)
    d1 = np.sum((best[0] - near) ** 2, axis=-1)
    d2 = np.sum((best[1] - near) ** 2, axis=-1)
    return np.where((d2 < d1)[..., None], best[1], best[0])


def unwrap_euler(angles_deg, order: str = "ZXY", start=None) -> np.ndarray:
    """Make a sequence of Euler angles (n, 3) continuous: every frame takes the
    equivalent solution nearest the previous frame (no 360 jumps, no flips).
    ``start`` (3,) optionally anchors the first frame."""
    a = np.array(angles_deg, np.float64).reshape(-1, 3)
    if len(a) == 0:
        return a
    R = euler_to_matrix(a, order)
    out = np.empty_like(a)
    n0 = 0
    if start is None:
        # Start from the first frame clear of gimbal lock (where the first
        # axis angle is free) and walk back to the locked frames before it,
        # so they continue its curve instead of jumping to an arbitrary split.
        i = _AX[order[2]]
        cb = np.hypot(R[:, i, _AX[order[2]]], R[:, i, _AX[order[1]]])
        clear = np.nonzero(cb >= 1e-6)[0]
        n0 = int(clear[0]) if len(clear) else 0
    prev = a[n0] if start is None else np.asarray(start, np.float64)
    for n in range(n0, len(a)):
        out[n] = matrix_to_euler(R[n], order, near=prev)
        prev = out[n]
    for n in range(n0 - 1, -1, -1):
        out[n] = matrix_to_euler(R[n], order, near=out[n + 1])
    return out


def rotvec_to_matrix(w) -> np.ndarray:
    """Rodrigues: rotation vector (radians) to matrix, batched."""
    w = np.asarray(w, np.float64)
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    small = th < 1e-12
    k = np.where(small, 0.0, w / np.where(small, 1.0, th))
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def matrix_to_rotvec(R) -> np.ndarray:
    R = np.asarray(R, np.float64)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                  R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    out = np.where((s > 1e-9)[..., None], v * (th / np.where(s > 1e-9, 2 * s, 1))[..., None], v / 2)
    near_pi = th > np.pi - 1e-6
    if np.any(near_pi):  # rotation by ~180 degrees: axis from the symmetric part
        for idx in zip(*np.nonzero(np.atleast_1d(near_pi))):
            Rm = R[idx] if R.ndim > 2 else R
            B = (Rm + np.eye(3)) / 2
            ax = B[np.argmax(np.diag(B))]
            ax = ax / np.linalg.norm(ax)
            if R.ndim > 2:
                out[idx] = ax * np.pi
            else:
                out = ax * np.pi
    return out


# ---------------------------------------------------------------- 4x4 helpers


def compose(R=None, t=None) -> np.ndarray:
    """4x4 transform(s) from rotation (..., 3, 3) and translation (..., 3)."""
    if R is None:
        R = np.eye(3)
    R = np.asarray(R, np.float64)
    shape = R.shape[:-2]
    M = np.zeros(shape + (4, 4))
    M[..., :3, :3] = R
    if t is not None:
        M[..., :3, 3] = t
    M[..., 3, 3] = 1.0
    return M


def invert(M) -> np.ndarray:
    M = np.asarray(M, np.float64)
    R = np.swapaxes(M[..., :3, :3], -1, -2)
    t = -np.einsum("...ij,...j->...i", R, M[..., :3, 3])
    return compose(R, t)


def transform_from_channels(channels, order: str = "ZXY") -> np.ndarray:
    """4x4 T(tx, ty, tz) @ R(rx, ry, rz) from (..., 6) channel values."""
    ch = np.asarray(channels, np.float64)
    return compose(euler_to_matrix(ch[..., 3:6], order), ch[..., 0:3])


def channels_from_transform(M, order: str = "ZXY", near=None) -> np.ndarray:
    """(..., 6) channels (tx ty tz rx ry rz) of a rigid 4x4 transform."""
    M = np.asarray(M, np.float64)
    out = np.zeros(M.shape[:-2] + (6,))
    out[..., :3] = M[..., :3, 3]
    out[..., 3:] = matrix_to_euler(M[..., :3, :3], order,
                                   None if near is None else np.asarray(near)[..., 3:])
    return out


def channels_at(node, frames) -> np.ndarray:
    """(n, 6) tx..rz of a node at many frames at once (missing channels are 0)."""
    f = np.asarray(frames, np.float64).reshape(-1)
    out = np.zeros((len(f), 6))
    for k, c in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
        cv = node.curves.get(c)
        if cv is not None and len(cv):
            out[:, k] = np.asarray(cv.evaluate(f), np.float64)
    return out


def cameras_to_world(camera, frames) -> np.ndarray:
    """(n, 4, 4) camera_to_world at many frames (vectorised)."""
    return transform_from_channels(channels_at(camera, frames), camera.rotation_order)


def groups_to_world(project, group, frames) -> np.ndarray:
    """(n, 4, 4) group_to_world at many frames (vectorised)."""
    f = np.asarray(frames, np.float64).reshape(-1)
    M = np.broadcast_to(np.eye(4), (len(f), 4, 4)).copy()
    if group.kind == "camera":
        return M
    for g in pivot_chain(project, group.id):
        if g.kind == "camera":
            continue
        P0 = pivot_frame(g)
        L = P0 @ transform_from_channels(channels_at(g, f), g.rotation_order) @ invert(P0)
        M = M @ L
    return M


def camera_to_world(camera, frame: float) -> np.ndarray:
    """4x4 camera-to-world transform of a Camera node at a frame (animated
    channels evaluated; missing channels are 0)."""
    ch = [camera.value(c, frame, 0.0) for c in ("tx", "ty", "tz", "rx", "ry", "rz")]
    return transform_from_channels(ch, camera.rotation_order)


# ------------------------------------------------------------- pivots / groups


def pivot_frame(group) -> np.ndarray:
    """Static pivot frame P0 = T(pivot_pos) R(pivot_rot) of a PointGroup."""
    return compose(euler_to_matrix(group.pivot_rot, group.rotation_order), group.pivot_pos)


def group_motion(group, frame: float) -> np.ndarray:
    """Motion M(frame) of a group in its pivot's axes (identity if no curves)."""
    ch = [group.value(c, frame, 0.0) for c in ("tx", "ty", "tz", "rx", "ry", "rz")]
    return transform_from_channels(ch, group.rotation_order)


def group_local_to_parent(group, frame: float) -> np.ndarray:
    P0 = pivot_frame(group)
    return P0 @ group_motion(group, frame) @ invert(P0)


def pivot_chain(project, group_id: str) -> list:
    """Groups from the root ancestor down to ``group_id``. Raises ValueError
    on a pivot-parent loop."""
    chain, seen = [], set()
    cur = project.try_find(group_id)
    while cur is not None:
        if cur.id in seen:
            raise ValueError(f"pivot parent loop at group {cur.name!r}")
        seen.add(cur.id)
        chain.append(cur)
        pid = getattr(cur, "pivot_parent_id", "")
        cur = project.try_find(pid) if pid else None
    return chain[::-1]


def group_to_world(project, group, frame: float) -> np.ndarray:
    """4x4 rest-space-to-world transform of a group at a frame (identity for
    camera groups, which have world-space points)."""
    if group.kind == "camera":
        return np.eye(4)
    M = np.eye(4)
    for g in pivot_chain(project, group.id):
        if g.kind == "camera":
            continue
        M = M @ group_local_to_parent(g, frame)
    return M


def convert_pivot_curves(old_P0, new_P0, motion_channels, order_old: str = "ZXY",
                         order_new: str | None = None, start=None) -> np.ndarray:
    """Re-express motion channels (n, 6) for a new static pivot frame so that
    P0' M' inv(P0') == P0 M inv(P0) on every frame. Returns (n, 6), unwrapped."""
    order_new = order_new or order_old
    M = transform_from_channels(motion_channels, order_old)
    Mn = invert(new_P0) @ old_P0 @ M @ invert(old_P0) @ new_P0
    out = np.zeros((len(M), 6))
    prev = None if start is None else np.asarray(start, np.float64)
    for n in range(len(M)):
        out[n] = channels_from_transform(Mn[n], order_new, prev)
        prev = out[n]
    return out
