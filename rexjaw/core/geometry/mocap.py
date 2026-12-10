"""Motion capture point groups (group kind "mocap"): their points move, each
position a pos_x / pos_y / pos_z curve (in the group's rest space) from
"Calc > Triangulate Mocap Points" or the solver.

* local_pos(point, frame): a point's position at a frame (its curves, or pos);
* overall_motion_cmds: "Extract Overall Motion of Mocap PGroup": the rigid
  motion of the group's points (its Motion Points, or all of them) goes into
  the group's tx..rz curves; the points keep only what moves relative to it.
* copy_cmds: "Copy Mocap Animation Data": one point's curves copied onto
  others, offset to start where they are (or as they are).
* trajectory(project, point, frames): world positions for drawing.
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.solve import transforms as T


def _apply(M, pts) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    return p @ M[:3, :3].T + M[:3, 3]

POS = ("pos_x", "pos_y", "pos_z")
MOTION = ("tx", "ty", "tz", "rx", "ry", "rz")


def animated(point) -> bool:
    return all(len(point.curves.get(c, ())) for c in POS)


def local_pos(point, frame: float) -> np.ndarray:
    if animated(point):
        return np.array([float(point.curves[c].evaluate(float(frame))) for c in POS])
    return np.asarray(point.pos, float)


def frames_of(points) -> np.ndarray:
    fr = set()
    for p in points:
        if animated(p):
            fr |= {int(f) for f in p.curves["pos_x"].frames}
    return np.array(sorted(fr), np.int64)


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """4x4 rigid M with M @ A ~ B (A, B: (n, 3), n >= 3)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = cb - R @ ca
    return M


def motion_points(project, group) -> list:
    ids = str(getattr(group, "motion_point_ids", "") or "").split()
    pts = [project.try_find(i) for i in ids]
    pts = [p for p in pts if p is not None and animated(p)]
    if len(pts) >= 3:
        return pts
    return [p for p in group.points if animated(p)]


def overall_motion_cmds(project, group, ref_frame: int | None = None) -> tuple[list, str]:
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.scene import Curve

    pts = motion_points(project, group)
    if len(pts) < 3:
        return [], "needs 3 or more animated (mocap) points"
    frames = frames_of(pts)
    if not len(frames):
        return [], "the points have no animation"
    ref = int(frames[0] if ref_frame is None else ref_frame)
    A = np.array([local_pos(p, ref) for p in pts])
    P0 = T.pivot_frame(group)
    Pi = T.invert(P0)
    chans, prev = [], None
    Ms = {}
    for f in frames:
        M = kabsch(A, np.array([local_pos(p, f) for p in pts]))
        Ms[int(f)] = M
        c = T.channels_from_transform(Pi @ M @ P0, group.rotation_order, prev)
        chans.append(c)
        prev = c
    chans = np.array(chans)
    cmds = [SetCurve(group.id, ch, Curve(frames.copy(), chans[:, k].copy())) for k, ch in enumerate(MOTION)]
    for p in group.points:
        if not animated(p):
            continue
        fr = np.array(p.curves["pos_x"].frames, np.int64)
        X = np.array([local_pos(p, f) for f in fr])
        L = np.array([_apply(T.invert(Ms.get(int(f), _nearest(Ms, f))), x)[0] for f, x in zip(fr, X)])
        cmds += [SetCurve(p.id, c, Curve(fr.copy(), L[:, k].copy())) for k, c in enumerate(POS)]
    return cmds, f"overall motion of {len(pts)} point(s) over {len(frames)} frame(s)"


def _nearest(Ms: dict, f) -> np.ndarray:
    k = min(Ms, key=lambda q: abs(q - int(f)))
    return Ms[k]


def copy_cmds(src, targets, keep_offset: bool = True) -> list:
    """Copy src's pos curves onto each target; keep_offset moves the copy so
    it starts at the target's own position."""
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.scene import Curve

    if not animated(src):
        return []
    fr = np.array(src.curves["pos_x"].frames, np.int64)
    X = np.array([local_pos(src, f) for f in fr])
    out = []
    for t in targets:
        if t.id == src.id:
            continue
        off = (local_pos(t, fr[0]) - X[0]) if keep_offset else np.zeros(3)
        Y = X + off
        out += [SetCurve(t.id, c, Curve(fr.copy(), Y[:, k].copy())) for k, c in enumerate(POS)]
    return out


def trajectory(project, point, frames) -> np.ndarray:
    g = project.group_of(point.id)
    out = []
    for f in frames:
        M = T.group_to_world(project, g, float(f)) if g is not None else np.eye(4)
        out.append(_apply(M, local_pos(point, f))[0])
    return np.array(out).reshape(-1, 3)


def _closest_point(origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Least-squares meeting point of rays (unit dirs)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def triangulate_cmds(project, groups=None) -> tuple[list, int, int]:
    """Triangulate Mocap Points From Sync'ed Cameras: each mocap point's
    position on every shot frame seen by 2 or more cameras (shot frame =
    camera frame * sync rate + frame offset), as pos_x/y/z curves in the
    group's rest space. (commands, points done, points with too few views)."""
    from rexjaw.core.commands import SetCurve, SetResult
    from rexjaw.core.geometry import xform
    from rexjaw.core.scene import Curve

    groups = [g for g in (groups or project.groups) if g.kind == "mocap"]
    cams = {c.id: c for c in project.cameras if xform.has_motion(c)}
    cmds, done, failed = [], 0, 0
    views: dict = {}
    for g in groups:
        for p in g.points:
            shots: dict[int, list] = {}
            for cid, t in p.tracks.items():
                cam = cams.get(cid)
                if cam is None:
                    continue
                for f, xy, v in zip(t.frames, t.xy, t.valid):
                    if not v:
                        continue
                    s = float(f) * float(getattr(cam, "sync_rate", 1.0) or 1.0) + float(cam.frame_offset)
                    if abs(s - round(s)) > 1e-6:
                        continue
                    key = (cid, int(f))
                    view = views.get(key)
                    if view is None:
                        view = views[key] = xform.camera_view(project, cam, float(f))
                    o, d = view.ray(np.asarray(xy, float)[None])
                    shots.setdefault(int(round(s)), []).append((o[0], d[0]))
            fr, Xs = [], []
            for s in sorted(shots):
                rays = shots[s]
                if len({tuple(np.round(o, 9)) for o, _d in rays}) < 2:
                    continue
                X = _closest_point(np.array([o for o, _ in rays]), np.array([d for _, d in rays]))
                Mi = T.invert(T.group_to_world(project, g, float(s)))
                fr.append(s)
                Xs.append(_apply(Mi, X)[0])
            if not fr:
                failed += 1
                continue
            Xs = np.array(Xs)
            fr = np.array(fr, np.int64)
            cmds += [SetCurve(p.id, c, Curve(fr.copy(), Xs[:, k].copy())) for k, c in enumerate(POS)]
            cmds += [SetResult(p.id, "pos", tuple(float(v) for v in Xs[0])), SetResult(p.id, "solved", True)]
            done += 1
    return cmds, done, failed
