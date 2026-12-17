"""Steps after the calc that follow Attribute Editor settings:

* Infinitely Distant points: the calc only finds their direction (they steer
  the camera's rotation, never its position), so they are placed far out
  along their average viewing ray (stars, horizon, far mountains);
* Point Finetuning (project): solved points re-triangulated with the
  cameras held, that many times;
* Invert Point Cloud Hint (point group): a warning when the solved near
  point ends up further from the cameras than the far point.
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetResult
from rexjaw.core.geometry import xform
from rexjaw.core.solve import geometry as geo
from rexjaw.core.solve import transforms as T
from rexjaw.core.solve.triangulate_tool import _views

FAR = 10000.0          # infinite points: this many times the scene's size away


def _scene_size(project) -> float:
    P = [np.asarray(p.pos, float) for p in project.points() if p.solved and not getattr(p, "infinite", False)]
    C = []
    for cam in project.cameras:
        if xform.has_motion(cam):
            for f in (cam.first_frame, cam.last_frame):
                C.append(T.camera_to_world(cam, float(f))[:3, 3])
    allp = np.array(P + C).reshape(-1, 3)
    if len(allp) < 2:
        return 100.0
    return float(max(np.ptp(allp, axis=0).max(), 1e-3))


def infinite_cmds(project) -> list[Command]:
    cmds: list[Command] = []
    size = None
    for pt in project.points():
        if not getattr(pt, "infinite", False):
            continue
        g = project.group_of(pt.id)
        poses, intrs, uvs = _views(project, pt, g)
        if not poses:
            continue
        d = np.mean([R @ geo.rays(np.asarray([uv]), intr)[0] for (R, _C), intr, uv in zip(poses, intrs, uvs)], 0)
        n = np.linalg.norm(d)
        if n < 1e-9:
            continue
        size = size or _scene_size(project)
        C = np.mean([c for (_R, c) in poses], 0)
        X = C + d / n * size * FAR
        cmds += [SetResult(pt.id, "pos", tuple(float(v) for v in X)), SetResult(pt.id, "solved", True)]
        if g.kind != "camera" or pt.passive:            # the calc measured the others
            cmds.append(SetResult(pt.id, "error_px", 0.0))
    return cmds


def _better_position(project, pt):
    """(position, average error px) that fits the point's tracks better with the cameras held,
    or None when the calc's own position is at least as good."""
    poses, intrs, uvs = _views(project, pt, project.group_of(pt.id))
    if len(poses) < 2:
        return None

    def misses(X):
        e = []
        for (R, C), intr, uv in zip(poses, intrs, uvs):
            q, z = geo.project(R, C, intr, X[None])
            e.append(float(np.linalg.norm(q[0] - uv)) if z[0] > 0 else np.inf)
        return np.array(e)

    X0 = np.asarray(pt.pos, float)
    e0 = misses(X0)
    if not np.all(np.isfinite(e0)):
        return None
    X = geo.refine_point(X0, poses, intrs, uvs)
    if not np.all(np.isfinite(X)):
        return None
    e = misses(X)
    if not np.sum(e ** 2) < np.sum(e0 ** 2) * (1 - 1e-6) or np.median(e) > np.median(e0) * 1.02:
        return None
    return X, float(e.mean())


def finetune_cmds(project, passes: int) -> list[Command]:
    # Point Finetuning refits free static points with the cameras held. Points whose position
    # the calc ties to something else keep the calc's result: mocap points (they move),
    # surveyed points (pulled towards their survey) and points in constraints (plane, line ...).
    tied = set()
    for c in getattr(project, "constraints", []) or []:
        tied.update(getattr(c, "point_ids", []) or [])
    ids = [p.id for g in project.groups if g.kind != "mocap" for p in g.points
           if p.solved and p.survey == "free" and not p.passive and not getattr(p, "infinite", False)
           and p.id not in tied]
    cmds: list[Command] = []
    for _ in range(max(0, int(passes))):
        got = []
        for pid in ids:
            better = _better_position(project, project.find(pid))
            if better is not None:
                X, err = better
                got += [SetResult(pid, "pos", tuple(float(v) for v in X)), SetResult(pid, "error_px", err)]
        for c in got:
            c.do(project)
        cmds += got
    return cmds


def invert_warnings(project) -> list[str]:
    out = []
    for g in project.groups:
        if not getattr(g, "invert_hint", False) or not g.invert_near_id or not g.invert_far_id:
            continue
        near, far = project.try_find(g.invert_near_id), project.try_find(g.invert_far_id)
        if near is None or far is None or not (near.solved and far.solved):
            continue
        dn, df = [], []
        for cam in project.cameras:
            if not xform.has_motion(cam):
                continue
            c = T.camera_to_world(cam, float(cam.first_frame))[:3, 3]
            dn.append(np.linalg.norm(xform.point_world(project, near, cam.first_frame) - c))
            df.append(np.linalg.norm(xform.point_world(project, far, cam.first_frame) - c))
        if dn and np.mean(dn) > np.mean(df):
            out.append(f"{g.name}: the near point {near.name} came out further away than the far point "
                       f"{far.name} - the point cloud is probably inverted (depth flipped); "
                       f"set rootframes further apart or add survey and calc again")
    return out


def after_calc(project, cmds: list[Command]) -> tuple[list[Command], list[str]]:
    """Extra commands and warnings for a calc whose commands are `cmds`."""
    import copy

    shift = any(getattr(c, "sync_mode", "") == "secondary" and getattr(c, "adjust_timeshift", False)
                for c in project.cameras)
    if not (any(getattr(p, "infinite", False) for p in project.points())
            or getattr(project, "point_finetune", 0) > 0 or shift
            or any(getattr(g, "invert_hint", False) for g in project.groups)):
        return [], []
    trial = copy.deepcopy(project)
    for c in copy.deepcopy(cmds):
        c.do(trial)
    extra = infinite_cmds(trial)
    for c in extra:
        c.do(trial)
    extra += finetune_cmds(trial, getattr(project, "point_finetune", 0))
    warn = invert_warnings(trial)
    if shift:
        more, notes = timeshift_cmds(trial)
        extra += more
        warn += notes
    return extra, warn


def _angular_speed(cam, frames: np.ndarray) -> np.ndarray:
    R = [T.camera_to_world(cam, float(f))[:3, :3] for f in frames]
    out = [0.0]
    for a, b in zip(R, R[1:]):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        out.append(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
    return np.array(out)


def timeshift_cmds(project, search: float = 48.0, step: float = 1.0) -> tuple[list[Command], list[str]]:
    """Camera: Synchronization > Adjust Timeshift - the frame offset of a
    secondary camera that best lines up its rotation speed over time with the
    primary camera's (both solved), written to the secondary's Frame Offset."""
    from rexjaw.core.commands import SetAttr

    prim = next((c for c in project.cameras if getattr(c, "sync_mode", "") == "primary"), None)
    if prim is None or not xform.has_motion(prim):
        return [], []
    cmds, notes = [], []
    pf = np.arange(prim.first_frame, prim.last_frame + 1, dtype=float)
    ps = _angular_speed(prim, pf)
    for cam in project.cameras:
        if cam is prim or getattr(cam, "sync_mode", "") != "secondary" or not getattr(cam, "adjust_timeshift", False):
            continue
        if not xform.has_motion(cam):
            continue
        cf = np.arange(cam.first_frame, cam.last_frame + 1, dtype=float)
        cs = _angular_speed(cam, cf)
        rate = float(getattr(cam, "sync_rate", 1.0))
        best, best_err = None, np.inf
        for off in np.arange(-search, search + step / 2, step):
            shot = cf * rate + off
            ok = (shot >= pf[0]) & (shot <= pf[-1])
            if ok.sum() < max(8, len(cf) // 3):
                continue
            ref = np.interp(shot[ok], pf, ps)
            err = float(np.mean((cs[ok] - ref) ** 2))
            if err < best_err:
                best, best_err = float(off), err
        if best is None:
            continue
        best = int(round(best))          # Frame Offset is whole frames
        if best != int(cam.frame_offset):
            cmds.append(SetAttr(cam.id, "frame_offset", best))
            notes.append(f"{cam.name}: timeshift adjusted to {best:g} frames against {prim.name}; calc again "
                         "to solve with it")
    return cmds, notes
