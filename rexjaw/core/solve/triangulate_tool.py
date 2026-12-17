"""Triangulate Points (3DE's Calc script, written for RexJaw): calculate the
3D position of points from their 2D tracks with the cameras (and point group
motion) held as they are. Useful after adding tracks to a solved shot.

A point needs valid tracks in at least two frames whose rays are not
parallel. The result is written like a calc result (pos, solved, error_px)
as undoable commands. No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetResult
from rexjaw.core.geometry import xform
from rexjaw.core.solve import geometry as geo
from rexjaw.core.solve import transforms as T

MIN_ANGLE_DEG = 0.5


def _views(project, point, group):
    """(poses, intrs, uvs) of a point's valid tracked frames, cameras relative to
    the point group's rest space."""
    poses, intrs, uvs = [], [], []
    for cam in project.cameras:
        t = point.tracks.get(cam.id)
        if t is None or not xform.has_motion(cam):
            continue
        for f, xy, ok in zip(t.frames, t.xy, t.valid):
            if not ok:
                continue
            view = xform.camera_view(project, cam, float(f))
            uv = view.undistort(np.asarray(xy, float).reshape(1, 2))[0] if view.distorting else np.asarray(xy, float)
            if not np.all(np.isfinite(uv)):
                continue
            # with rolling shutter the point's row was exposed a little before or after the frame's middle
            C = xform.camera_pose_at(cam, float(f), xform.row_time(cam, xy[1], view.height))
            M = T.invert(T.group_to_world(project, group, float(f))) @ C
            poses.append((M[:3, :3], M[:3, 3]))
            intrs.append((view.fx, view.fy, view.cx, view.cy))
            uvs.append(uv)
    return poses, intrs, uvs


def triangulate_point(project, point):
    """(position in the group's rest space, average error px), or None."""
    group = project.group_of(point.id)
    poses, intrs, uvs = _views(project, point, group)
    if len(poses) < 2:
        return None
    # the rays must open up enough for a depth
    d = [R @ geo.rays(np.asarray([uv]), intr)[0] for (R, _C), intr, uv in zip(poses, intrs, uvs)]
    ang = max(np.degrees(np.arccos(np.clip(np.dot(d[0], v), -1, 1))) for v in d[1:])
    if ang < MIN_ANGLE_DEG:
        return None
    X = geo.triangulate(poses, intrs, uvs)
    if X is None or not np.all(np.isfinite(X)):
        return None
    X = geo.refine_point(X, poses, intrs, uvs)
    errs = []
    for (R, C), intr, uv in zip(poses, intrs, uvs):
        p, z = geo.project(R, C, intr, X[None])
        if z[0] <= 0:
            return None
        errs.append(float(np.linalg.norm(p[0] - uv)))
    return X, float(np.mean(errs))


def triangulate_cmds(project, point_ids) -> tuple[list[Command], int, int]:
    """Commands for every point that triangulates. (commands, done, failed)."""
    cmds: list[Command] = []
    done = failed = 0
    for pid in point_ids:
        pt = project.try_find(pid)
        if pt is None or pt.KIND != "point":
            continue
        res = triangulate_point(project, pt)
        if res is None:
            failed += 1
            continue
        X, err = res
        cmds += [SetResult(pt.id, "pos", tuple(float(v) for v in X)), SetResult(pt.id, "solved", True),
                 SetResult(pt.id, "error_px", err)]
        done += 1
    return cmds, done, failed
