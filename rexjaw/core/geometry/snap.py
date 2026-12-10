"""Snap 3D points onto a mesh surface. No Qt.

Two ways, both returning commands for one undo step:

* ``closest``: each point moves to the nearest spot on the mesh surface.
* ``ray``: each point moves along the camera ray through its 2D track at the
  frame to where that ray meets the mesh, so its reprojection in that camera
  and frame is unchanged (the matchmove way to give a point its depth).

The new position is written to ``Point.pos`` (in the point's group space at the
frame) with ``solved = True``. Survey settings are left alone.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetResult
from rexjaw.core.geometry import xform
from rexjaw.core.geometry.loader import mesh_data


def _mesh_tris(project, mesh, frame):
    md = mesh_data(project, mesh, frame)
    return md.triangles(xform.mesh_to_world(project, mesh, frame))


def _to_group(project, point, world, frame):
    g = project.group_of(point.id)
    M = np.linalg.inv(xform.group_to_world(project, g, frame))
    return tuple(float(v) for v in xform.apply(M, world)[0])


def snap_commands(project, point_ids, mesh, frame: float, mode: str = "closest", camera=None,
                  width: int | None = None, height: int | None = None) -> tuple[list[Command], list[str]]:
    """(commands, ids of points that could not be snapped)."""
    from rexjaw.core.geometry import heavy

    md = mesh_data(project, mesh, frame)
    W = xform.mesh_to_world(project, mesh, frame)
    if not len(md.tris):
        return [], list(point_ids)
    cmds: list[Command] = []
    missed: list[str] = []
    view = None
    if mode == "ray":
        if camera is None:
            raise ValueError("snapping along the camera ray needs a camera")
        view = xform.camera_view(project, camera, frame, width, height)
    for pid in point_ids:
        p = project.find(pid)
        if mode == "ray":
            tr = p.tracks.get(camera.id)
            xy = tr.at(int(frame)) if tr is not None else None
            if xy is None:
                missed.append(pid)
                continue
            o, d = view.ray(np.array([xy]))
            hit = heavy.ray_hit(md, W, o[0], d[0])
            if hit is None:
                missed.append(pid)
                continue
            world = hit.point
        else:
            world, _k = heavy.closest_point(md, W, xform.point_world(project, p, frame))
        cmds.append(SetResult(pid, "pos", _to_group(project, p, world, frame)))
        cmds.append(SetResult(pid, "solved", True))
    return cmds, missed
