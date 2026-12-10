"""Stereo tools of the Calc menu.

* Convert To Stereo: the camera gets a partner (a copy with its tracks): the
  two become a stereo rig (stereo_partner_id both ways; the first is the
  primary / left eye, the copy the secondary / right eye), the copy's path
  the primary's moved by the interocular along the primary's +X. The solver
  then calculates them as a rig.
* Scale Stereo Project Interocular: the whole scene scaled (about the
  origin) so the distance between the two cameras of the rig matches the
  primary's Interocular attribute.
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import SetAttr
from rexjaw.core.geometry import xform
from rexjaw.core.geometry.lineup_pose import CH, _channel_commands
from rexjaw.core.solve import transforms as T


def convert_to_stereo_cmds(project, cam) -> tuple[list, object]:
    from rexjaw.core import browser_edit as BE

    if cam.stereo_partner_id and project.try_find(cam.stereo_partner_id) is not None:
        raise ValueError(f"{cam.name} is already one of a stereo pair")
    cmds, new = BE.duplicate_camera(project, cam.id)
    new.name = project.unique_name("camera", f"{cam.name} right")
    new.stereo_partner_id = cam.id
    new.stereo_mode, new.stereo_side = "secondary", "right"
    new.interocular = cam.interocular
    for ch in CH:
        new.curves.pop(ch, None)
    cmds += [SetAttr(cam.id, "stereo_partner_id", new.id), SetAttr(cam.id, "stereo_mode", "primary"),
             SetAttr(cam.id, "stereo_side", "left")]
    frames = xform.frames_of([cam])
    if len(frames):
        off = np.eye(4)
        off[0, 3] = float(cam.interocular)
        rows, prev = [], None
        for f in frames:
            M = T.camera_to_world(cam, float(f)) @ off
            prev = T.channels_from_transform(M, cam.rotation_order, prev)
            rows.append(prev)
        cmds += _channel_commands(new, frames, np.array(rows))
    return cmds, new


def measured_interocular(project, cam, frame: float | None = None) -> float:
    partner = project.try_find(cam.stereo_partner_id) if cam.stereo_partner_id else None
    if partner is None:
        raise ValueError(f"{cam.name} has no stereo partner camera")
    fr = xform.frames_of([cam]) if frame is None else np.array([frame])
    if not len(fr):
        raise ValueError("the stereo cameras have no path yet (calc first)")
    d = [np.linalg.norm(T.camera_to_world(cam, float(f))[:3, 3] - T.camera_to_world(partner, float(f))[:3, 3])
         for f in fr]
    return float(np.median(d))


def scale_interocular_cmds(project, cam) -> tuple[list, float]:
    from rexjaw.core.geometry.orient import scene_transform_commands

    target = float(cam.interocular)
    have = measured_interocular(project, cam)
    if have <= 1e-12:
        raise ValueError("the two cameras are at the same place")
    s = target / have
    S = np.diag([s, s, s, 1.0])
    cmds = scene_transform_commands(project, S)
    partner = project.find(cam.stereo_partner_id)
    cmds += [SetAttr(cam.id, "interocular", target), SetAttr(partner.id, "interocular", target)]
    return cmds, s
