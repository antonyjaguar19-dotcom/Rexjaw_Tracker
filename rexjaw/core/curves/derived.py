"""Curves calculated from a solved scene (Curve Editor, Calc menu):

* Calculate Custom Focus Curve: the lens's focus distance follows a point,
  per frame the distance from the camera to the point (metres);
* Calculate Interocular Distance Curve: per frame the distance between a
  stereo camera and its partner (scene units), as an "interocular" curve on
  the camera.
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetCurve
from rexjaw.core.export.transforms import UNIT_METRES
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T


def _frames(cam) -> np.ndarray:
    return np.arange(int(cam.first_frame), int(cam.last_frame) + 1)


def focus_curve_cmds(project, cam, point) -> list[Command]:
    """Lens focus_m curve: the distance from `cam` to `point` on every frame."""
    lens = project.try_find(cam.lens_id) if cam.lens_id else None
    if lens is None:
        raise ValueError(f"{cam.name} has no lens")
    if not point.solved:
        raise ValueError(f"{point.name} has no 3D position (calc first)")
    if not xform.has_motion(cam):
        raise ValueError(f"{cam.name} has no camera path (calc first)")
    m = UNIT_METRES.get(project.units, 0.01)
    fr = _frames(cam)
    d = []
    for f in fr:
        C = T.camera_to_world(cam, float(f))[:3, 3]
        d.append(float(np.linalg.norm(xform.point_world(project, point, float(f)) - C)) * m)
    return [SetCurve(lens.id, "focus_m", Curve(fr, np.asarray(d), "linear"))]


def interocular_curve_cmds(project, cam) -> list[Command]:
    """'interocular' curve on `cam`: distance to its stereo partner per frame."""
    partner = project.try_find(cam.stereo_partner_id) if cam.stereo_partner_id else None
    if partner is None:
        raise ValueError(f"{cam.name} has no stereo partner camera")
    if not (xform.has_motion(cam) and xform.has_motion(partner)):
        raise ValueError("both stereo cameras need a camera path (calc first)")
    fr = _frames(cam)
    d = [float(np.linalg.norm(T.camera_to_world(cam, float(f))[:3, 3]
                              - T.camera_to_world(partner, float(f))[:3, 3])) for f in fr]
    return [SetCurve(cam.id, "interocular", Curve(fr, np.asarray(d), "linear"))]
