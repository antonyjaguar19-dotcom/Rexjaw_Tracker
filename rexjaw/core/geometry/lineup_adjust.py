"""Lineup adjustments (3DE-style Camera Roll / Focal Length / Distortion
sliders): read the value at a frame and build the undoable commands that set it.

* Camera roll: rotation about the camera's own view axis. Setting it rolls the
  whole shot by the same amount (R' = R @ Rz(delta) on every key), so the
  camera path keeps its shape.
* Focal length: the camera's "focal" curve when it has one (the whole curve
  is offset), else the lens focal length.
* Distortion: the lens model's first parameter (the degree-2 term), its curve
  offset when animated, else its static value.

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


def roll_commands(cam, frame: float, new_roll: float) -> list[Command]:
    """Roll the whole shot so the roll at `frame` becomes `new_roll`."""
    delta = float(new_roll) - camera_roll(cam, frame)
    if abs(delta) < 1e-12:
        return []
    if cam.rotation_order == "ZXY":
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
    Rz = T.euler_to_matrix([0.0, 0.0, delta], "ZXY")
    out, prev = [], None
    vals = []
    for f in frames:
        M = T.camera_to_world(cam, float(f))
        M[:3, :3] = M[:3, :3] @ Rz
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


def focal_commands(project, cam, frame: float, new_mm: float) -> list[Command]:
    new_mm = max(0.1, float(new_mm))
    c = cam.curves.get("focal")
    if c is not None and len(c):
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


def distortion_commands(lens, cam, frame: float, new_value: float) -> list[Command]:
    name = distortion_param(lens)
    if name is None:
        return []
    c = lens.curves.get(f"dist:{name}")
    if c is not None and len(c):
        new = c.copy()
        new.values = new.values + (float(new_value) - distortion(lens, cam, frame))
        return [SetCurve(lens.id, f"dist:{name}", new)]
    return [SetData(lens.id, "distortion", dict(lens.distortion, **{name: float(new_value)}), "Set distortion")]
