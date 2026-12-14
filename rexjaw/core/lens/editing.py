"""Undoable edits of lens distortion parameters (used by the Lens Editor).

A parameter is in one of three modes:

* static   - its value is in Lens.distortion
* animated - a "dist:<param>" curve holds it per frame
* dynamic  - a lookup table in Lens.dynamic gives it from focal and/or focus

These helpers return lists of commands; run them with Session.batch so each
artist action is one undo step. No Qt.
"""
from __future__ import annotations

import copy

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData
from rexjaw.core.lens import focal_at, focus_at, get_model, lens_params
from rexjaw.core.lens.dynamic import BY, evaluate_table, new_table
from rexjaw.core.scene import Curve, Lens

MODES = ("static", "animated", "dynamic")


def param_mode(lens: Lens, name: str) -> str:
    c = lens.curves.get(f"dist:{name}")
    if c is not None and len(c):
        return "animated"
    if name in lens.dynamic:
        return "dynamic"
    return "static"


def _key_curve(curve: Curve | None, frame: int, value: float) -> Curve:
    if curve is None or not len(curve):
        return Curve([frame], [value])
    f = curve.frames.tolist()
    v = curve.values.tolist()
    if frame in f:
        v[f.index(frame)] = value
    else:
        f.append(frame)
        v.append(value)
    return Curve(f, v, curve.interp)


def _insert_stop(stops: list[float], x: float) -> tuple[list[float], int, bool]:
    for i, s in enumerate(stops):
        if abs(float(s) - x) < 1e-9:
            return list(stops), i, False
    new = sorted([float(s) for s in stops] + [x])
    return new, new.index(x), True


def table_with_value(table: dict, focal: float, focus: float, value: float) -> dict:
    """Copy of a dynamic table with `value` at (focal, focus), adding a stop
    (filled from the current interpolation) when needed."""
    t = copy.deepcopy(table)
    by = t["by"]
    if by in ("focal", "focus"):
        x = focal if by == "focal" else focus
        stops, i, added = _insert_stop(t[by], x)
        vals = [float(v) for v in t["values"]]
        if added:
            old = dict(t)
            vals = [evaluate_table(old, s if by == "focal" else focal, s if by == "focus" else focus)
                    for s in stops]
        vals[i] = float(value)
        t[by], t["values"] = stops, vals
        return t
    fl, i, add_r = _insert_stop(t["focal"], focal)
    fo, j, add_c = _insert_stop(t["focus"], focus)
    if add_r or add_c:
        old = copy.deepcopy(t)
        grid = [[evaluate_table(old, a, b) for b in fo] for a in fl]
    else:
        grid = [[float(v) for v in row] for row in t["values"]]
    grid[i][j] = float(value)
    t["focal"], t["focus"], t["values"] = fl, fo, grid
    return t


def set_param_commands(lens: Lens, name: str, value: float, frame: int, camera=None) -> list[Command]:
    """Set a parameter's value at a frame, in its current mode."""
    mode = param_mode(lens, name)
    if mode == "animated":
        ch = f"dist:{name}"
        return [SetCurve(lens.id, ch, _key_curve(lens.curves.get(ch), int(frame), float(value)))]
    if mode == "dynamic":
        dyn = copy.deepcopy(lens.dynamic)
        dyn[name] = table_with_value(dyn[name], focal_at(camera, lens, frame),
                                     focus_at(camera, lens, frame), value)
        return [SetData(lens.id, "dynamic", dyn, f"Set {name}")]
    dist = dict(lens.distortion)
    dist[name] = float(value)
    return [SetData(lens.id, "distortion", dist, f"Set {name}")]


def set_mode_commands(lens: Lens, name: str, mode: str, frame: int, camera=None,
                      by: str = "focal") -> list[Command]:
    """Switch a parameter between static, animated and dynamic, keeping its
    current value at this frame."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cur = param_mode(lens, name)
    if cur == mode:
        return []
    value = float(lens_params(lens, frame, camera).get(name, 0.0))
    cmds: list[Command] = []
    if cur == "animated":
        cmds.append(SetCurve(lens.id, f"dist:{name}", None))
    if cur == "dynamic" or (mode == "dynamic" and name in lens.dynamic):
        dyn = dict(lens.dynamic)
        dyn.pop(name, None)
        if mode != "dynamic":
            cmds.append(SetData(lens.id, "dynamic", dyn))
    if mode == "static":
        dist = dict(lens.distortion)
        dist[name] = value
        cmds.append(SetData(lens.id, "distortion", dist))
    elif mode == "animated":
        cmds.append(SetCurve(lens.id, f"dist:{name}", Curve([int(frame)], [value])))
    else:
        dyn = {k: v for k, v in lens.dynamic.items() if k != name}
        dyn[name] = new_table(by, value, focal_at(camera, lens, frame), focus_at(camera, lens, frame))
        cmds.append(SetData(lens.id, "dynamic", dyn))
        want = _merge_mode(getattr(lens, "dynamic_mode", "off"), by)
        if want != getattr(lens, "dynamic_mode", "off"):       # Dynamic Lens Distortion follows the tables
            cmds.append(SetAttr(lens.id, "dynamic_mode", want))
    return cmds


def _merge_mode(mode: str, by: str) -> str:
    """The Dynamic Lens Distortion mode covering both `mode` and a table `by`."""
    parts = {p for p in (mode, by) if p != "off"}
    if not parts:
        return "off"
    if len(parts) == 1:
        return parts.pop()
    return "focal_focus"


def set_model_commands(lens: Lens, model_name: str) -> list[Command]:
    """Change the model, keeping values of parameters the new model shares and
    dropping the others (static values, tables and curves)."""
    new = get_model(model_name)
    keep = {s.name for s in new.params}
    cmds: list[Command] = [SetAttr(lens.id, "model", model_name)]
    dist = {k: v for k, v in lens.distortion.items() if k in keep}
    if dist != lens.distortion:
        cmds.append(SetData(lens.id, "distortion", dist))
    dyn = {k: v for k, v in lens.dynamic.items() if k in keep}
    if dyn != lens.dynamic:
        cmds.append(SetData(lens.id, "dynamic", dyn))
    for ch in lens.curves:
        if ch.startswith("dist:") and ch[5:] not in keep:
            cmds.append(SetCurve(lens.id, ch, None))
    return cmds


def reset_commands(lens: Lens) -> list[Command]:
    """Every parameter back to the model default, static. Nothing when the lens
    is already there (no empty undo step)."""
    cmds: list[Command] = []
    if lens.distortion:
        cmds.append(SetData(lens.id, "distortion", {}))
    if lens.dynamic:
        cmds.append(SetData(lens.id, "dynamic", {}))
    cmds += [SetCurve(lens.id, ch, None) for ch in lens.curves if ch.startswith("dist:")]
    return cmds


def apply_values_commands(lens: Lens, values: dict[str, float], frame: int, camera=None) -> list[Command]:
    """Write solved values (one batch). Static parameters are updated in one
    SetData; animated ones get a key at `frame`; dynamic ones a table entry."""
    cmds: list[Command] = []
    dist = dict(lens.distortion)
    dyn = copy.deepcopy(lens.dynamic)
    for name, v in values.items():
        mode = param_mode(lens, name)
        if mode == "animated":
            ch = f"dist:{name}"
            cmds.append(SetCurve(lens.id, ch, _key_curve(lens.curves.get(ch), int(frame), float(v))))
        elif mode == "dynamic":
            dyn[name] = table_with_value(dyn[name], focal_at(camera, lens, frame),
                                         focus_at(camera, lens, frame), float(v))
        else:
            dist[name] = float(np.float64(v))
    if dist != lens.distortion:
        cmds.append(SetData(lens.id, "distortion", dist))
    if dyn != lens.dynamic:
        cmds.append(SetData(lens.id, "dynamic", dyn))
    return cmds


def _dynamic_key_frames(camera, lens: Lens, frame: int) -> list[int]:
    frames = {int(frame)}
    for node, chans in ((camera, ("focal", "focus_m")), (lens, ("focal_mm", "focus_m"))):
        if node is None:
            continue
        for ch in chans:
            c = node.curves.get(ch)
            if c is not None and len(c):
                frames.update(int(f) for f in c.frames)
    return sorted(frames)


def create_dynamic_stop_commands(lens: Lens, names: list[str] | None, frame: int,
                                 camera=None) -> list[Command]:
    """Ensure a dynamic distortion table exists for each parameter in `names`
    (seeded from existing focal/focus keyframes when newly created) and add a
    stop at `frame`'s current focal / focus distance."""
    by = getattr(lens, "dynamic_mode", "off")
    if by not in BY:
        by = "focal"
    model = get_model(getattr(lens, "model", "none"))
    if not names:
        names = [model.params[0].name] if model.params else []
    if not names:
        return []
    dyn = copy.deepcopy(lens.dynamic)
    frames = _dynamic_key_frames(camera, lens, frame)
    for name in names:
        params = lens_params(lens, frame, camera)
        val0 = float(params.get(name, lens.distortion.get(name, 0.0)))
        if name not in dyn:
            fl0 = focal_at(camera, lens, frames[0])
            fo0 = focus_at(camera, lens, frames[0])
            t = new_table(by, val0, fl0, fo0)
            for f in frames:
                t = table_with_value(t, focal_at(camera, lens, f), focus_at(camera, lens, f), val0)
            dyn[name] = t
        else:
            t = dyn[name]
            fl = focal_at(camera, lens, frame)
            fo = focus_at(camera, lens, frame)
            val = float(evaluate_table(t, fl, fo))
            dyn[name] = table_with_value(t, fl, fo, val)
    if dyn == lens.dynamic:
        return []
    cmds: list[Command] = [SetData(lens.id, "dynamic", dyn, "Create dynamic distortion stop")]
    want = _merge_mode(getattr(lens, "dynamic_mode", "off"), by)
    if want != getattr(lens, "dynamic_mode", "off"):
        cmds.append(SetAttr(lens.id, "dynamic_mode", want))
    return cmds
