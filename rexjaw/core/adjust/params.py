"""Camera and lens values that the parameter adjustment can search over.

A parameter is addressed by a key ``"<node id>:<field>"``:

| field              | node   | value                                         |
| ------------------ | ------ | --------------------------------------------- |
| ``focal_mm``       | lens   | ``Lens.focal_mm``                              |
| ``dist:<name>``    | lens   | ``Lens.distortion[name]`` (static value)      |
| ``center_x/_y``    | lens   | ``Lens.center_offset`` in mm                  |
| ``filmback_w/_h``  | camera | ``Camera.filmback`` in mm                     |
| ``rs_readout``     | camera | ``Camera.rs_readout`` (frames)                |

``value_commands`` turns a set of values into undoable commands (SetAttr /
SetData), so applying a result is part of one undo step together with the
trial's solve commands.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from rexjaw.core.commands import Command, SetAttr, SetData
from rexjaw.core.scene import Camera, Lens, Project

FIELDS = ("focal_mm", "center_x", "center_y", "focus_m", "filmback_w", "filmback_h",
          "pixel_aspect", "interocular", "vertical_shift", "depth_shift", "timeshift", "rs_readout")
ADJUST_KEY = "adjust_params"


@dataclass(frozen=True)
class ParamDef:
    key: str
    node_id: str
    field: str
    label: str
    unit: str
    current: float
    default_min: float
    default_max: float
    animated: bool = False   # a curve overrides the static value; adjusting it is refused
    note: str = ""

    @property
    def solver_flag(self) -> str:
        """Which solver option solves this parameter itself ('' = none)."""
        if self.field == "focal_mm":
            return "focal"
        if self.field.startswith("dist:"):
            return "distortion"
        if self.field in ("center_x", "center_y"):
            return "center"
        if self.field == "rs_readout":
            return "rolling_shutter"
        return ""


def split_key(key: str) -> tuple[str, str]:
    node_id, _, fld = key.partition(":")
    if not fld:
        raise KeyError(f"bad parameter key {key!r}")
    return node_id, fld


def _dist_names(lens: Lens) -> list[tuple[str, str, float, float, float]]:
    """(name, label, default, min, max) of the lens model's parameters, then
    any extra values already stored on the lens (a model the build does not
    know)."""
    out: list[tuple[str, str, float, float, float]] = []
    try:
        from rexjaw.core.lens import get_model

        for p in get_model(lens.model).params:
            out.append((p.name, p.label, p.default, p.minimum, p.maximum))
    except Exception:  # pragma: no cover - lens package broken
        pass
    known = {n for n, *_ in out}
    for name in lens.distortion:
        if name not in known:
            out.append((name, name, 0.0, -10.0, 10.0))
    return out


def dist_default(lens: Lens, name: str) -> float:
    for n, _label, default, _lo, _hi in _dist_names(lens):
        if n == name:
            return float(default)
    return 0.0


def list_parameters(project: Project, camera_ids: Iterable[str] | None = None,
                    adjusted_only: bool = False) -> list[ParamDef]:
    """Every adjustable parameter of the given cameras (all cameras when None)
    and of the lenses they use. When `adjusted_only` is True, keep only parameters
    currently marked Adjust in the Attribute Editor or Adjustment scripts."""
    cams = [c for c in project.cameras if camera_ids is None or c.id in set(camera_ids)]
    lens_ids: list[str] = []
    for c in cams:
        if c.lens_id and c.lens_id not in lens_ids:
            lens_ids.append(c.lens_id)
    if camera_ids is None:
        lens_ids += [l.id for l in project.lenses if l.id not in lens_ids]
    out: list[ParamDef] = []
    for lid in lens_ids:
        lens = project.try_find(lid)
        if not isinstance(lens, Lens):
            continue
        anim_focal = "focal_mm" in lens.curves and len(lens.curves["focal_mm"]) > 0
        anim_focal |= any("focal" in c.curves and len(c.curves["focal"]) for c in project.cameras
                          if c.lens_id == lens.id)
        f = lens.focal_mm
        out.append(ParamDef(f"{lens.id}:focal_mm", lens.id, "focal_mm", f"{lens.name} focal length", "mm",
                            f, max(0.1, round(f * 0.5, 3)), round(f * 1.5, 3), anim_focal,
                            "animated focal: adjust the curve instead" if anim_focal else ""))
        for name, label, default, lo, hi in _dist_names(lens):
            cur = float(lens.distortion.get(name, default))
            anim = f"dist:{name}" in lens.curves and len(lens.curves[f"dist:{name}"]) > 0
            out.append(ParamDef(f"{lens.id}:dist:{name}", lens.id, f"dist:{name}", f"{lens.name} {label}", "",
                                cur, max(lo, cur - 0.2), min(hi, cur + 0.2), anim,
                                "animated: adjust the curve instead" if anim else ""))
        cx, cy = lens.center_offset
        out.append(ParamDef(f"{lens.id}:center_x", lens.id, "center_x", f"{lens.name} lens centre x", "mm",
                            cx, cx - 0.5, cx + 0.5))
        out.append(ParamDef(f"{lens.id}:center_y", lens.id, "center_y", f"{lens.name} lens centre y", "mm",
                            cy, cy - 0.5, cy + 0.5))
        anim_focus = "focus_m" in lens.curves and len(lens.curves["focus_m"]) > 0
        fm = float(lens.focus_m)
        out.append(ParamDef(f"{lens.id}:focus_m", lens.id, "focus_m", f"{lens.name} focus distance", "m",
                            fm, max(0.01, round(fm * 0.5, 3)), round(fm * 1.5, 3), anim_focus,
                            "animated focus: adjust the curve instead" if anim_focus else ""))
    for c in cams:
        w, h = c.filmback
        out.append(ParamDef(f"{c.id}:filmback_w", c.id, "filmback_w", f"{c.name} filmback width", "mm",
                            w, round(w * 0.9, 3), round(w * 1.1, 3)))
        out.append(ParamDef(f"{c.id}:filmback_h", c.id, "filmback_h", f"{c.name} filmback height", "mm",
                            h, round(h * 0.9, 3), round(h * 1.1, 3)))
        pa = float(c.pixel_aspect)
        out.append(ParamDef(f"{c.id}:pixel_aspect", c.id, "pixel_aspect", f"{c.name} pixel aspect", "",
                            pa, max(0.1, round(pa * 0.8, 3)), round(pa * 1.2, 3)))
        io = float(c.interocular)
        out.append(ParamDef(f"{c.id}:interocular", c.id, "interocular", f"{c.name} interocular distance", "",
                            io, io - 2.0, io + 2.0))
        vs = float(c.vertical_shift)
        out.append(ParamDef(f"{c.id}:vertical_shift", c.id, "vertical_shift", f"{c.name} vertical shift", "",
                            vs, vs - 1.0, vs + 1.0))
        ds = float(c.depth_shift)
        out.append(ParamDef(f"{c.id}:depth_shift", c.id, "depth_shift", f"{c.name} depth shift", "",
                            ds, ds - 1.0, ds + 1.0))
        fo = float(c.frame_offset)
        out.append(ParamDef(f"{c.id}:timeshift", c.id, "timeshift", f"{c.name} timeshift", "frame",
                            fo, fo - 2.0, fo + 2.0))
        out.append(ParamDef(f"{c.id}:rs_readout", c.id, "rs_readout", f"{c.name} rolling-shutter readout",
                            "frame", c.rs_readout, 0.0, 1.0,
                            note="" if c.rolling_shutter else "turns rolling shutter on when applied"))
    out += _script_parameters(project)
    if adjusted_only:
        flags = adjusted_keys(project)
        out = [d for d in out if d.key in flags]
    return out


class SetAdjustFlags(Command):
    """Undoable update to Project.extra['adjust_params']."""

    def __init__(self, keys: Iterable[str], label: str = "Toggle Adjust parameter"):
        self.keys = list(dict.fromkeys(keys))
        self.old: list[str] | None = None
        self.label = label

    def do(self, project: Project) -> None:
        self.old = list(project.extra.get(ADJUST_KEY, []))
        if self.keys:
            project.extra[ADJUST_KEY] = list(self.keys)
        else:
            project.extra.pop(ADJUST_KEY, None)

    def undo(self, project: Project) -> None:
        if self.old:
            project.extra[ADJUST_KEY] = list(self.old)
        else:
            project.extra.pop(ADJUST_KEY, None)


def adjusted_keys(project: Project) -> set[str]:
    """All parameter keys currently set to Adjust in the project."""
    from rexjaw.core.adjust import script_params as S

    keys = set(project.extra.get(ADJUST_KEY, []))
    keys.update(S.keys(project))
    for c in project.cameras:
        if getattr(c, "rs_adjust", False):
            keys.add(f"{c.id}:rs_readout")
        else:
            keys.discard(f"{c.id}:rs_readout")
        if getattr(c, "adjust_timeshift", False):
            keys.add(f"{c.id}:timeshift")
        else:
            keys.discard(f"{c.id}:timeshift")
    return keys


def is_adjusted(project: Project, key: str) -> bool:
    return key in adjusted_keys(project)


def set_adjusted_commands(project: Project, keys: str | Iterable[str], enabled: bool) -> list[Command]:
    """Undoable commands to turn Adjust on or off for one or more parameter keys."""
    from rexjaw.core.adjust import script_params as S

    key_list = [keys] if isinstance(keys, str) else list(keys)
    cmds: list[Command] = []
    extra = list(project.extra.get(ADJUST_KEY, []))
    extra_changed = False
    script = list(S.keys(project))
    script_changed = False
    for key in key_list:
        node_id, fld = split_key(key)
        node = project.try_find(node_id)
        if fld == "rs_readout":
            if isinstance(node, Camera) and bool(node.rs_adjust) != bool(enabled):
                cmds.append(SetAttr(node.id, "rs_adjust", bool(enabled)))
            continue
        if fld == "timeshift":
            if isinstance(node, Camera) and bool(node.adjust_timeshift) != bool(enabled):
                cmds.append(SetAttr(node.id, "adjust_timeshift", bool(enabled)))
            continue
        if S.is_script(fld):
            if enabled and key not in script:
                script.append(key)
                script_changed = True
            elif not enabled and key in script:
                script.remove(key)
                script_changed = True
            continue
        if enabled and key not in extra:
            extra.append(key)
            extra_changed = True
        elif not enabled and key in extra:
            extra.remove(key)
            extra_changed = True
    if script_changed:
        cmds.append(S.SetAdjustScript(script, "Set adjusted script parameters"))
    if extra_changed:
        cmds.append(SetAdjustFlags(extra))
    return cmds


def clear_adjusted_commands(project: Project, keys: Iterable[str] | None = None) -> list[Command]:
    """Undoable commands to turn off Adjust for given keys (or every adjusted parameter)."""
    targets = list(adjusted_keys(project)) if keys is None else list(keys)
    return set_adjusted_commands(project, targets, False)


def _script_parameters(project: Project) -> list[ParamDef]:
    """The Adjustment menu's script parameters (script_params)."""
    from rexjaw.core.adjust import script_params as S

    out: list[ParamDef] = []
    for key in S.keys(project):
        node_id, fld = split_key(key)
        node = project.try_find(node_id)
        if node is None:
            continue
        try:
            v = S.get_value(project, node, fld)
        except (KeyError, ValueError, IndexError):
            continue
        lab, unit = S.label(project, node, fld)
        lo, hi = S.default_range(fld, v)
        out.append(ParamDef(key, node_id, fld, lab, unit, v, lo, hi))
    return out


def get_value(project: Project, key: str) -> float:
    from rexjaw.core.adjust import script_params as S

    node_id, fld = split_key(key)
    node = project.find(node_id)
    if S.is_script(fld):
        return S.get_value(project, node, fld)
    if fld == "focal_mm":
        return float(node.focal_mm)
    if fld.startswith("dist:"):
        return float(node.distortion.get(fld[5:], dist_default(node, fld[5:])))
    if fld == "center_x":
        return float(node.center_offset[0])
    if fld == "center_y":
        return float(node.center_offset[1])
    if fld == "focus_m":
        return float(node.focus_m)
    if fld == "filmback_w":
        return float(node.filmback[0])
    if fld == "filmback_h":
        return float(node.filmback[1])
    if fld == "pixel_aspect":
        return float(node.pixel_aspect)
    if fld in ("interocular", "vertical_shift", "depth_shift"):
        return float(getattr(node, fld))
    if fld == "timeshift":
        return float(node.frame_offset)
    if fld == "rs_readout":
        return float(node.rs_readout)
    raise KeyError(f"unknown parameter field {fld!r}")


def value_commands(project: Project, values: Mapping[str, float]) -> list[Command]:
    """Commands that set these parameter values (one per node attribute)."""
    by_node: dict[str, dict[str, float]] = {}
    for key, v in values.items():
        node_id, fld = split_key(key)
        by_node.setdefault(node_id, {})[fld] = float(v)
    from rexjaw.core.adjust import script_params as S

    cmds: list[Command] = []
    for node_id, f in by_node.items():
        node = project.find(node_id)
        script = {k: v for k, v in f.items() if S.is_script(k)}
        if script:
            cmds += S.commands(project, node, script)
            f = {k: v for k, v in f.items() if k not in script}
            if not f:
                continue
        if isinstance(node, Lens):
            if "focal_mm" in f:
                cmds.append(SetAttr(node_id, "focal_mm", f["focal_mm"]))
            if "focus_m" in f:
                cmds.append(SetAttr(node_id, "focus_m", max(0.01, f["focus_m"])))
            dist = {k[5:]: v for k, v in f.items() if k.startswith("dist:")}
            if dist:
                cmds.append(SetData(node_id, "distortion", dict(node.distortion) | dist, "Set distortion"))
            if "center_x" in f or "center_y" in f:
                cx, cy = node.center_offset
                cmds.append(SetAttr(node_id, "center_offset", (f.get("center_x", cx), f.get("center_y", cy))))
            bad = set(f) - {"focal_mm", "focus_m", "center_x", "center_y"} - {k for k in f if k.startswith("dist:")}
        elif isinstance(node, Camera):
            if "filmback_w" in f or "filmback_h" in f:
                w, h = node.filmback
                cmds.append(SetAttr(node_id, "filmback", (f.get("filmback_w", w), f.get("filmback_h", h))))
            if "pixel_aspect" in f:
                cmds.append(SetAttr(node_id, "pixel_aspect", min(4.0, max(0.1, f["pixel_aspect"]))))
            for attr in ("interocular", "vertical_shift", "depth_shift"):
                if attr in f:
                    cmds.append(SetAttr(node_id, attr, f[attr]))
            if "timeshift" in f:
                cmds.append(SetAttr(node_id, "frame_offset", int(round(f["timeshift"]))))
            if "rs_readout" in f:
                cmds.append(SetAttr(node_id, "rs_readout", min(1.0, max(0.0, f["rs_readout"]))))
                if not node.rolling_shutter:
                    cmds.append(SetAttr(node_id, "rolling_shutter", True))
            bad = set(f) - {"filmback_w", "filmback_h", "pixel_aspect", "interocular",
                            "vertical_shift", "depth_shift", "timeshift", "rs_readout"}
        else:
            raise KeyError(f"{node_id!r} is not a camera or lens")
        if bad:
            raise KeyError(f"{node.KIND} has no adjustable parameter {sorted(bad)}")
    return cmds


def apply_values(project: Project, values: Mapping[str, float]) -> None:
    """Set values directly on a (throw-away) project copy."""
    for c in value_commands(project, values):
        c.do(project)
