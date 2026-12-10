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

FIELDS = ("focal_mm", "center_x", "center_y", "filmback_w", "filmback_h", "rs_readout")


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


def list_parameters(project: Project, camera_ids: Iterable[str] | None = None) -> list[ParamDef]:
    """Every adjustable parameter of the given cameras (all cameras when None)
    and of the lenses they use. Lenses no camera uses are listed when no camera
    filter is given."""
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
    for c in cams:
        w, h = c.filmback
        out.append(ParamDef(f"{c.id}:filmback_w", c.id, "filmback_w", f"{c.name} filmback width", "mm",
                            w, round(w * 0.9, 3), round(w * 1.1, 3)))
        out.append(ParamDef(f"{c.id}:filmback_h", c.id, "filmback_h", f"{c.name} filmback height", "mm",
                            h, round(h * 0.9, 3), round(h * 1.1, 3)))
        out.append(ParamDef(f"{c.id}:rs_readout", c.id, "rs_readout", f"{c.name} rolling-shutter readout",
                            "frame", c.rs_readout, 0.0, 1.0,
                            note="" if c.rolling_shutter else "turns rolling shutter on when applied"))
    out += _script_parameters(project)
    return out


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
    if fld == "filmback_w":
        return float(node.filmback[0])
    if fld == "filmback_h":
        return float(node.filmback[1])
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
            dist = {k[5:]: v for k, v in f.items() if k.startswith("dist:")}
            if dist:
                cmds.append(SetData(node_id, "distortion", dict(node.distortion) | dist, "Set distortion"))
            if "center_x" in f or "center_y" in f:
                cx, cy = node.center_offset
                cmds.append(SetAttr(node_id, "center_offset", (f.get("center_x", cx), f.get("center_y", cy))))
            bad = set(f) - {"focal_mm", "center_x", "center_y"} - {k for k in f if k.startswith("dist:")}
        elif isinstance(node, Camera):
            if "filmback_w" in f or "filmback_h" in f:
                w, h = node.filmback
                cmds.append(SetAttr(node_id, "filmback", (f.get("filmback_w", w), f.get("filmback_h", h))))
            if "rs_readout" in f:
                cmds.append(SetAttr(node_id, "rs_readout", min(1.0, max(0.0, f["rs_readout"]))))
                if not node.rolling_shutter:
                    cmds.append(SetAttr(node_id, "rolling_shutter", True))
            bad = set(f) - {"filmback_w", "filmback_h", "rs_readout"}
        else:
            raise KeyError(f"{node_id!r} is not a camera or lens")
        if bad:
            raise KeyError(f"{node.KIND} has no adjustable parameter {sorted(bad)}")
    return cmds


def apply_values(project: Project, values: Mapping[str, float]) -> None:
    """Set values directly on a (throw-away) project copy."""
    for c in value_commands(project, values):
        c.do(project)
