"""Parameters the Adjustment menu's scripts add to the parameter adjustment
(as 3DE's adjust_*.py scripts do). They are kept in
``Project.extra["adjust_script"]`` (a list of keys) and listed after the
camera and lens parameters.

| field                      | node        | value                                          |
| -------------------------- | ----------- | ---------------------------------------------- |
| ``survey_x/_y/_z``         | point       | one coordinate of the survey position          |
| ``distance``               | constraint  | a distance constraint's distance               |
| ``plane_az/_el/_offset``   | constraint  | a plane constraint's normal (degrees) and offset |
| ``zoom_scale/_offset``     | camera      | focal curve * scale + offset (1 / 0 = as is)   |
| ``path_tx.._rz/_scale``    | camera      | whole camera path moved in global space        |
| ``cv:<channel>@<frame>``   | any         | the value of one curve key                     |
| ``lut:<name>``             | lens        | one distortion sample / parameter (2DLUT)      |
| ``focus_scale/_offset``    | camera      | the lens's focus curve * scale + offset        |
| ``io_scale/_offset``       | camera      | the interocular curve (or value) * s + offset  |
| ``nodal_x/_y/_z``          | camera      | path moved by an offset in camera space (near nodal) |
| ``piggy_tx.._rz``          | camera      | path = its partner's path * offset (piggyback) |
| ``stereo_zoom_offset``     | camera      | focal = the primary's focal + offset (secondary) |

The camera's relative parameters always read as "as is" (scale 1, offset
and moves 0): a value is applied to the curves as they are now.
"""
from __future__ import annotations

import math

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData

KEY = "adjust_script"
POINT = ("survey_x", "survey_y", "survey_z")
PLANE = ("plane_az", "plane_el", "plane_offset")
PATH = ("path_tx", "path_ty", "path_tz", "path_rx", "path_ry", "path_rz", "path_scale")
ZOOM = ("zoom_scale", "zoom_offset")
FOCUS = ("focus_scale", "focus_offset")
IO = ("io_scale", "io_offset")
NODAL = ("nodal_x", "nodal_y", "nodal_z")
PIGGY = ("piggy_tx", "piggy_ty", "piggy_tz", "piggy_rx", "piggy_ry", "piggy_rz")
SZOOM = ("stereo_zoom_offset",)
RELATIVE = ZOOM + PATH + FOCUS + IO + NODAL
IDENTITY = {"zoom_scale": 1.0, "path_scale": 1.0, "focus_scale": 1.0, "io_scale": 1.0}


def is_script(field: str) -> bool:
    return (field in POINT + PLANE + RELATIVE + PIGGY + SZOOM + ("distance",) or field.startswith("cv:")
            or field.startswith("lut:"))


class SetAdjustScript(Command):
    """The list of script parameters (undoable)."""

    def __init__(self, keys, label: str = "Adjust script parameters"):
        self.keys = list(dict.fromkeys(keys))
        self.old = None
        self.label = label

    def do(self, project) -> None:
        self.old = list(project.extra.get(KEY, []))
        if self.keys:
            project.extra[KEY] = list(self.keys)
        else:
            project.extra.pop(KEY, None)

    def undo(self, project) -> None:
        if self.old:
            project.extra[KEY] = list(self.old)
        else:
            project.extra.pop(KEY, None)


def keys(project) -> list[str]:
    return list(project.extra.get(KEY, []))


def add_cmds(project, new_keys) -> list[Command]:
    have = keys(project)
    add = [k for k in new_keys if k not in have]
    return [SetAdjustScript(have + add)] if add else []


# ------------------------------------------------------------------ keys


def point_keys(points) -> list[str]:
    return [f"{p.id}:{f}" for p in points if p.survey != "free" for f in POINT]


def distance_keys(constraints) -> list[str]:
    return [f"{c.id}:distance" for c in constraints if c.kind == "distance"]


def plane_keys(constraints) -> list[str]:
    return [f"{c.id}:{f}" for c in constraints if c.kind == "plane" for f in PLANE]


def zoom_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in ZOOM]


def path_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in PATH]


def lut_keys(lens) -> list[str]:
    from rexjaw.core.lens import get_model

    return [f"{lens.id}:lut:{p.name}" for p in get_model(lens.model).params]


def focus_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in FOCUS]


def io_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in IO]


def nodal_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in NODAL]


def piggy_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in PIGGY]


def stereo_zoom_keys(cam) -> list[str]:
    return [f"{cam.id}:{f}" for f in SZOOM]


def _partner(project, cam):
    pid = getattr(cam, "stereo_partner_id", "")
    p = project.try_find(pid) if pid else None
    if p is None:
        p = next((c for c in project.cameras if c.id != cam.id and c.kind != "reference"), None)
    return p


def _piggy_now(project, cam) -> np.ndarray:
    """Channels of cam's pose in its partner's camera space (first key frame)."""
    from rexjaw.core.geometry import lineup_pose as LP
    from rexjaw.core.solve import transforms as T

    p = _partner(project, cam)
    if p is None:
        return np.zeros(6)
    f = float(LP._frames(cam, 0)[0])
    return T.channels_from_transform(T.invert(T.camera_to_world(p, f)) @ T.camera_to_world(cam, f), "XYZ")


def _focal_now(project, cam, f: float) -> float:
    from rexjaw.core.geometry import xform

    return float(xform.focal_mm(cam, xform.lens_of(project, cam), f))


def cv_keys(selection) -> list[str]:
    """Keys of selected curve keys ({ChannelRef: frames})."""
    out = []
    for ref, frames in selection.items():
        for f in sorted(frames or ()):
            out.append(f"{ref.node_id}:cv:{ref.channel}@{int(f)}")
    return out


# ---------------------------------------------------------------- values


def _plane_now(project, con) -> tuple[np.ndarray, float]:
    ex = con.extra or {}
    if "normal" in ex:
        n = np.asarray(ex["normal"], float)
        n = n / max(np.linalg.norm(n), 1e-12)
        return n, float(ex.get("offset", con.value))
    P = np.array([project.find(q).pos for q in con.point_ids if project.try_find(q) is not None], float)
    if len(P) < 3:
        return np.array([0.0, 1.0, 0.0]), 0.0
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    n = n * np.sign(n[np.argmax(np.abs(n))])
    return n, float(c @ n)


def _normal(az_deg: float, el_deg: float) -> np.ndarray:
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def _cv(field: str) -> tuple[str, int]:
    ch, _, f = field[3:].rpartition("@")
    return ch, int(f)


def get_value(project, node, field: str) -> float:
    if field in POINT:
        return float(node.survey_pos[POINT.index(field)])
    if field == "distance":
        return float(node.value)
    if field in PLANE:
        n, off = _plane_now(project, node)
        if field == "plane_offset":
            return off
        if field == "plane_az":
            return math.degrees(math.atan2(n[1], n[0]))
        return math.degrees(math.asin(max(-1.0, min(1.0, n[2]))))
    if field in RELATIVE:
        return IDENTITY.get(field, 0.0)
    if field.startswith("lut:"):
        from rexjaw.core.adjust.params import dist_default

        return float(node.distortion.get(field[4:], dist_default(node, field[4:])))
    if field in PIGGY:
        return float(_piggy_now(project, node)[PIGGY.index(field)])
    if field in SZOOM:
        p = _partner(project, node)
        return 0.0 if p is None else _focal_now(project, node, 0.0) - _focal_now(project, p, 0.0)
    if field.startswith("cv:"):
        ch, f = _cv(field)
        c = node.curves.get(ch)
        return float(c.evaluate(float(f))) if c is not None and len(c) else 0.0
    raise KeyError(field)


def label(project, node, field: str) -> tuple[str, str]:
    """(label, unit)."""
    name = getattr(node, "name", node.id)
    if field in POINT:
        return f"{name} survey {field[-1]}", ""
    if field == "distance":
        return f"{name} distance", ""
    if field in PLANE:
        return f"{name} plane {field[6:]}", "deg" if field != "plane_offset" else ""
    if field in ZOOM:
        return f"{name} zoom curve {field[5:]}", "" if field == "zoom_scale" else "mm"
    if field in PATH:
        return f"{name} path {field[5:]}", "deg" if field[5:6] == "r" else ""
    if field.startswith("lut:"):
        return f"{name} {field[4:]}", ""
    if field in FOCUS:
        return f"{name} focus curve {field[6:]}", "" if field == "focus_scale" else "m"
    if field in IO:
        return f"{name} interocular {field[3:]}", ""
    if field in NODAL:
        return f"{name} nodal offset {field[-1]}", ""
    if field in PIGGY:
        return f"{name} piggyback {field[6:]}", "deg" if field[6:7] == "r" else ""
    if field in SZOOM:
        return f"{name} stereo zoom offset", "mm"
    ch, f = _cv(field)
    return f"{name} {ch} key at {f}", ""


def default_range(field: str, v: float) -> tuple[float, float]:
    if field in ("plane_az", "plane_el") or field in ("path_rx", "path_ry", "path_rz"):
        return v - 10.0, v + 10.0
    if field in ("zoom_scale", "path_scale", "focus_scale", "io_scale"):
        return 0.9, 1.1
    if field in ("zoom_offset", "stereo_zoom_offset"):
        return v - 2.0, v + 2.0
    if field in ("piggy_rx", "piggy_ry", "piggy_rz"):
        return v - 5.0, v + 5.0
    d = abs(v) * 0.1 + (1.0 if field != "distance" else 0.0)
    return v - d, v + d


def commands(project, node, values: dict[str, float]) -> list[Command]:
    """Commands that set a node's script parameters."""
    from rexjaw.core.geometry import lineup_pose as LP
    from rexjaw.core.solve import transforms as T

    out: list[Command] = []
    pt = {k: v for k, v in values.items() if k in POINT}
    if pt:
        s = list(node.survey_pos)
        for k, v in pt.items():
            s[POINT.index(k)] = float(v)
        out.append(SetAttr(node.id, "survey_pos", tuple(s)))
    if "distance" in values:
        out.append(SetAttr(node.id, "value", float(values["distance"])))
    pl = {k: v for k, v in values.items() if k in PLANE}
    if pl:
        cur = {f: get_value(project, node, f) for f in PLANE} | pl
        ex = dict(node.extra or {})
        ex["normal"] = [float(x) for x in _normal(cur["plane_az"], cur["plane_el"])]
        ex["offset"] = float(cur["plane_offset"])
        out.append(SetData(node.id, "extra", ex, "Adjust plane constraint"))
        out.append(SetAttr(node.id, "value", float(cur["plane_offset"])))
    zm = {k: v for k, v in values.items() if k in ZOOM}
    if zm:
        s, o = float(zm.get("zoom_scale", 1.0)), float(zm.get("zoom_offset", 0.0))
        c = node.curves.get("focal")
        if c is not None and len(c):
            n = c.copy()
            n.values = np.asarray(c.values, float) * s + o
            out.append(SetCurve(node.id, "focal", n))
        else:
            from rexjaw.core.geometry import xform

            lens = xform.lens_of(project, node)
            if lens is not None:
                out.append(SetAttr(lens.id, "focal_mm", float(lens.focal_mm) * s + o))
    pa = {k: v for k, v in values.items() if k in PATH}
    if pa and any(pa.get(k, IDENTITY.get(k, 0.0)) != IDENTITY.get(k, 0.0) for k in PATH):
        D = np.eye(4)
        D[:3, :3] = T.euler_to_matrix([pa.get("path_rx", 0.0), pa.get("path_ry", 0.0), pa.get("path_rz", 0.0)],
                                      node.rotation_order)
        D[:3, 3] = [pa.get("path_tx", 0.0), pa.get("path_ty", 0.0), pa.get("path_tz", 0.0)]
        sc = float(pa.get("path_scale", 1.0))
        frames = LP._frames(node, 0)
        rows, prev = [], None
        for f in frames:
            C = T.camera_to_world(node, float(f))
            C = C.copy()
            C[:3, 3] *= sc
            M = D @ C
            if prev is None:
                prev = np.array([node.value(ch, float(f), 0.0) for ch in LP.CH])
            prev = T.channels_from_transform(M, node.rotation_order, prev)
            rows.append(prev)
        out += LP._channel_commands(node, frames, np.array(rows))
    lut = {k[4:]: float(v) for k, v in values.items() if k.startswith("lut:")}
    if lut:
        out.append(SetData(node.id, "distortion", dict(node.distortion) | lut, "Adjust 2DLUT samples"))
    fo = {k: v for k, v in values.items() if k in FOCUS}
    if fo:
        from rexjaw.core.geometry import xform

        s_, o_ = float(fo.get("focus_scale", 1.0)), float(fo.get("focus_offset", 0.0))
        lens = xform.lens_of(project, node)
        if lens is not None:
            c = lens.curves.get("focus_m")
            if c is not None and len(c):
                n = c.copy()
                n.values = np.asarray(c.values, float) * s_ + o_
                out.append(SetCurve(lens.id, "focus_m", n))
            else:
                out.append(SetAttr(lens.id, "focus_m", float(lens.focus_m) * s_ + o_))
    io = {k: v for k, v in values.items() if k in IO}
    if io:
        s_, o_ = float(io.get("io_scale", 1.0)), float(io.get("io_offset", 0.0))
        c = node.curves.get("interocular")
        if c is not None and len(c):
            n = c.copy()
            n.values = np.asarray(c.values, float) * s_ + o_
            out.append(SetCurve(node.id, "interocular", n))
        else:
            out.append(SetAttr(node.id, "interocular", float(node.interocular) * s_ + o_))
    nd = {k: v for k, v in values.items() if k in NODAL}
    if nd and any(float(v) != 0.0 for v in nd.values()):
        off = np.array([float(nd.get(k, 0.0)) for k in NODAL])
        frames = LP._frames(node, 0)
        rows, prev = [], None
        for f in frames:
            C = T.camera_to_world(node, float(f)).copy()
            C[:3, 3] += C[:3, :3] @ off
            if prev is None:
                prev = np.array([node.value(ch, float(f), 0.0) for ch in LP.CH])
            prev = T.channels_from_transform(C, node.rotation_order, prev)
            rows.append(prev)
        out += LP._channel_commands(node, frames, np.array(rows))
    pg = {k: v for k, v in values.items() if k in PIGGY}
    partner = _partner(project, node) if (pg or "stereo_zoom_offset" in values) else None
    if pg and partner is not None:
        cur = _piggy_now(project, node)
        ch6 = np.array([float(pg.get(k, cur[i])) for i, k in enumerate(PIGGY)])
        O = T.transform_from_channels(ch6, "XYZ")
        frames = LP._frames(partner, 0)
        rows, prev = [], None
        for f in frames:
            M = T.camera_to_world(partner, float(f)) @ O
            if prev is None:
                prev = np.array([node.value(ch, float(f), 0.0) for ch in LP.CH])
            prev = T.channels_from_transform(M, node.rotation_order, prev)
            rows.append(prev)
        out += LP._channel_commands(node, frames, np.array(rows))
    if "stereo_zoom_offset" in values and partner is not None:
        from rexjaw.core.scene import Curve

        o_ = float(values["stereo_zoom_offset"])
        pc = partner.curves.get("focal")
        if pc is not None and len(pc):
            out.append(SetCurve(node.id, "focal", Curve(np.asarray(pc.frames).copy(),
                                                        np.asarray(pc.values, float) + o_)))
        else:
            out.append(SetCurve(node.id, "focal", Curve([0], [_focal_now(project, partner, 0.0) + o_])))
    for k, v in values.items():
        if k.startswith("cv:"):
            ch, f = _cv(k)
            c = node.curves.get(ch)
            if c is None:
                continue
            n = c.copy()
            i = np.flatnonzero(np.asarray(n.frames) == f)
            if len(i):
                n.values = np.asarray(n.values, float).copy()
                n.values[i[0]] = float(v)
                out.append(SetCurve(node.id, ch, n))
    return out
