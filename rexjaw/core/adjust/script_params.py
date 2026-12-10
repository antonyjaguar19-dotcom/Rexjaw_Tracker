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
IDENTITY = {"zoom_scale": 1.0, "path_scale": 1.0}


def is_script(field: str) -> bool:
    return field in POINT + PLANE + PATH + ZOOM + ("distance",) or field.startswith("cv:")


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
    if field in ZOOM or field in PATH:
        return IDENTITY.get(field, 0.0)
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
    ch, f = _cv(field)
    return f"{name} {ch} key at {f}", ""


def default_range(field: str, v: float) -> tuple[float, float]:
    if field in ("plane_az", "plane_el") or field in ("path_rx", "path_ry", "path_rz"):
        return v - 10.0, v + 10.0
    if field in ("zoom_scale", "path_scale"):
        return 0.9, 1.1
    if field == "zoom_offset":
        return -2.0, 2.0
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
