"""Attribute Editor rows that are not one node attribute.

3DE shows some values in a node's tab that RexJaw keeps elsewhere: a point's
2D tracking settings (in the tracking data, core/track/data.py), a lens's
filmback (on the cameras using the lens), a model's red/green/blue (its hex
colour). Each row here reads the value and turns an edit into undoable
commands. Names start with "~" (LAYOUT_3DE uses them as the row's attribute).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from rexjaw.core.commands import Command, SetAttr
from rexjaw.core.scene import AttrSpec, Project
from rexjaw.core.track import data as D


@dataclass
class Virtual:
    spec: AttrSpec
    get: Callable[[Project, Any], Any]
    cmds: Callable[[Project, list, Any], list[Command]]


def _ts(name: str, label: str, kind: str, **kw) -> Virtual:
    def get(project, node):
        return getattr(D.settings_for(project, node.id), name)

    def cmds(project, nodes, value):
        return D.set_point_settings_cmds(project, [n.id for n in nodes], **{name: value})

    return Virtual(AttrSpec(f"~ts_{name}", label, kind, **kw), get, cmds)


def _lens_cams(project, lens) -> list:
    return [c for c in project.cameras if c.lens_id == lens.id]


def _lens_cam(project, lens):
    cams = _lens_cams(project, lens)
    return cams[0] if cams else None


def _fb(i: int):
    def get(project, lens):
        c = _lens_cam(project, lens)
        return float(c.filmback[i]) if c is not None else 0.0

    def cmds(project, lenses, value):
        out = []
        for lens in lenses:
            for c in _lens_cams(project, lens):
                fb = list(c.filmback)
                fb[i] = float(value)
                out.append(SetAttr(c.id, "filmback", tuple(fb)))
        return out

    return get, cmds


def _aspect(project, lens) -> float:
    c = _lens_cam(project, lens)
    return float(c.filmback[0] / c.filmback[1]) if c is not None and c.filmback[1] else 0.0


def _angle(i: int):
    def get(project, lens):
        c = _lens_cam(project, lens)
        if c is None or lens.focal_mm <= 0:
            return 0.0
        return math.degrees(2 * math.atan(c.filmback[i] / (2 * lens.focal_mm)))

    def cmds(project, lenses, value):
        out = []
        for lens in lenses:
            c = _lens_cam(project, lens)
            if c is None or not 0 < float(value) < 179.9:
                continue
            f = c.filmback[i] / (2 * math.tan(math.radians(float(value)) / 2))
            out.append(SetAttr(lens.id, "focal_mm", float(f)))
        return out

    return get, cmds


def _pixel_aspect():
    def get(project, lens):
        c = _lens_cam(project, lens)
        return float(c.pixel_aspect) if c is not None else 1.0

    def cmds(project, lenses, value):
        return [SetAttr(c.id, "pixel_aspect", float(value)) for lens in lenses for c in _lens_cams(project, lens)]

    return get, cmds


def _rgb(i: int):
    def get(project, mesh):
        c = mesh.color.lstrip("#")
        try:
            return int(c[2 * i: 2 * i + 2], 16) / 255.0
        except ValueError:
            return 0.0

    def cmds(project, meshes, value):
        out = []
        for m in meshes:
            c = m.color.lstrip("#").ljust(6, "0")
            parts = [c[0:2], c[2:4], c[4:6]]
            parts[i] = f"{int(round(max(0.0, min(1.0, float(value))) * 255)):02x}"
            out.append(SetAttr(m.id, "color", "#" + "".join(parts)))
        return out

    return get, cmds


def _pf(key: str, default):
    def get(project, g):
        pf = g.postfilter or {}
        for v in pf.values():
            if isinstance(v, dict) and key in v:
                return v[key]
        return default

    def cmds(project, groups, value):
        from rexjaw.core.commands import SetData

        out = []
        for g in groups:
            pf = {ch: dict(v) for ch, v in (g.postfilter or {}).items()}
            for ch in ("tx", "ty", "tz", "rx", "ry", "rz"):
                pf.setdefault(ch, {"type": "off", "value": 50.0})[key] = value
            out.append(SetData(g.id, "postfilter", pf))
        return out

    return get, cmds


def _hidden():
    def get(project, p):
        return D.is_hidden(project, p.id)

    def cmds(project, points, value):
        return D.set_point_settings_cmds(project, [p.id for p in points], hidden=bool(value))

    return get, cmds


def _w(key: str, to=lambda v: v, back=lambda v: v):
    """The point's weighting (core/track/weights.py) on all its cameras."""
    from rexjaw.core.track import weights as W

    def cams(project, p):
        return list(p.tracks) or [c.id for c in project.cameras[:1]]

    def get(project, p):
        cs = cams(project, p)
        return back(getattr(W.settings(p, cs[0]), key)) if cs else back(getattr(W.WeightSettings(), key))

    def cmds(project, points, value):
        out = []
        for p in points:
            out += W.settings_cmds(p, cams(project, p), **{key: to(value)})
        return out

    return get, cmds


def _stats():
    def get(project, m):
        from rexjaw.core.geometry import loader

        try:
            d = loader.mesh_data(project, m)
        except Exception:
            return "-"
        return f"{len(d.vertices)} / {len(d.edges)} / {len(d.tris)}"

    return get, lambda *_a: []


def _cam_lens(project, cam):
    return project.try_find(cam.lens_id) if getattr(cam, "lens_id", "") else None


def _cam_value(channel: str, lens_attr: str):
    """Camera: the value beside the Focal Length / Focus Distance menu, at the
    camera's first frame: the camera's curve when it has one, else the lens's
    value. An edit sets the lens's value (the camera's curve, when there is
    one, is edited in the Curve Editor)."""
    def get(project, cam):
        lens = _cam_lens(project, cam)
        base = float(getattr(lens, lens_attr, 0.0)) if lens is not None else 0.0
        c = cam.curves.get(channel)
        if c is not None and len(c):
            return float(c.evaluate(float(getattr(cam, "first_frame", 1))))
        return base

    def cmds(project, cams, value):
        out, seen = [], set()
        for cam in cams:
            lens = _cam_lens(project, cam)
            if lens is not None and lens.id not in seen:
                seen.add(lens.id)
                out.append(SetAttr(lens.id, lens_attr, float(value)))
        return out

    return get, cmds


def _calc_range():
    """Camera: Frame Range, in the camera's frame numbers; the whole camera
    range until one is set (3DE shows 1001 - 1072 for a 1001 - 1072 plate)."""
    def get(project, cam):
        lo, hi = (float(v) for v in cam.calc_range)
        if (lo, hi) == (0.0, 0.0) or ((lo, hi) == (1.0, 100.0) and not cam.calc_range_on):
            return (float(cam.first_frame), float(cam.last_frame))
        return (lo, hi)

    def cmds(project, cams, value):
        return [SetAttr(c.id, "calc_range", (float(value[0]), float(value[1]))) for c in cams]

    return get, cmds


def _first_is():
    """Camera: First Frame is Frame - the number the first frame is shown as;
    the footage's own first number until one is set."""
    def get(project, cam):
        base = int(getattr(cam, "frame_number_base", 0) or 0)
        return base or int(cam.first_frame)

    def cmds(project, cams, value):
        return [SetAttr(c.id, "frame_number_base", 0 if int(value) == int(c.first_frame) else int(value))
                for c in cams]

    return get, cmds


_PROBED: dict[str, str] = {}


def _resolution():
    """Camera: Resolution as 3DE shows it, one read-only text:
    "1920x1080 PNG [8-bit int (unsigned)]"."""
    def get(project, cam):
        w, h = int(getattr(cam, "width", 0) or 0), int(getattr(cam, "height", 0) or 0)
        text = f"{w}x{h}"
        src = str(getattr(cam, "footage", "") or "")
        if not src:
            return text
        if src not in _PROBED:
            desc = ""
            try:
                from rexjaw.core import image_io
                from rexjaw.core.footage import detect

                seq = detect(src)
                info = image_io.probe(seq.path(seq.first))
                fmt = {"openexr": "EXR", "jpeg": "JPEG", "png": "PNG", "tiff": "TIFF", "dpx": "DPX",
                       "cineon": "CIN", "targa": "TGA"}.get(info.format.lower(), info.format.upper())
                desc = f" {fmt} [{info.bit_depth}]" if info.bit_depth else f" {fmt}"
            except Exception:
                desc = ""
            _PROBED[src] = desc
        return text + _PROBED[src]

    return get, lambda *_a: []


def _v(name, label, kind, pair, **kw) -> Virtual:
    return Virtual(AttrSpec(name, label, kind, **kw), pair[0], pair[1])


VIRTUAL: dict[str, dict[str, Virtual]] = {
    "point": {
        "~ts_mode": _ts("mode", "Trackingmode", "enum", choices=D.MODES),
        "~ts_direction": _ts("direction", "Direction", "enum", choices=D.DIRECTIONS),
        "~ts_rgb": _ts("rgb", "RGB Weights", "vec3", minimum=0.0, maximum=1.0),
        "~ts_blur": _ts("blur", "Blurring", "enum", choices=D.BLURS),
        "~ts_deep": _ts("deep", "Deep Tracking", "int", minimum=0, maximum=10),
        "~ts_luma": _ts("luma", "Compensate Luminance Changes", "bool"),
        "~ts_template": _ts("template", "Reference Pattern", "enum", choices=D.TEMPLATE_UPDATES),
        "~ts_ref_rotate": _ts("ref_rotate", "Rotate Reference Pattern", "bool"),
        "~ts_ref_scale": _ts("ref_scale", "Scale Reference Pattern", "bool"),
        "~ts_keys_while": _ts("keys_while", "Create Keyframes While Tracking", "bool"),
        "~ts_min_quality": _ts("min_quality", "Sensitivity", "float", minimum=0.0, maximum=1.0),
        "~ts_stop_low": _ts("stop_low", "Stop Low Quality Tracking", "bool"),
        "~ts_spline_boxes": _ts("spline_boxes", "Spline Tracking Boxes", "bool"),
        "~hidden": _v("~hidden", "Hide From Display Area", "bool", _hidden()),
        "~w_weight": _v("~w_weight", "Static Weight", "float", _w("weight"), minimum=0.0, maximum=100.0),
        "~w_mode": _v("~w_mode", "Point Weighting", "enum", _w("auto", lambda v: v == "quality",
                                                              lambda v: "quality" if v else "static"),
                      choices=("static", "quality")),
        "~w_position": _v("~w_position", "Position Weight Blending", "bool", _w("position", bool)),
        "~w_timeline": _v("~w_timeline", "Timeline Weight Blending", "bool", _w("timeline", bool)),
    },
    "lens": {
        "~fb_w": _v("~fb_w", "Filmback Width", "float", _fb(0), unit="mm", minimum=0.01, maximum=1000),
        "~fb_h": _v("~fb_h", "Filmback Height", "float", _fb(1), unit="mm", minimum=0.01, maximum=1000),
        "~film_aspect": _v("~film_aspect", "Film Aspect", "float", (_aspect, lambda *_a: []), readonly=True),
        "~h_angle": _v("~h_angle", "Horizontal Angle", "float", _angle(0), unit="deg", minimum=0.01, maximum=179.9),
        "~v_angle": _v("~v_angle", "Vertical Angle", "float", _angle(1), unit="deg", minimum=0.01, maximum=179.9),
        "~pixel_aspect": _v("~pixel_aspect", "Pixel Aspect", "float", _pixel_aspect(), minimum=0.1, maximum=4.0),
    },
    "mesh": {
        "~rgb_r": _v("~rgb_r", "Red", "float", _rgb(0), minimum=0.0, maximum=1.0),
        "~rgb_g": _v("~rgb_g", "Green", "float", _rgb(1), minimum=0.0, maximum=1.0),
        "~rgb_b": _v("~rgb_b", "Blue", "float", _rgb(2), minimum=0.0, maximum=1.0),
        "~stats": _v("~stats", "Points/Lines/Polygons", "str", _stats(), readonly=True),
    },
    "camera": {
        "~calc_range": _v("~calc_range", "Frame Range", "vec2", _calc_range(), decimals=0),
        "~first_is": _v("~first_is", "First Frame is Frame", "int", _first_is(), minimum=-1e7, maximum=1e7),
        "~resolution": _v("~resolution", "Resolution", "str", _resolution(), readonly=True),
        "~focal_now": _v("~focal_now", "Focal Length", "float", _cam_value("focal", "focal_mm"), unit="mm",
                         minimum=0.1, maximum=5000, decimals=4),
        "~focus_now": _v("~focus_now", "Focus Distance", "float", _cam_value("focus", "focus_m"), unit="m",
                         minimum=0.01, maximum=1e6, decimals=2),
    },
    "group": {
        "~pf_mode": Virtual(AttrSpec("~pf_mode", "Postfilter Mode", "enum",
                                     choices=("off", "smooth", "fourier", "median")), *_pf("type", "off")),
        "~pf_value": Virtual(AttrSpec("~pf_value", "Position", "float", minimum=0.0, maximum=100.0),
                             *_pf("value", 50.0)),
    },
}
