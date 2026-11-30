"""Houdini scene-building script (.py), run inside Houdini (Python Shell, a
shelf tool, or `hython shot_houdini.py`).

Builds /obj/<shot> (a subnet) holding the camera (keyed every frame, rotation
order = ours, plate as background image), one subnet per point group with a
null per point, and geo nodes for meshes.  Houdini is Y-up like us; lengths
default to metres.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, Namer
from rexjaw.core.export.scene_eval import MESH_ORDER, Snapshot, footage_pattern
from rexjaw.core.export.transforms import decompose, euler_filter, matrix_to_euler

DATA_BEGIN = "# ---- REXJAW DATA BEGIN ----"
DATA_END = "# ---- REXJAW DATA END ----"


def _r(a, nd=10):
    return [round(float(x), nd) for x in np.asarray(a, float).reshape(-1)]


def _houdini_plate(plate: str) -> str:
    """#### -> $F4 (Houdini's padded frame variable)."""
    import re

    p = plate.replace("\\", "/")
    m = re.search(r"#+", p)
    if m:
        return p[:m.start()] + f"$F{len(m.group(0))}" + p[m.end():]
    return p


def build_data(snap: Snapshot) -> dict:
    names = Namer(prefix="n")
    cams = []
    for cam in snap.cameras:
        plate = ""
        if cam.plate:
            plate = _houdini_plate(footage_pattern(cam.node, "hash") if cam.plate == cam.node.footage
                                   else cam.plate)
        cams.append({
            "name": names(cam.name), "frames": [int(f) for f in cam.out_frames],
            "t": [_r(x) for x in cam.channels[:, :3]], "r": [_r(x) for x in cam.channels[:, 3:]],
            "rOrd": cam.rotation_order.lower(), "focal": _r(cam.focal),
            "aperture": float(cam.filmback[0]), "resx": cam.width, "resy": cam.height,
            "aspect": cam.pixel_aspect, "plate": plate,
            "plate_offset": int(cam.frames[0] - cam.out_frames[0]),
            # lens centre offset as screen window offset (fraction of the aperture width)
            "win": [cam.center_mm[0] / cam.filmback[0], cam.center_mm[1] * cam.pixel_aspect / cam.filmback[0]],
        })
    groups = []
    for g in snap.groups:
        gd = {"name": names(g.name), "kind": g.kind,
              "points": [{"name": names(p.name), "t": _r(p.local)} for p in g.points]}
        if g.kind != "camera":
            order = g.node.rotation_order
            n = len(snap.out_frames) if g.animated else 1
            gd["rOrd"] = order.lower()
            gd["frames"] = [int(f) for f in snap.out_frames[:n]]
            gd["t"] = [_r(x) for x in g.matrices[:n, :3, 3]]
            gd["r"] = [_r(x) for x in euler_filter(matrix_to_euler(g.matrices[:n, :3, :3], order), order)]
        groups.append(gd)
    meshes = []
    for m in snap.meshes:
        t, r, s = decompose(m.matrix, MESH_ORDER)
        md = {"name": names(m.name), "source": m.source.replace("\\", "/"),
              "t": _r(t), "r": _r(r), "s": _r(s), "rOrd": MESH_ORDER.lower()}
        if not m.source and m.data is not None and len(m.data.tris):
            md["vertices"] = [_r(x, 8) for x in m.data.vertices]
            md["tris"] = m.data.tris.tolist()
        meshes.append(md)
    return {"format": "rexjaw-houdini", "version": 1, "units": snap.units,
            "name": Namer()(snap.options.shot_name or "rexjaw_scene"),
            "frame_start": int(snap.out_frames[0]), "frame_end": int(snap.out_frames[-1]),
            "fps": snap.fps, "cameras": cams, "groups": groups, "meshes": meshes}


SCRIPT = r'''"""RexJaw Tracker scene for Houdini.  %(note)s

Run inside Houdini (Windows > Python Shell: exec(open(path).read())), from a
shelf tool, or with hython.  Builds /obj/<shot>; running it again replaces it.
"""
import json

import hou

%(begin)s
DATA = json.loads(%(data)r)
%(end)s


def _set(node, name, value):
    p = node.parm(name)
    if p is None:
        print("RexJaw: %%s has no parameter %%s" %% (node.path(), name))
        return
    p.set(value)


def _keys(node, frames, values, names):
    """values: per frame, one value per parm name.  One frame = static."""
    for i, name in enumerate(names):
        p = node.parm(name)
        if p is None:
            continue
        col = [v[i] for v in values]
        if len(frames) == 1 or len(set(col)) == 1:
            p.set(col[0])
            continue
        for f, v in zip(frames, col):
            k = hou.Keyframe()
            k.setFrame(f)
            k.setValue(v)
            k.setExpression("linear()")
            p.setKeyframe(k)


def build(data=DATA):
    obj = hou.node("/obj")
    old = obj.node(data["name"])
    if old is not None:
        old.destroy()
    root = obj.createNode("subnet", data["name"])
    hou.setFps(data["fps"])
    hou.playbar.setFrameRange(data["frame_start"], data["frame_end"])
    hou.playbar.setPlaybackRange(data["frame_start"], data["frame_end"])
    made = {}
    for c in data["cameras"]:
        cam = root.createNode("cam", c["name"])
        _set(cam, "xOrd", "srt")
        _set(cam, "rOrd", c["rOrd"])
        _keys(cam, c["frames"], c["t"], ("tx", "ty", "tz"))
        _keys(cam, c["frames"], c["r"], ("rx", "ry", "rz"))
        _set(cam, "focalunits", "mm")
        _keys(cam, c["frames"], [[f] for f in c["focal"]], ("focal",))
        _set(cam, "aperture", c["aperture"])
        _set(cam, "resx", c["resx"])
        _set(cam, "resy", c["resy"])
        _set(cam, "aspect", c["aspect"])
        _set(cam, "winx", c["win"][0])
        _set(cam, "winy", c["win"][1])
        if c["plate"]:
            # plate_offset != 0 (witness camera / frame shift): the background
            # is numbered in plate frames; adjust its frame by hand.
            _set(cam, "vm_background", c["plate"])
        made[c["name"]] = cam
    for g in data["groups"]:
        sub = root.createNode("subnet", g["name"])
        if g["kind"] != "camera":
            _set(sub, "rOrd", g["rOrd"])
            _keys(sub, g["frames"], g["t"], ("tx", "ty", "tz"))
            _keys(sub, g["frames"], g["r"], ("rx", "ry", "rz"))
        for p in g["points"]:
            n = sub.createNode("null", p["name"])
            for ax, v in zip("xyz", p["t"]):
                _set(n, "t" + ax, v)
        sub.layoutChildren()
        made[g["name"]] = sub
    for m in data["meshes"]:
        geo = root.createNode("geo", m["name"])
        for child in geo.children():
            child.destroy()
        if m["source"]:
            sop = geo.createNode("file")
            _set(sop, "file", m["source"])
        else:
            sop = geo.createNode("python")
            code = ("geo = hou.pwd().geometry()\n"
                    "pts = [geo.createPoint() for _ in range(%%d)]\n" %% len(m["vertices"]))
            sop.parm("python").set(code + "V = %%r\nT = %%r\n" %% (m["vertices"], m["tris"]) +
                                   "for p, v in zip(pts, V):\n    p.setPosition(v)\n"
                                   "for t in T:\n    pl = geo.createPolygon()\n"
                                   "    for i in t:\n        pl.addVertex(pts[i])\n")
        _set(geo, "rOrd", m["rOrd"])
        sop.setDisplayFlag(True)
        for ax, v in zip("xyz", m["t"]):
            _set(geo, "t" + ax, v)
        for ax, v in zip("xyz", m["r"]):
            _set(geo, "r" + ax, v)
        for ax, v in zip("xyz", m["s"]):
            _set(geo, "s" + ax, v)
        made[m["name"]] = geo
    root.layoutChildren()
    return made


build()
'''


def write_houdini(snap: Snapshot, path: Path) -> ExportResult:
    data = build_data(snap)
    text = SCRIPT % {"note": HEADER_NOTE, "begin": DATA_BEGIN, "end": DATA_END,
                     "data": json.dumps(data, separators=(",", ":"))}
    path.write_text(text, encoding="utf-8", newline="\n")
    notes = ["run inside Houdini (Python Shell or hython)"]
    if any(c["plate_offset"] for c in data["cameras"]):
        notes.append("plate frames differ from scene frames: set the background image frame offset by hand")
    return ExportResult([str(path)], notes)


def read_data(path: str | Path) -> dict:
    import ast

    text = Path(path).read_text(encoding="utf-8")
    block = text.split(DATA_BEGIN, 1)[1].split(DATA_END, 1)[0]
    return json.loads(ast.literal_eval(block.strip()[len("DATA = json.loads("):-1]))


register_format(ExportFormat(
    "houdini", "Houdini script (.py)", ".py", "m", write_houdini,
    "Python script that builds the camera, plate background, nulls and geometry in Houdini."))
