"""Blender scene-building script (.py), run inside Blender 2.8+ (Text editor >
Run Script, or `blender --python shot_blender.py`).

The script carries its data as JSON (the DATA block) and builds a "RexJaw"
collection: the camera (keyed every frame, rotation mode = our rotation
order), a movie-clip background with the plate, empties for points (camera
group points under a static Y-up -> Z-up empty, object groups as keyed
empties) and meshes.  Blender is Z-up, so every world transform is converted
with a +90 degree rotation about X; lengths default to metres.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, hex_to_rgb
from rexjaw.core.export.scene_eval import MESH_ORDER, Snapshot, footage_pattern
from rexjaw.core.export.transforms import Y_TO_Z_UP, decompose, euler_filter, matrix_to_euler

DATA_BEGIN = "# ---- REXJAW DATA BEGIN ----"
DATA_END = "# ---- REXJAW DATA END ----"


def _r(a, nd=10):
    return [round(float(x), nd) for x in np.asarray(a, float).reshape(-1)]


def _fps(fps: float) -> tuple[int, float]:
    n = int(round(fps))
    if abs(fps - n) < 1e-6:
        return n, 1.0
    n = int(round(fps * 1.001))
    return n, n / fps


def build_data(snap: Snapshot) -> dict:
    C = Y_TO_Z_UP
    cams = []
    for cam in snap.cameras:
        mb = C @ cam.matrices
        rot = euler_filter(matrix_to_euler(mb[:, :3, :3], cam.rotation_order), cam.rotation_order)
        plate = ""
        if cam.plate:
            plate = (footage_pattern(cam.node, "first") if cam.plate == cam.node.footage else cam.plate)
        cams.append({
            "name": cam.name,
            "frames": [int(f) for f in cam.out_frames],
            "location": [_r(t) for t in mb[:, :3, 3]],
            "rotation_deg": [_r(r) for r in rot],
            "rotation_mode": cam.rotation_order,
            "lens_mm": _r(cam.focal),
            "sensor_width": float(cam.filmback[0]),
            "sensor_height": float(cam.filmback[1]),
            "resolution": [cam.width, cam.height],
            "pixel_aspect": cam.pixel_aspect,
            "plate": plate.replace("\\", "/"),
            "plate_start": int(cam.out_frames[0]),
            # lens centre offset as Blender lens shift (fraction of the sensor width)
            "shift": [cam.center_mm[0] / cam.filmback[0],
                      cam.center_mm[1] * cam.pixel_aspect / cam.filmback[0]],
        })
    groups = []
    for g in snap.groups:
        gd = {"name": g.name, "kind": g.kind, "points": [
            {"name": p.name, "local": _r(p.local), "color": list(hex_to_rgb(p.color))} for p in g.points]}
        if g.kind == "camera":
            gd["rotation_order"] = "XYZ"
            gd["frames"] = [int(snap.out_frames[0])]
            gd["location"] = [[0.0, 0.0, 0.0]]
            gd["rotation_deg"] = [[90.0, 0.0, 0.0]]
        else:
            mb = C @ g.matrices
            order = g.node.rotation_order
            gd["rotation_order"] = order
            gd["frames"] = [int(f) for f in snap.out_frames] if g.animated else [int(snap.out_frames[0])]
            n = len(gd["frames"])
            gd["location"] = [_r(t) for t in mb[:n, :3, 3]]
            gd["rotation_deg"] = [_r(r) for r in euler_filter(matrix_to_euler(mb[:n, :3, :3], order), order)]
        groups.append(gd)
    meshes = []
    gnames = {g.node.id: g.name for g in snap.groups}
    for m in snap.meshes:
        md: dict = {"name": m.name, "source": m.source.replace("\\", "/")}
        parent = gnames.get(m.node.group_id, "")
        if parent:
            md["parent"] = parent
            md["location"], md["rotation_deg"], md["scale"] = _r(m.translate), _r(m.rotate), _r(m.scale)
        else:
            t, r, s = decompose(C @ m.matrix, MESH_ORDER)
            md["location"], md["rotation_deg"], md["scale"] = _r(t), _r(r), _r(s)
        if m.data is not None and len(m.data.tris):
            md["vertices"] = [_r(x, 8) for x in m.data.vertices]
            md["faces"] = [list(map(int, x)) for x in m.data.tris]
        meshes.append(md)
    fps, base = _fps(snap.fps)
    return {
        "format": "rexjaw-blender", "version": 1, "units": snap.units,
        "frame_start": int(snap.out_frames[0]), "frame_end": int(snap.out_frames[-1]),
        "fps": fps, "fps_base": base, "cameras": cams, "groups": groups, "meshes": meshes,
        "collection": snap.options.shot_name or "RexJaw",
    }


SCRIPT = r'''"""RexJaw Tracker scene for Blender.  %(note)s

Run inside Blender: Scripting workspace > Open > Run Script, or
    blender --python this_file.py
Builds a collection with the solved camera, plate background, point empties
and meshes.  Safe to run again: it replaces the collection it made before.
"""
import json
import math

import bpy

%(begin)s
DATA = json.loads(%(data)r)
%(end)s


def _collection(scene, name):
    old = bpy.data.collections.get(name)
    if old is not None:
        for ob in list(old.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(old)
    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    return coll


def _key(ob, frames, locs, rots_deg):
    for f, loc, rot in zip(frames, locs, rots_deg):
        ob.location = loc
        ob.rotation_euler = [math.radians(a) for a in rot]
        if len(frames) > 1:
            ob.keyframe_insert(data_path="location", frame=f)
            ob.keyframe_insert(data_path="rotation_euler", frame=f)


def _linear(ob):
    ad = getattr(ob, "animation_data", None)
    if ad is None or ad.action is None:
        return
    for fc in ad.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def build(data=DATA):
    scene = bpy.context.scene
    scene.frame_start = data["frame_start"]
    scene.frame_end = data["frame_end"]
    scene.render.fps = data["fps"]
    scene.render.fps_base = data["fps_base"]
    if data["units"] == "m":
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.scale_length = 1.0
    coll = _collection(scene, data["collection"])
    made = {}
    for c in data["cameras"]:
        cd = bpy.data.cameras.new(c["name"])
        cd.sensor_fit = "HORIZONTAL"
        cd.sensor_width = c["sensor_width"]
        cd.sensor_height = c["sensor_height"]
        cd.shift_x, cd.shift_y = c["shift"]
        cd.clip_start = 0.01
        cd.clip_end = 100000.0
        ob = bpy.data.objects.new(c["name"], cd)
        coll.objects.link(ob)
        ob.rotation_mode = c["rotation_mode"]
        _key(ob, c["frames"], c["location"], c["rotation_deg"])
        if len(set(c["lens_mm"])) > 1:
            for f, mm in zip(c["frames"], c["lens_mm"]):
                cd.lens = mm
                cd.keyframe_insert(data_path="lens", frame=f)
        else:
            cd.lens = c["lens_mm"][0]
        _linear(ob)
        _linear(cd)
        if scene.camera is None or c is data["cameras"][0]:
            scene.camera = ob
            scene.render.resolution_x, scene.render.resolution_y = c["resolution"]
            scene.render.resolution_percentage = 100
            scene.render.pixel_aspect_x = c["pixel_aspect"]
            scene.render.pixel_aspect_y = 1.0
        if c["plate"]:
            try:
                clip = bpy.data.movieclips.load(c["plate"])
                clip.frame_start = c["plate_start"]
                cd.show_background_images = True
                bg = cd.background_images.new()
                bg.source = "MOVIE_CLIP"
                bg.clip = clip
                scene.active_clip = clip
            except Exception as exc:  # plate missing on this machine
                print("RexJaw: could not load plate", c["plate"], exc)
        made[c["name"]] = ob
    for g in data["groups"]:
        gob = bpy.data.objects.new(g["name"], None)
        gob.empty_display_type = "PLAIN_AXES"
        coll.objects.link(gob)
        gob.rotation_mode = g["rotation_order"]
        _key(gob, g["frames"], g["location"], g["rotation_deg"])
        _linear(gob)
        made[g["name"]] = gob
        for p in g["points"]:
            pob = bpy.data.objects.new(p["name"], None)
            pob.empty_display_type = "SPHERE"
            pob.empty_display_size = 0.02
            coll.objects.link(pob)
            pob.parent = gob
            pob.location = p["local"]
            pob.color = list(p["color"]) + [1.0]
    for m in data["meshes"]:
        if "vertices" in m:
            me = bpy.data.meshes.new(m["name"])
            me.from_pydata(m["vertices"], [], m["faces"])
            me.update()
            ob = bpy.data.objects.new(m["name"], me)
            coll.objects.link(ob)
            ob.display_type = "WIRE"
        else:
            ob = bpy.data.objects.new(m["name"], None)
            coll.objects.link(ob)
            ob["rexjaw_source"] = m["source"]
            print("RexJaw: import", m["source"], "by hand and parent it to", m["name"])
        ob.rotation_mode = "ZXY"
        ob.location = m["location"]
        ob.rotation_euler = [math.radians(a) for a in m["rotation_deg"]]
        ob.scale = m["scale"]
        if m.get("parent") in made:
            ob.parent = made[m["parent"]]
    return made


if __name__ == "__main__":
    build()
'''


def write_blender(snap: Snapshot, path: Path) -> ExportResult:
    data = build_data(snap)
    text = SCRIPT % {"note": HEADER_NOTE, "begin": DATA_BEGIN, "end": DATA_END,
                     "data": json.dumps(data, separators=(",", ":"))}
    path.write_text(text, encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [f"run inside Blender; Z-up, units {snap.units}"])


def read_data(path: str | Path) -> dict:
    """The DATA block of a script written by write_blender (used to verify exports)."""
    import ast

    text = Path(path).read_text(encoding="utf-8")
    block = text.split(DATA_BEGIN, 1)[1].split(DATA_END, 1)[0]
    literal = block.strip()[len("DATA = json.loads("):-1]
    return json.loads(ast.literal_eval(literal))


register_format(ExportFormat(
    "blender", "Blender script (.py)", ".py", "m", write_blender,
    "Python script that builds the camera, plate, empties and meshes inside Blender."))
