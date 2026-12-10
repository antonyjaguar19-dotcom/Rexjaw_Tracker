"""Build the QC scene in Blender, animate the camera for one shot, render the
undistorted overscan frames with Cycles and write the ground truth.

    blender -b -P tools/qc/blender_shots.py -- SHOT OUT_DIR TEXTURE_DIR [--frames a b] [--samples n]

Output in OUT_DIR/SHOT:
    undist/####.png   overscan renders (OVERSCAN x the plate, same pixel size)
    gt.json           camera pose per frame (and sub-frame, for rolling shutter),
                      lens per frame, filmback, scene primitives for ray casting

Blender camera axes: looks down -Z, +Y up, +X right. World: Z up, metres.
"""
from __future__ import annotations

import json
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shots as S  # noqa: E402

BOXES = [  # centre (x, y, z), size (x, y, z), rotation about Z (deg), texture
    ((-2.0, 1.0, 0.5), (1.0, 1.0, 1.0), 15.0, "box_a"),
    ((1.5, -0.5, 0.75), (1.2, 0.8, 1.5), -20.0, "box_b"),
    ((0.0, 3.0, 1.0), (2.0, 1.0, 2.0), 5.0, "box_c"),
    ((-3.5, -1.5, 0.3), (0.6, 0.6, 0.6), 40.0, "box_a"),
    ((3.5, 2.0, 1.25), (0.8, 0.8, 2.5), 0.0, "box_b"),
    ((-1.0, -3.0, 0.2), (1.5, 0.5, 0.4), -10.0, "box_c"),
    ((4.5, -2.5, 0.6), (1.0, 1.4, 1.2), 30.0, "box_a"),
]
PLANES = [  # name, centre, size (u, v), rotation (Euler deg), texture
    ("ground", (0.0, 0.0, 0.0), (24.0, 24.0), (0.0, 0.0, 0.0), "ground"),
    ("wall", (0.0, 7.0, 2.5), (24.0, 5.0), (90.0, 0.0, 0.0), "wall"),
    ("side", (-9.0, 0.0, 2.5), (14.0, 5.0), (90.0, 0.0, 90.0), "wall"),
]
TARGET = Vector((0.0, 0.5, 0.8))


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    shot, out, tex = a[0], a[1], a[2]
    frames = (S.FIRST, S.LAST)
    samples = 64
    if "--frames" in a:
        i = a.index("--frames")
        frames = (int(a[i + 1]), int(a[i + 2]))
    if "--samples" in a:
        samples = int(a[a.index("--samples") + 1])
    return shot, out, tex, frames, samples


def material(name, tex_dir, tex, scale):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.8
    img = nt.nodes.new("ShaderNodeTexImage")
    img.image = bpy.data.images.load(os.path.join(tex_dir, tex + ".png"), check_existing=True)
    img.interpolation = "Cubic"
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale[0], scale[1], 1.0)
    nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], img.inputs["Vector"])
    nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def build(tex_dir):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for name, c, size, rot, tex in PLANES:
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=c, rotation=[math.radians(r) for r in rot])
        o = bpy.context.object
        o.name = name
        o.scale = (size[0], size[1], 1.0)
        # one texture repeat per 24 m, square texels
        o.data.materials.append(material(name, tex_dir, tex, (size[0] / 24.0, size[1] / 24.0)))
    for i, (c, size, rz, tex) in enumerate(BOXES):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=c, rotation=(0, 0, math.radians(rz)))
        o = bpy.context.object
        o.name = f"box{i}"
        o.scale = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.cube_project(cube_size=1.0)
        bpy.ops.object.mode_set(mode="OBJECT")
        o.data.materials.append(material(o.name, tex_dir, tex, (0.15, 0.15)))  # one repeat per ~6.7 m
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(35)))
    bpy.context.object.data.energy = 3.5
    bpy.context.object.data.angle = math.radians(3)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.55, 0.6, 0.7, 1.0)
    bg.inputs["Strength"].default_value = 1.2
    sc.world = world
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam


def pose(path, f):
    """Camera position and look-at target for shot frame f (float)."""
    t = S.tnorm(f)
    sec = (f - S.FIRST) / 24.0
    if path == "arc":
        a = math.radians(S.lerp(-32.0, 28.0, S.smooth(t)))
        r = 9.0
        pos = Vector((r * math.sin(a), -r * math.cos(a), S.lerp(1.7, 2.1, t)))
        tgt = TARGET + Vector((0.3 * math.sin(2 * t), 0.0, 0.1 * t))
        return pos, tgt, 0.0
    if path == "shaky":
        a = math.radians(S.lerp(-40.0, 40.0, t))
        r = 8.0
        shake = Vector((0.12 * math.sin(2 * math.pi * 2.3 * sec), 0.08 * math.sin(2 * math.pi * 1.7 * sec + 1),
                        0.10 * math.sin(2 * math.pi * 3.1 * sec + 2)))
        pos = Vector((r * math.sin(a), -r * math.cos(a), 1.6)) + shake
        tgt = TARGET + Vector((0.6 * math.sin(2 * math.pi * 1.3 * sec), 0.0, 0.3 * math.sin(2 * math.pi * 2.9 * sec)))
        return pos, tgt, 2.0 * math.sin(2 * math.pi * 1.9 * sec)
    if path == "whip":
        pos = Vector((S.lerp(-2.5, 2.5, t), -9.0, 1.7))
        yaw = math.radians(18.0) * math.sin(2 * math.pi * 1.5 * t)
        d = TARGET - pos
        tgt = pos + Matrix.Rotation(yaw, 3, "Z") @ d
        return pos, tgt, 0.0
    if path == "zoomdolly":
        a = math.radians(S.lerp(-22.0, 20.0, t))
        r = S.lerp(7.0, 12.0, S.smooth(t))
        pos = Vector((r * math.sin(a), -r * math.cos(a), S.lerp(1.8, 2.4, t)))
        return pos, TARGET, 0.0
    raise ValueError(path)


def world_matrix(path, f):
    pos, tgt, roll = pose(path, f)
    q = (tgt - pos).to_track_quat("-Z", "Y")
    m = q.to_matrix().to_4x4()
    m = m @ Euler((0, 0, math.radians(roll))).to_matrix().to_4x4()
    m.translation = pos
    return m


def main():
    shot, out, tex_dir, frames, samples = args()
    spec = S.SHOTS[shot]
    sc, cam = build(tex_dir)
    sc.frame_start, sc.frame_end = S.FIRST, S.LAST
    sc.render.fps = 24
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = S.FB_W * S.OVERSCAN
    cam.data.sensor_height = S.FB_H * S.OVERSCAN
    cam.rotation_mode = "QUATERNION"
    # keys on every frame and on quarter frames (motion blur / rolling shutter sample in between)
    f = S.FIRST - 1.0
    while f <= S.LAST + 1.0 + 1e-9:
        m = world_matrix(spec["path"], f)
        cam.location = m.translation
        cam.rotation_quaternion = m.to_quaternion()
        cam.data.lens = spec["focal"](f)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        cam.data.keyframe_insert("lens", frame=f)
        f += 0.25
    for fc in list(cam.animation_data.action.fcurves) + list(cam.data.animation_data.action.fcurves):
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"

    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x = round(S.W * S.OVERSCAN)
    r.resolution_y = round(S.H * S.OVERSCAN)
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "Standard"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.seed = 7
    sc.cycles.max_bounces = 3
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
    except Exception as exc:  # noqa: BLE001
        print("GPU setup failed, CPU render:", exc)
    r.use_motion_blur = bool(spec["mblur"] or spec["rs"] > 0)
    r.motion_blur_shutter = 0.5
    sc.cycles.motion_blur_position = "CENTER"
    if spec["rs"] > 0:
        # readout time = shutter * (1 - duration) frames, top line first
        r.motion_blur_shutter = spec["rs"] / 0.9
        sc.cycles.rolling_shutter_type = "TOP"
        sc.cycles.rolling_shutter_duration = 0.1
    else:
        sc.cycles.rolling_shutter_type = "NONE"

    d = os.path.join(out, shot)
    os.makedirs(os.path.join(d, "undist"), exist_ok=True)
    gt = dict(shot=shot, title=spec["title"], first=S.FIRST, last=S.LAST, width=S.W, height=S.H,
              fb_w=S.FB_W, fb_h=S.FB_H, overscan=S.OVERSCAN, rs_readout=spec["rs"], motion_blur=spec["mblur"],
              shutter=r.motion_blur_shutter if r.use_motion_blur else 0.0,
              boxes=[dict(center=c, size=s, rot_z=rz) for c, s, rz, _t in BOXES],
              planes=[dict(name=n, center=c, size=s, rot=ro) for n, c, s, ro, _t in PLANES],
              frames={})
    for fr in range(S.FIRST, S.LAST + 1):
        subs = {}
        for k in range(-4, 5):
            ff = fr + k / 8.0
            sc.frame_set(fr, subframe=k / 8.0) if k >= 0 else sc.frame_set(fr - 1, subframe=1 + k / 8.0)
            subs[f"{k / 8.0:+.3f}"] = [list(row) for row in cam.matrix_world]
            _ = ff
        sc.frame_set(fr)
        gt["frames"][str(fr)] = dict(matrix_world=[list(row) for row in cam.matrix_world],
                                     sub=subs, **S.lens_at(shot, fr))
    with open(os.path.join(d, "gt.json"), "w") as fh:
        json.dump(gt, fh, indent=1)
    sc.frame_start, sc.frame_end = frames
    r.filepath = os.path.join(d, "undist", "")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(d, f"{shot}.blend"))
    bpy.ops.render.render(animation=True)
    print("DONE", shot)


main()
