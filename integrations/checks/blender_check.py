"""Run an exported Blender script in background Blender and dump values as JSON.

    blender -b --factory-startup --python blender_check.py -- scene_blender.py point_name
"""
import json
import sys

import bpy

script, point = sys.argv[sys.argv.index("--") + 1:][:2]
ns = {"__name__": "rexjaw_build"}
exec(compile(open(script).read(), script, "exec"), ns)
ns["build"]()
sc = bpy.context.scene
out = {"cams": {}, "res": [sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x],
       "range": [sc.frame_start, sc.frame_end]}
for ob in bpy.data.objects:
    if ob.type == "CAMERA":
        rows = []
        for f in range(sc.frame_start, sc.frame_end + 1):
            sc.frame_set(f)
            rows.append({"m": [list(r) for r in ob.matrix_world], "lens": ob.data.lens,
                         "sensor": ob.data.sensor_width})
        out["cams"][ob.name] = rows
out["point"] = []
for f in range(sc.frame_start, sc.frame_end + 1):
    sc.frame_set(f)
    out["point"].append(list(bpy.data.objects[point].matrix_world.translation))
out["meshes"] = [o.name for o in bpy.data.objects if o.type == "MESH"]
out["clips"] = [c.filepath for c in bpy.data.movieclips]
print("JSON" + json.dumps(out))
