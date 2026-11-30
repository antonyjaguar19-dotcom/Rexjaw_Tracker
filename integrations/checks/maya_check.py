"""Open an exported .ma in mayapy and dump camera/point values as JSON (for tests).

    mayapy maya_check.py scene.ma first last point_name
"""
import json
import sys

import maya.standalone

maya.standalone.initialize()
import maya.cmds as mc  # noqa: E402

path, first, last, point = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
mc.file(path, o=True, f=True)
out = {"cams": {}}
for shape in mc.ls(type="camera"):
    tn = mc.listRelatives(shape, p=True)[0]
    if tn in ("persp", "top", "front", "side"):
        continue
    rows = []
    for f in range(first, last + 1):
        mc.currentTime(f)
        rows.append({"m": mc.xform(tn, q=True, ws=True, m=True), "fl": mc.getAttr(shape + ".fl"),
                     "hfa": mc.getAttr(shape + ".hfa")})
    out["cams"][tn] = rows
out["point"] = []
for f in range(first, last + 1):
    mc.currentTime(f)
    out["point"].append(mc.xform(point, q=True, ws=True, t=True))
out["locators"] = len(mc.ls(type="locator"))
out["image_planes"] = [mc.getAttr(i + ".imageName") for i in mc.ls(type="imagePlane")]
out["meshes"] = mc.ls(type="mesh")
print("JSON" + json.dumps(out))
