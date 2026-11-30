"""Open an exported .nk in Nuke terminal mode and dump values as JSON.

    nuke -t nuke_check.py scene.nk camera_name range=FIRST:LAST [render_node out.exr frame=F]

(Nuke would read bare numbers as a frame range, hence the key=value form.)
"""
import json
import sys

import nuke

path, cam = sys.argv[1], sys.argv[2]
first, last = (int(x) for x in sys.argv[3].split("=")[1].split(":"))  # "range=1001:1012"
nuke.scriptOpen(path)
c = nuke.toNode(cam)
rows = []
for f in range(first, last + 1):
    rows.append([c["translate"].valueAt(f, i) for i in range(3)] + [c["rotate"].valueAt(f, i) for i in range(3)]
                + [c["focal"].valueAt(f), c["haperture"].value()])
out = {"cam": rows, "classes": sorted({n.Class() for n in nuke.allNodes()})}
if len(sys.argv) > 6:
    node, dst, frame = sys.argv[4], sys.argv[5], int(sys.argv[6].split("=")[1])
    w = nuke.nodes.Write(file=dst.replace("\\", "/"), file_type="exr", datatype="32 bit float")
    w.setInput(0, nuke.toNode(node))
    nuke.execute(w, frame, frame)
    out["rendered"] = dst
print("JSON" + json.dumps(out))
