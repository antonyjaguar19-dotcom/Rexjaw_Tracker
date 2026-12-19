"""Run in Nuke (-t): paste exported lens-distortion nodes and print where they
read the plate.

    Nuke -t nuke_ld_eval.py WIDTH HEIGHT NODE.nk [NODE.nk ...]

Prints JSON: for each file and each direction (undistort, distort) the source
position (pixels, origin top left) of a grid of output points.
"""
import json
import sys

import nuke

W, H = int(sys.argv[1]), int(sys.argv[2])
XS, YS = [int(5 + i * (W - 11) / 10.0) for i in range(11)], [int(5 + i * (H - 11) / 6.0) for i in range(7)]
nuke.addFormat("%d %d 1 rexjaw_ld" % (W, H))
bg = nuke.nodes.Constant(format="rexjaw_ld", channels="rgba")
out = {"points": [[x + 0.5, H - (y + 0.5)] for y in YS for x in XS], "files": {}}
for path in sys.argv[3:]:
    before = set(nuke.allNodes())
    nuke.nodePaste(path)
    node = [n for n in nuke.allNodes() if n not in before and n.Class().startswith("LD_")][0]
    node.setInput(0, bg)
    node["mode"].setValue("STMap")
    res = {"class": node.Class()}
    for d in ("undistort", "distort"):
        node["direction"].setValue(d)
        res[d] = [[node.sample("red", x + 0.5, y + 0.5) * W, H - node.sample("green", x + 0.5, y + 0.5) * H]
                  for y in YS for x in XS]
    out["files"][path.replace("\\", "/").split("/")[-1]] = res
print("JSON" + json.dumps(out))
