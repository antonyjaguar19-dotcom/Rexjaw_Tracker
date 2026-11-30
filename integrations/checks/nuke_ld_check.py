"""List the knobs of lens-distortion plugin node classes in Nuke (for tests).

    nuke -t nuke_ld_check.py ClassA,ClassB,...
"""
import json
import sys

import nuke

out = {}
for cls in sys.argv[1].split(","):
    try:
        n = nuke.createNode(cls, inpanel=False)
    except Exception as exc:  # plugin not installed
        out[cls] = {"error": str(exc)}
        continue
    d = n.knobs().get("direction")
    out[cls] = {"knobs": sorted(n.knobs().keys()),
                "direction": list(d.values()) if d is not None and hasattr(d, "values") else []}
print("JSON" + json.dumps(out))
