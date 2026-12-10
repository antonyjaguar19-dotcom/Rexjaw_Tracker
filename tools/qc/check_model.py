"""Check ldmodel.py against 3DE's own lens model (removeDistortion2D) and
against RexJaw's radial_standard_deg4."""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import ldmodel as L  # noqa: E402
import tde_bridge  # noqa: E402
from shots import FB_H, FB_W, H, W  # noqa: E402

C2, C4 = 0.06, -0.012
pts = [(0.5, 0.5), (0.9, 0.5), (0.5, 0.95), (0.05, 0.05), (0.98, 0.97), (0.3, 0.7), (0.73, 0.21)]
code = r'''
import json
lens = tde4.createLens()
tde4.setLensFBackWidth(lens, %(fbw)r)
tde4.setLensFBackHeight(lens, %(fbh)r)
tde4.setLensFilmAspect(lens, %(fbw)r / %(fbh)r)
tde4.setLensFocalLength(lens, 3.5)
tde4.setLensLDModel(lens, "3DE4 Radial - Standard, Degree 4")
tde4.setLensLDAdjustableParameter(lens, "Distortion - Degree 2", 3.5, 100.0, %(c2)r)
tde4.setLensLDAdjustableParameter(lens, "Quartic Distortion - Degree 4", 3.5, 100.0, %(c4)r)
cam = tde4.createCamera("SEQUENCE")
tde4.setCameraLens(cam, lens)
tde4.setCameraImageWidth(cam, %(w)d) if "setCameraImageWidth" in dir(tde4) else None
out = [tde4.removeDistortion2D(cam, 1, list(p)) for p in %(pts)r]
names = [tde4.getLDModelParameterName("3DE4 Radial - Standard, Degree 4", i) for i in range(tde4.getLDModelNoParameters("3DE4 Radial - Standard, Degree 4"))]
json.dump(dict(out=out, names=names, models=tde4.getLensLDModelList()), open(r"E:\QC_3DE_vs_RexJaw\scripts\check_model.json", "w"))
tde4.deleteCamera(cam)
tde4.deleteLens(lens)
''' % dict(fbw=FB_W / 10, fbh=FB_H / 10, c2=C2, c4=C4, pts=pts, w=W)
print(tde_bridge.run(code, "check_model", 60))
res = json.load(open(r"E:\QC_3DE_vs_RexJaw\scripts\check_model.json"))
print("params:", res["names"])
print("models:", res["models"])
for (ux, uy), (tx, ty) in zip(pts, res["out"]):
    x, y = ux * W, (1 - uy) * H                    # 3DE unit coords: origin lower left, y up
    mx, my = L.undistort_px(x, y, C2, C4)
    print(f"in ({ux:.2f},{uy:.2f})  3DE ({tx * W:9.3f},{(1 - ty) * H:9.3f})  ours ({float(mx):9.3f},{float(my):9.3f})")
