r"""Check the undistorted-plate warp on the real GPU against the CPU maths.

    .venv\Scripts\python.exe tools\lens_check_warp_gl.py [out.png]

Draws a plate whose red/green encode the plate x/y through the viewport warp
of a known lens and compares the rendered colours with model.distort().
Needs a desktop session (not the offscreen Qt platform).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.lens import LensContext, get_model
    from rexjaw.core.lens.stmap import overscan_box, view_warp
    from rexjaw.ui.viewport import Viewport2D, set_default_gl_format

    set_default_gl_format()
    app = QApplication([])
    w, h = 512, 256
    ctx = LensContext(w, h, (36.0, 18.0), 1.0, focal_mm=24.0)
    m = get_model("radial_standard_deg4")
    p = {"Distortion - Degree 2": 0.12, "Quartic Distortion - Degree 4": 0.03, "U - Degree 2": 0.01}
    gx, gy = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    img = np.stack([gx, gy, np.zeros_like(gx), np.ones_like(gx)], -1).astype(np.float16)
    box = overscan_box(m, p, ctx)
    bw, bh = box[2] - box[0], box[3] - box[1]

    vp = Viewport2D()
    vp.resize(bw, bh)
    vp.show_display_window = False
    vp.set_plate_size(w, h)
    vp.xf.resize(bw, bh)
    vp.xf.zoom = 1.0
    vp.xf.cx, vp.xf.cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    vp.set_image(img, 1)
    vp.set_warp(view_warp(m, p, ctx, box, 2), box)
    vp.show()
    app.processEvents()
    shot = vp.grabFramebuffer()
    vp.close()
    if not vp._gl_ok:
        print("FAIL: viewport could not use OpenGL:", vp.message)
        return 1
    if len(sys.argv) > 1:
        shot.save(sys.argv[1])

    errs, black_ok = [], 0
    rng = np.random.default_rng(0)
    for _ in range(400):
        wx, wy = rng.uniform(2, bw - 2), rng.uniform(2, bh - 2)
        ix, iy = vp.xf.widget_to_image(int(wx) + 0.5, int(wy) + 0.5)
        src = m.distort(np.array([[ix, iy]]), p, ctx)[0]
        c = shot.pixelColor(int(wx), int(wy))
        inside = np.isfinite(src).all() and 1 < src[0] < w - 1 and 1 < src[1] < h - 1
        if inside:
            errs.append(max(abs(c.redF() * w - src[0]), abs(c.greenF() * h - src[1])))
        elif np.isfinite(src).all() and not (-1 < src[0] < w + 1 and -1 < src[1] < h + 1):
            black_ok += int(c.redF() < 0.02 and c.greenF() < 0.02)
    e = np.array(errs)
    # 8-bit framebuffer: one code value is w/255 = 2 px horizontally
    tol = 1.5 * w / 255
    print(f"GPU warp vs CPU: {len(e)} samples, max {e.max():.2f} px, mean {e.mean():.2f} px "
          f"(8-bit tolerance {tol:.2f} px); outside-plate black: {black_ok}")
    ok = e.max() < tol
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
