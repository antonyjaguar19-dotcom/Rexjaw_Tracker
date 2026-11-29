"""Render the 2D viewport on the real GPU and compare it with the CPU colour path.

    .venv\\Scripts\\python.exe tools\\check_viewport_gl.py [out.png]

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

    from rexjaw.core.color import ColorManager
    from rexjaw.ui.viewport import Viewport2D, set_default_gl_format

    set_default_gl_format()
    app = QApplication([])
    cm = ColorManager()
    disp = cm.default_display()
    view = cm.default_view(disp)
    lut = cm.display_lut(cm.default_input("x.exr"), disp, view)

    # 8x4 patches of known linear values, 64 px each
    vals = np.linspace(0.0, 2.0, 32, dtype=np.float32)
    img = np.zeros((4 * 64, 8 * 64, 4), np.float16)
    for i, v in enumerate(vals):
        r, c = divmod(i, 8)
        img[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = (v, v * 0.5, v * 0.25, 1.0)

    vp = Viewport2D()
    vp.resize(512, 256)
    vp.show_display_window = False
    vp.set_plate_size(512, 256)
    vp.xf.resize(512, 256)
    vp.xf.zoom, vp.xf.cx, vp.xf.cy = 1.0, 256.0, 128.0
    vp.set_lut(lut)
    vp.set_image(img, 1)
    vp.show()
    app.processEvents()
    shot = vp.grabFramebuffer()
    vp.close()
    if not vp._gl_ok:
        print("FAIL: viewport could not use OpenGL:", vp.message)
        return 1

    if len(sys.argv) > 1:
        shot.save(sys.argv[1])
    errs = []
    for i, v in enumerate(vals):
        r, c = divmod(i, 8)
        px = shot.pixelColor(c * 64 + 32, r * 64 + 32)
        gpu = np.array([px.redF(), px.greenF(), px.blueF()])
        cpu = lut.apply(np.array([[v, v * 0.5, v * 0.25]], np.float32))[0]
        errs.append(np.abs(gpu - np.clip(cpu, 0, 1)).max())
    worst = max(errs) * 255
    print(f"GPU vs CPU colour, 32 patches: worst difference {worst:.2f} / 255")
    ok = worst <= 2.0
    print("CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
