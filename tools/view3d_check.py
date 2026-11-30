"""Phase 9 GPU check: 3D panes, split switching and geometry over the plate on the real GPU.

    .venv\\Scripts\\python.exe tools\\view3d_check.py [out_dir]

Needs a desktop session (not the offscreen Qt platform). Checks:
1. Every pane type renders (3D widgets get GL 3.3 and draw something).
2. A shaded cube in the through-camera pane lands where the maths projects it.
3. The primary 2D viewport still draws its plate after moving between panes.
4. Geometry over the plate (2D overlay, GL path) draws at the projected corner.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _px(img, x, y):
    c = img.pixelColor(int(x), int(y))
    return np.array([c.redF(), c.greenF(), c.blueF()])


def main() -> int:
    import os

    os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_v3d_"))
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.geometry import xform
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.viewport import set_default_gl_format

    sys.path.insert(0, str(ROOT / "tests"))
    from phase9_util import solved_shot

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    set_default_gl_format()
    app = QApplication([])
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s, _truth, cam, pts = solved_shot()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(win.session.project.cameras[0].id)
    cam = win.active_camera()
    mesh = win.session.add_mesh("primitive:cube", display="shaded", translate=(0.0, 30.0, -450.0),
                                color="#ff2020")
    win.resize(1400, 900)
    win.show()
    # a flat grey plate so the 2D view has something to draw
    plate = np.full((1080, 1920, 4), 0.18, np.float16)
    plate[..., 3] = 1
    win.playback.set_range(1, 20)
    win.playback.seek(5)
    win.viewport.set_plate_size(1920, 1080)
    win.viewport.set_image(plate, 5)   # after the seek: no footage would clear it
    area = win.view_area
    fails = []
    area.set_layout("quad")
    kinds = ["2d", "perspective", "top", "camera"]
    for i, k in enumerate(kinds):
        area.set_pane_type(i, k)
    app.processEvents()
    for i, k in enumerate(kinds):
        w = area.content(i)
        img = w.grabFramebuffer()
        if out:
            img.save(str(out / f"pane_{i}_{k}.png"))
        if k != "2d":
            if not w._gl_ok:
                fails.append(f"{k}: no GL ({w.message})")
                continue
            arr = np.array([[_px(img, x, y) for x in range(0, img.width(), 16)]
                            for y in range(0, img.height(), 16)])
            if arr.std() < 0.01:
                fails.append(f"{k}: nothing drawn")
    # through-camera: cube centre pixel should be red
    tc = area.content(3)
    tc.sync_camera()
    view = xform.camera_view(win.session.project, cam, 5)
    centre = np.array(mesh.translate)
    s_xy, _ok = tc.vc.to_screen(centre[None])
    img = tc.grabFramebuffer()
    dpr = img.width() / max(1, tc.width())
    col = _px(img, s_xy[0, 0] * dpr, s_xy[0, 1] * dpr)
    print(f"through-camera cube centre colour {np.round(col, 3)} at {np.round(s_xy[0], 1)}")
    if not (col[0] > 0.3 and col[0] > 2 * col[1]):
        fails.append("through-camera: cube not where projected")
    x0, y0, x1, y1 = tc.vc.plate_rect()
    bg = _px(img, (x0 + 20) * dpr, (y1 - 20) * dpr)
    print(f"through-camera plate colour {np.round(bg, 3)}")
    if bg.max() < 0.2:
        fails.append("through-camera: plate not drawn behind the geometry")
    # primary viewport after moving it around
    for k in ("perspective", "2d", "front", "2d"):
        area.set_pane_type(0, k)
        app.processEvents()
    area.set_layout("single")
    app.processEvents()
    img = win.viewport.grabFramebuffer()
    vx, vy = win.viewport.xf.image_to_widget(300, 800)
    dpr = img.width() / max(1, win.viewport.width())
    c = _px(img, vx * dpr, vy * dpr)
    print(f"2D viewport plate centre after moving panes: {np.round(c, 3)}")
    if not win.viewport._gl_ok or c.max() < 0.05:
        fails.append("2D viewport lost its plate after pane moves")
    # geometry over the plate (2D overlay)
    ov = getattr(win.view3d, "plate_overlay", None)
    if ov is not None:
        win.view3d.set(overlay_mode="shaded", compare="off")
        app.processEvents()
        img = win.viewport.grabFramebuffer()
        if out:
            img.save(str(out / "plate_overlay.png"))
        uv, _f = view.project(centre[None])
        wx, wy = win.viewport.xf.image_to_widget(*win.viewport.plate_to_view(uv)[0])
        dpr = img.width() / max(1, win.viewport.width())
        col = _px(img, wx * dpr, wy * dpr)
        print(f"plate overlay cube centre colour {np.round(col, 3)}")
        if not (col[0] > 0.3 and col[0] > 2 * col[1]):
            fails.append("plate overlay: cube not where projected")
        # difference compare against the same frame: black where the geometry is
        grad = np.zeros((1080, 1920, 4), np.float16)
        grad[..., 0] = np.linspace(0.05, 1.0, 1920)[None, :]
        grad[..., 1] = np.linspace(0.05, 1.0, 1080)[:, None]
        grad[..., 3] = 1
        win.viewport.set_image(grad, 5)
        win.view3d.set(overlay_mode="shaded", compare="difference", ref_frame=0)
        app.processEvents()
        img = win.viewport.grabFramebuffer()
        dcol = _px(img, wx * dpr, wy * dpr)
        print(f"difference compare at the cube centre {np.round(dcol, 3)} (want black)")
        if dcol.max() > 0.05:
            fails.append("difference compare is not black for a perfect match")
        win.view3d.set(overlay_mode="projected", compare="off")
        app.processEvents()
        img = win.viewport.grabFramebuffer()
        pcol = _px(img, wx * dpr, wy * dpr)
        bare = win.viewport
        win.view3d.set(overlay_mode="off")
        app.processEvents()
        img2 = bare.grabFramebuffer()
        qcol = _px(img2, wx * dpr, wy * dpr)
        print(f"projected plate on the cube {np.round(pcol, 3)} vs plate {np.round(qcol, 3)}")
        if np.abs(pcol - qcol).max() > 0.03:
            fails.append("projected plate does not match the plate under it")
        if out:
            img.save(str(out / "plate_projected.png"))
        # 3D pane: plate projected onto the cube from the solved camera
        area.set_layout("side")
        area.set_pane_type(1, "perspective")
        win.view3d.set(project_plate=True)
        app.processEvents()
        v3 = area.content(1)
        v3.frame_all()
        app.processEvents()
        img = v3.grabFramebuffer()
        if out:
            img.save(str(out / "pane_projected.png"))
        sc, _ok = v3.vc.to_screen(centre[None])
        dpr3 = img.width() / max(1, v3.width())
        c3 = _px(img, sc[0, 0] * dpr3, sc[0, 1] * dpr3)
        print(f"3D pane projected cube colour {np.round(c3, 3)}")
        if c3[0] > 0.9 and c3[1] < 0.2:
            fails.append("3D pane: plate not projected onto the cube")
    win.session.undo_stack.set_clean()
    win.close()
    for f in fails:
        print("FAIL:", f)
    print("CHECK:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
