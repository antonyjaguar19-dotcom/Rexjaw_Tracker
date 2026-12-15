"""Screenshots for the user manual, on the real desktop platform (GPU, real fonts).

    python tools/manual/screens.py SOLVED_PROJECT.rjt PLATE_FIRST_FRAME --out build/manual/screens

Saves: the empty app, a new project with footage only, every built-in layout of the
solved project, every panel, and the export, render, preferences, hotkey and
parameter-adjustment windows. The main window is kept on top while it runs, so
other windows do not end up in the shots; it closes on its own.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("plate")
    ap.add_argument("--out", default=str(ROOT / "build" / "manual" / "screens"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp()

    from PySide6.QtCore import QCoreApplication, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui.viewport import set_default_gl_format

    set_default_gl_format()
    app = QApplication(sys.argv[:1])
    from rexjaw.ui import theme

    theme.apply(app)
    from rexjaw.api import Session
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QTimer.singleShot(300_000, lambda: (print("watchdog: quitting"), os._exit(3)))

    def settle(ms=200):
        QCoreApplication.processEvents()
        QTest.qWait(ms)
        QCoreApplication.processEvents()

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.setWindowFlag(Qt.WindowStaysOnTopHint, True)
    win.resize(1920, 1080)
    win.show()
    win.move(0, 0)

    def grab(widget, name):
        widget.window().raise_()
        settle(250)
        g = widget.mapToGlobal(widget.rect().topLeft())
        scr = widget.screen()
        geo = scr.geometry()
        path = out / f"{name}.png"
        scr.grabWindow(0, g.x() - geo.x(), g.y() - geo.y(), widget.width(), widget.height()).save(str(path))
        print("saved", path.name, flush=True)

    settle(600)
    win.apply_layout("Tracking")
    settle(500)
    grab(win, "wf_00_start")

    # a new project with footage only
    s = Session()
    cam = s.add_camera(lens_id=s.add_lens(focal_mm=32).id)
    s.set_footage(cam.id, a.plate)
    fresh = s.save(Path(tempfile.mkdtemp()) / "new_shot.rjt")
    win.file_open(str(fresh))
    settle(1500)
    win.apply_layout("Tracking")
    settle(800)
    grab(win, "wf_01_footage")

    win.file_open(a.project)
    p = win.session.project
    win.set_active_camera(p.cameras[0].id)
    win.playback.seek((p.cameras[0].first_frame + p.cameras[0].last_frame) // 2)
    settle(1500)
    if p.groups and p.groups[0].points:
        win.browser.select([q.id for q in p.groups[0].points[:3]])
    settle(600)
    for name in ("Tracking", "Solving", "Lineup"):
        win.apply_layout(name)
        settle(900)
        grab(win, f"layout_{name.lower()}")

    # the 3D view (main view toggled to 3D, everything framed)
    win.apply_layout("Lineup")
    settle(500)
    win.reg["view3d.toggle"].trigger()
    settle(600)
    win.reg["view3d.frame_all"].trigger()
    settle(900)
    grab(win, "wf_3d")
    win.reg["view3d.toggle"].trigger()
    settle(400)

    win.apply_layout("Solving")
    settle(300)
    for d in win.docks:
        d.show()
        d.raise_()
        settle(300)
        grab(d, f"panel_{d.objectName().replace('dock.', '')}")
    win.apply_layout("Tracking")
    settle(500)

    from rexjaw.ui.dialogs import HotkeyEditor, PreferencesDialog
    from rexjaw.ui.extensions import pipeline_export, pipeline_render

    for name, make in (("dlg_export", lambda: pipeline_export.open_dialog(win, "maya")),
                       ("dlg_render", lambda: pipeline_render.open_dialog(win, "ud")),
                       ("dlg_preferences", lambda: PreferencesDialog(win.prefs, win)),
                       ("dlg_hotkeys", lambda: HotkeyEditor(win.reg, win))):
        dlg = make()
        dlg.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        dlg.show()
        dlg.move(200, 100)
        settle(700)
        grab(dlg, name)
        dlg.close()
        settle(200)
    try:
        win.reg["adjust.open"].trigger()
        settle(800)
        aw = win.extensions.get("adjust", {}).get("window") if isinstance(win.extensions.get("adjust"), dict) else None
        if aw is None:
            from rexjaw.ui.extensions.adjust_window import AdjustWindow
            from rexjaw.ui.qt_safe import top_level_widgets
            aw = next((w for w in top_level_widgets() if isinstance(w, AdjustWindow) and w.isVisible()), None)
        if aw is not None:
            aw.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            aw.show()
            aw.move(150, 80)
            settle(600)
            grab(aw, "dlg_adjust")
            aw.close()
    except Exception as exc:  # the manual can live without this one
        print("adjust window:", exc, flush=True)
    win.session.undo_stack.set_clean()
    win.close()
    settle(100)
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
