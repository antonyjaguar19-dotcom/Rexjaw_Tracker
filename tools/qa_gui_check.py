"""Screenshot check on the real desktop platform (not offscreen).

    python tools/qa_gui_check.py [project.rjt] [--out docs/qa_screens] [--size 1920x1080]

Opens the main window (Qt.WA_DontShowOnScreen, so nothing flashes up, but
the real platform plugin, fonts and OpenGL are used), loads a synthetic
shot, and saves a screenshot of every built-in layout and of every panel,
then exits on its own. Default project: the solved e2e project of the
handheld shot (build/qa/e2e/handheld_blur/shot.rjt); without it, a project
is made from build/qa/shots/nodal_pan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_qa_"))     # not the artist's settings


def _project(path: str | None) -> Path:
    if path:
        return Path(path)
    for shot in ("handheld_blur", "two_camera", "distortion"):
        p = ROOT / "build" / "qa" / "e2e" / shot / "shot.rjt"
        if p.exists():
            return p
    from rexjaw.api import Session

    first = sorted((ROOT / "build" / "qa" / "shots" / "nodal_pan" / "main" / "exr").glob("*.exr"))[0]
    s = Session()
    cam = s.add_camera(lens_id=s.add_lens(focal_mm=35).id)
    s.set_footage(cam.id, str(first))
    out = ROOT / "build" / "qa" / "gui_check" / "shot.rjt"
    return s.save(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project", nargs="?")
    ap.add_argument("--out", default=str(ROOT / "docs" / "qa_screens"))
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--hidden", action="store_true",
                    help="Qt.WA_DontShowOnScreen (note: QOpenGLWidget.grab() then drops the viewport's QPainter "
                         "overlays, so markers and labels are missing from the shots)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, H = (int(v) for v in a.size.lower().split("x"))

    from PySide6.QtCore import QCoreApplication, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QTabBar

    from rexjaw.ui.viewport import set_default_gl_format

    set_default_gl_format()
    app = QApplication(sys.argv[:1])
    from rexjaw.ui import theme

    theme.apply(app)
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    proj = _project(a.project)
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    if a.hidden:
        win.setAttribute(Qt.WA_DontShowOnScreen, True)
    else:
        # screen grabs must not pick up other windows in front of the app
        win.setWindowFlag(Qt.WindowStaysOnTopHint, True)
    win.resize(W, H)
    win.show()
    win.move(0, 0)

    def shot(widget, path):
        """Screen capture when visible (includes GL + overlays), else a widget grab."""
        if a.hidden:
            return widget.grab().save(str(path))
        widget.window().raise_()
        settle(150)
        g = widget.mapToGlobal(widget.rect().topLeft())
        scr = widget.screen()
        geo = scr.geometry()
        return scr.grabWindow(0, g.x() - geo.x(), g.y() - geo.y(), widget.width(), widget.height()).save(str(path))
    # A watchdog: the check must never hang the desktop session.
    QTimer.singleShot(240_000, lambda: (print("watchdog: quitting"), app.exit(3)))

    def settle(ms=150):
        QCoreApplication.processEvents()
        QTest.qWait(ms)
        QCoreApplication.processEvents()

    settle(300)
    win.file_open(str(proj))
    p = win.session.project
    if p.cameras:
        win.set_active_camera(p.cameras[0].id)
        win.playback.seek((p.cameras[0].first_frame + p.cameras[0].last_frame) // 2)
    if p.groups and p.groups[0].points:
        win.browser.select([q.id for q in p.groups[0].points[:3]])
    settle(800)
    notes = {"project": str(proj), "platform": app.platformName(), "screen": app.primaryScreen().size().toTuple(),
             "window": [win.width(), win.height()], "layouts": {}, "panels": {}}

    def tab_report():
        """Tab bars of tabbed docks: visible text vs full title (truncation, duplicates)."""
        rep = []
        for tb in win.findChildren(QTabBar):
            if not tb.isVisible() or tb.count() == 0:
                continue
            tabs = []
            for i in range(tb.count()):
                full = tb.tabText(i)
                need = tb.fontMetrics().horizontalAdvance(full) + 16
                tabs.append({"text": full, "width": tb.tabRect(i).width(), "needs": need,
                             "truncated": tb.tabRect(i).width() < need})
            g = tb.mapTo(win, tb.rect().topLeft())
            rep.append({"at": [g.x(), g.y()], "size": [tb.width(), tb.height()], "tabs": tabs,
                        "elide": str(tb.elideMode()).split(".")[-1]})
        return rep

    for name in [win.layout_combo.itemText(i) for i in range(win.layout_combo.count())]:
        win.apply_layout(name)
        settle(700)
        path = out / f"layout_{name.lower()}.png"
        shot(win, path)
        docks = {d.objectName(): {"visible": d.isVisible(), "w": d.width(), "h": d.height(),
                                  "floating": d.isFloating()} for d in win.docks}
        notes["layouts"][name] = {"file": path.name, "tabbars": tab_report(), "docks": docks}
        print("saved", path, flush=True)

    win.apply_layout("Solving")
    settle(300)
    for d in win.docks:
        d.show()
        d.raise_()
        settle(250)
        root = d
        path = out / f"panel_{d.objectName().replace('dock.', '')}.png"
        shot(root, path)
        notes["panels"][d.objectName()] = {"file": path.name, "title": d.windowTitle(), "w": d.width(),
                                           "h": d.height(), "min_hint": list(d.minimumSizeHint().toTuple())}
    (out / "notes.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    print(f"{len(notes['layouts'])} layouts, {len(notes['panels'])} panels -> {out}", flush=True)
    win.session.undo_stack.set_clean()
    win.close()
    settle(100)
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
