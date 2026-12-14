"""Dump every RexJaw menu to JSON for the 3DE parity audit.

    python tools/parity/dump_menus.py <project.rjt> <out.json>

Covers: the main menu bar; every pane header menu bar (Edit / View / Options /
Config ...) in each environment (F1-F6 and the others); the right-click menus of
the Object Browser (on a camera, a point group, a point, a lens, empty space),
the Point Browser, the Curve Editor channel list and the 3D views.

Each entry: {"text", "enabled", "checkable", "checked", "shortcut", "orange",
"items": [...]} for submenus; "---" for separators. Menus filled on
aboutToShow are filled first. Context menus are captured by replacing
QMenu.exec, so nothing is shown.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.getcwd())


def walk(menu, depth=0):
    try:
        menu.aboutToShow.emit()
    except Exception:
        pass
    out = []
    for a in menu.actions():
        if a.isSeparator():
            out.append("---")
            continue
        if not a.isVisible():
            continue
        e = {"text": a.text().replace("&&", "\0").replace("&", "").replace("\0", "&"), "enabled": a.isEnabled(),
             "orange": bool(a.property("orange"))}
        if a.isCheckable():
            e["checked"] = a.isChecked()
        sc = a.shortcut().toString()
        if sc:
            e["shortcut"] = sc
        print("  " * depth + e["text"], file=sys.stderr, flush=True) if os.environ.get("DUMP_TRACE") else None
        if a.menu() is not None and depth < 6:
            e["items"] = walk(a.menu(), depth + 1)
        out.append(e)
    while out and out[-1] == "---":
        out.pop()
    return out


def main():
    import faulthandler

    faulthandler.dump_traceback_later(90, repeat=True, file=sys.stderr)
    from PySide6.QtWidgets import QApplication, QMenu, QMenuBar

    app = QApplication([])
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(), Hotkeys())
    win.showMaximized()
    win.file_open(sys.argv[1])

    def pump(n=60):
        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    pump(100)
    data = {"main": {}, "panes": {}, "context": {}}
    for a in win.menuBar().actions():
        if a.menu() is not None:
            data["main"][a.text().replace("&", "")] = walk(a.menu())

    def owner_name(w):
        p = w
        while p is not None:
            t = getattr(p, "windowTitle", lambda: "")()
            if p.objectName().startswith("dock.") or t:
                return p.objectName() + (f" ({t})" if t else "")
            p = p.parentWidget()
        return "?"

    from rexjaw.ui.environments import BY_NAME

    envs = [e.aid for e in BY_NAME.values() if e.aid in win.reg.actions]
    for env in envs:
        try:
            win.reg.actions[env].trigger()
        except Exception as e:  # noqa: BLE001
            data["panes"][env] = {"error": str(e)}
            continue
        pump(80)
        panes = {}
        for bar in win.findChildren(QMenuBar):
            if bar is win.menuBar() or not bar.isVisible():
                continue
            name = owner_name(bar)
            menus = {}
            for a in bar.actions():
                if a.menu() is not None:
                    menus[a.text().replace("&", "")] = walk(a.menu())
                elif a.text():
                    menus[a.text().replace("&", "")] = "(action)"
            key = name
            k = 2
            while key in panes:
                key = f"{name} #{k}"
                k += 1
            panes[key] = menus
        data["panes"][env + " / " + str(getattr(win, "environment", ""))] = panes

    # ---- context menus: capture instead of showing
    captured = []
    from PySide6.QtCore import QTimer

    def grab_popup():
        m = QApplication.activePopupWidget()
        if isinstance(m, QMenu):
            captured.append(walk(m))
            m.close()
        else:
            QTimer.singleShot(50, grab_popup)

    def ctx_menu(label, fn):
        captured.clear()
        QTimer.singleShot(50, grab_popup)
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            data["context"][label] = {"error": repr(e)}
            return
        data["context"][label] = captured[-1] if captured else "(no menu)"

    win.reg.actions["env.tracking"].trigger()
    pump(60)
    p = win.session.project
    br = win.browser
    from PySide6.QtCore import QPoint

    picks = [("camera", p.cameras[0].id if p.cameras else None), ("point group", p.groups[0].id if p.groups else None),
             ("point", p.groups[0].points[0].id if p.groups and p.groups[0].points else None),
             ("lens", p.lenses[0].id if p.lenses else None), ("nothing selected", None)]
    for label, nid in picks:
        br.select([nid] if nid else [], _programmatic=False)
        pump(10)
        items = br.tree.selectedItems()
        pos = br.tree.visualItemRect(items[0]).center() if (nid and items) else QPoint(5, 5)
        ctx_menu("Object Browser: right-click on " + label, lambda pos=pos: br._context_menu(pos))

    from rexjaw.ui.extensions.track_panels import PointsPanel

    pp = win.findChildren(PointsPanel)
    if pp:
        ctx_menu("Point Browser: right-click", lambda: pp[0]._menu(QPoint(5, 5)))
    from rexjaw.ui.curves.graph_editor import GraphEditor

    ge = win.findChildren(GraphEditor)
    if ge:
        ctx_menu("Curve Editor: right-click on channel list", lambda: ge[0]._tree_menu(QPoint(5, 5)))
    for env in ("env.orientation", "env.lineup", "env.overview"):
        win.reg.actions[env].trigger()
        pump(60)
        from rexjaw.ui.view3d.context import get_context

        ctx = get_context(win)
        views = ctx.views.targets() if getattr(ctx, "views", None) is not None else []
        b = getattr(ctx, "menu_builder", None)
        if views and b is not None:
            def show3d(v=views[0]):
                m = b(v)
                if m is not None:
                    m.exec(v.mapToGlobal(v.rect().center()))
            ctx_menu(f"3D view right-click ({env})", show3d)
        else:
            data["context"][f"3D view right-click ({env})"] = "(no menu)"

    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print("OK", len(data["main"]), "main menus,", sum(len(v) for v in data["panes"].values() if isinstance(v, dict)),
          "pane bars,", len(data["context"]), "context menus")
    os._exit(0)


if __name__ == "__main__":
    main()
