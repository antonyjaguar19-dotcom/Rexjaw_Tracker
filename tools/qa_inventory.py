"""Dump every user-facing control of the app (offscreen) to JSON, for docs/QA_PLAN.md.

    python tools/qa_inventory.py [out.json]

Lists registered actions (id, text, hotkey, menu paths), every menu entry,
every dock with the labels of its interactive widgets, toolbars and layouts.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "qa"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_qa_"))     # not the artist's settings


def main(out: str) -> None:
    from PySide6.QtWidgets import QApplication, QToolBar

    from rexjaw.ui.viewport import set_default_gl_format

    set_default_gl_format()
    app = QApplication([])
    import qa_harness as H
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.show()
    H.settle(50)
    menus = H.walk_menus(win.menuBar())
    paths: dict[int, list[str]] = {}
    for p, a in menus:
        paths.setdefault(id(a), []).append(p)
    actions = [{"id": aid, "text": a.text().replace("&", ""), "key": a.shortcut().toString(),
                "checkable": a.isCheckable(), "menus": paths.get(id(a), []), "tip": a.toolTip()}
               for aid, a in sorted(win.reg.actions.items())]
    reg = {id(a) for a in win.reg.actions.values()}
    other = [p for p, a in menus if id(a) not in reg and not p.endswith("/")]
    docks = []
    for d in win.docks:
        root = getattr(d, "panel", None) or d.widget()
        ws = H.interactive_children(root) if root is not None else []
        docks.append({"name": d.objectName(), "title": d.windowTitle(),
                      "controls": sorted({f"{type(w).__name__}: {H.label_of(w)}" for w in ws})})
    tbs = [{"name": tb.objectName(), "controls": [H.label_of(w) for w in H.interactive_children(tb)]
            + [a.text() for a in tb.actions() if a.text()]} for tb in win.findChildren(QToolBar)]
    layouts = [win.layout_combo.itemText(i) for i in range(win.layout_combo.count())]
    data = {"actions": actions, "menu_entries_not_actions": other, "docks": docks, "toolbars": tbs,
            "layouts": layouts, "playback_bar": [H.label_of(w) for w in H.interactive_children(win.playback_bar)],
            "hotkey_conflicts": win.reg.hotkeys.conflicts(list(win.reg.actions))}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"{len(actions)} actions, {len(other)} other menu entries, {len(docks)} docks -> {out}")
    win.session.undo_stack.set_clean()
    win.close()
    app.quit()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "qa" / "inventory.json"))
