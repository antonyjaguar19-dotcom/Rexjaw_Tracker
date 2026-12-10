"""Dump every panel control (buttons, ticks, value boxes, lists) with its label and
tooltip, for the user manual. Offscreen; writes JSON.

    python tools/manual/controls.py build/manual/controls.json
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _label_for(w):
    """Text of a QFormLayout label or a QLabel buddy next to the widget."""
    from PySide6.QtWidgets import QFormLayout, QLabel

    p = w.parentWidget()
    while p is not None:
        lay = p.layout()
        if lay is not None:
            for fl in [lay] + p.findChildren(QFormLayout):
                if isinstance(fl, QFormLayout):
                    lab = fl.labelForField(w)
                    if isinstance(lab, QLabel):
                        return lab.text()
            break
        p = p.parentWidget()
    return ""


def main(out: str) -> None:
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp()
    from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
                                   QGroupBox, QLineEdit, QRadioButton, QSlider)

    app = QApplication([])
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.show()
    app.processEvents()
    res = []
    for d in win.docks:
        root = d.widget()
        items, seen = [], set()
        for w in root.findChildren(object):
            if not hasattr(w, "isVisibleTo") or id(w) in seen:
                continue
            kind = None
            if isinstance(w, QCheckBox) or isinstance(w, QRadioButton):
                kind = "tick"
            elif isinstance(w, QAbstractButton):
                kind = "button"
            elif isinstance(w, QComboBox):
                kind = "choice"
            elif isinstance(w, QAbstractSpinBox):
                kind = "value"
            elif isinstance(w, QLineEdit) and not isinstance(w.parentWidget(), (QComboBox, QAbstractSpinBox)):
                kind = "text"
            elif isinstance(w, QSlider):
                kind = "slider"
            if kind is None:
                continue
            seen.add(id(w))
            text = w.text() if kind in ("tick", "button") else ""
            if kind == "value":
                text = (w.prefix() if hasattr(w, "prefix") else "").strip()
            if kind == "text":
                text = w.placeholderText()
            if kind == "button" and not text:
                text = w.toolTip()
            group = ""
            p = w.parentWidget()
            while p is not None and p is not root:
                if isinstance(p, QGroupBox):
                    group = p.title()
                    break
                p = p.parentWidget()
            items.append({"kind": kind, "text": text.replace("&", ""), "label": _label_for(w).replace("&", ""),
                          "tip": w.toolTip(), "group": group,
                          "choices": [w.itemText(i) for i in range(min(w.count(), 12))] if kind == "choice" else []})
        res.append({"name": d.objectName(), "title": d.windowTitle(), "controls": items})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{len(res)} panels, {sum(len(r['controls']) for r in res)} controls -> {out}")
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "manual" / "controls.json"))
