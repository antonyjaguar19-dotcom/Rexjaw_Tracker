"""Open a 3DEqualizer scene and compare RexJaw's solve with 3DE's.

RexJaw > Import > 3DEqualizer Scene... opens the JSON written by the
"Export Scene for RexJaw" script inside 3DE (RexJaw > Import > Save 3DE Export
Script... writes that script). The import report shows whether RexJaw's maths
reproduces 3DE's own backprojections and lens samples.

Calc > Compare with 3DEqualizer... compares the solve now in the project with
the 3DE solve kept at import (run Calc first). Calc > Restore 3DEqualizer
Solve puts 3DE's cameras, object motion, points and lens back (undoable).
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QMessageBox, QPlainTextEdit, QPushButton,
                               QVBoxLayout)

from rexjaw.core.tde import compare, scene_import

log = logging.getLogger("rexjaw.tde")

_FILTER = "3DEqualizer scene for RexJaw (*.3de.json *.json);;All files (*)"


class ReportWindow(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.setWindowTitle("3DEqualizer comparison")
        self.resize(980, 640)
        lay = QVBoxLayout(self)
        self.text = QPlainTextEdit(readOnly=True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)
        self.text.setFont(mono)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        lay.addWidget(self.text, 1)
        row = QHBoxLayout()
        for label, fn in (("Compare Now", self.compare), ("Import Check", self.show_import),
                          ("Restore 3DE Solve", lambda: restore(self.w)), ("Save Report...", self.save)):
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        lay.addLayout(row)

    def set_lines(self, lines) -> None:
        self.text.setPlainText("\n".join(lines))

    def show_import(self, extra_notes=(), problems=()) -> None:
        ref = compare.reference(self.w.session.project)
        if not ref:
            self.set_lines(["No 3DEqualizer reference in this project. Use RexJaw > Import > 3DEqualizer Scene..."])
            return
        L = [f"3DE scene: {ref.get('source', '')}", ""]
        L += compare.import_lines(ref.get("checks", {}), list(extra_notes) or
                                  [f"{k}: {v}" for k, v in ref.get("conventions", {}).items()], problems)
        d3 = ref.get("deviation_3de") or {}
        if d3.get("mean") is not None:
            L.append("")
            L.append(f"3DE's own deviation of its solve: mean {d3['mean']:.4f}  max {d3['max']:.4f} px")
        L += ["", "Next: solve in RexJaw (Calc), then press Compare Now to see how the two solves differ."]
        self.set_lines(L)

    def compare(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            c = compare.compare_solve(self.w.session.project)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.set_lines([c.verdict, ""] + c.lines)
        log.info("3DE comparison: %s", c.verdict)

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save comparison report", "3de_comparison.txt",
                                              "Text (*.txt)")
        if path:
            Path(path).write_text(self.text.toPlainText(), encoding="utf-8")


def _window(window) -> ReportWindow:
    dlg = getattr(window, "_tde_report", None)
    if dlg is None:
        dlg = ReportWindow(window)
        window._tde_report = dlg
    return dlg


def open_scene(window, path: str | None = None) -> bool:
    if not window._confirm_discard():
        return False
    if not path:
        path, _ = QFileDialog.getOpenFileName(window, "Open 3DEqualizer scene", "", _FILTER)
        if not path:
            return False
    QGuiApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        res = scene_import.import_scene(path)
    except (OSError, ValueError, KeyError) as exc:
        QGuiApplication.restoreOverrideCursor()
        QMessageBox.critical(window, "Could not open 3DEqualizer scene", str(exc))
        log.error("3DE import failed: %s", exc)
        return False
    finally:
        if QGuiApplication.overrideCursor() is not None:
            QGuiApplication.restoreOverrideCursor()
    if getattr(window, "playback", None) is not None:
        window.playback.stop()
    window.session.adopt(res.project, None, dirty=True)
    for n in res.notes:
        log.info("3DE import: %s", n)
    for p in res.problems:
        log.warning("3DE import: %s", p)
    log.info("Opened 3DEqualizer scene %s", path)
    dlg = _window(window)
    dlg.show_import(res.notes, res.problems)
    dlg.show()
    dlg.raise_()
    return True


def save_script(window) -> None:
    path, _ = QFileDialog.getSaveFileName(window, "Save 3DE export script", "export_scene_for_rexjaw.py",
                                          "Python (*.py)")
    if not path:
        return
    scene_import.write_export_script(path)
    QMessageBox.information(
        window, "3DE export script",
        f"Saved {path}.\n\nIn 3DEqualizer, open the solved project and run this script (Python console, or "
        "copy it to your 3DE scripts folder: it shows up as 'Export Scene for RexJaw...'). Then open the "
        ".3de.json it writes with RexJaw > Import > 3DEqualizer Scene...")


def show_compare(window) -> None:
    dlg = _window(window)
    dlg.show()
    dlg.raise_()
    if compare.reference(window.session.project):
        dlg.compare()
    else:
        dlg.show_import()


def restore(window) -> None:
    ref = compare.reference(window.session.project)
    if not ref:
        QMessageBox.information(window, "Restore 3DEqualizer solve", "This project has no 3DEqualizer reference.")
        return
    window.session.batch("Restore 3DEqualizer solve", compare.restore_commands(window.session.project, ref))
    window.statusBar().showMessage("3DEqualizer solve restored", 4000)


def install(window):
    reg = window.reg
    m = window.import_menu
    m.addAction(reg.add("file.open_3de", "3DEqualizer Scene...", lambda: open_scene(window),
                        "Open a scene exported from 3DEqualizer with the RexJaw export script"))
    m.addAction(reg.add("file.save_3de_script", "Save 3DE Export Script...", lambda: save_script(window),
                        "Save the script to run inside 3DEqualizer that exports a scene for RexJaw"))
    s = window.solve_menu
    s.addSeparator()
    s.addAction(reg.add("calc.compare_3de", "Compare with 3DEqualizer...", lambda: show_compare(window),
                        "Compare the solve with the 3DEqualizer solve kept when the scene was opened"))
    s.addAction(reg.add("calc.restore_3de", "Restore 3DEqualizer Solve", lambda: restore(window),
                        "Put 3DEqualizer's cameras, object motion, points and lens back"))
    return {}
