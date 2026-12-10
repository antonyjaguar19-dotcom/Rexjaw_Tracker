"""Calc window: opens with every solve, shows progress, then the result with
"Use Result" and "Discard", or the reason it failed.

As in 3DE the finished solve is held, not applied: the project changes only
when you press Use Result (one undo step); Discard, or closing the window,
drops it. Then the Curve Editor shows the deviation of the solved points.
With "Use the result at once" ticked in Calc Settings (and for scripts), the
result is already applied when it shows here, and Discard undoes that step.
"""
from __future__ import annotations

import textwrap

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout

from rexjaw.ui import theme


HEAD = f"font-size: 13pt; font-weight: 600; background: {theme.BASE}; padding: 6px 8px;"


class CalcWindow(QDialog):
    def __init__(self, window, panel):
        super().__init__(window)
        self.setWindowTitle("Calc")
        self.setModal(False)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.resize(520, 380)
        self.win, self.panel = window, panel
        self._mark = None            # undo step this solve made
        lay = QVBoxLayout(self)
        self.head = QLabel("")
        self.head.setWordWrap(True)
        self.head.setStyleSheet(HEAD + f"color: {theme.TEXT};")
        self.step = QLabel("")
        self.step.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        for w in (self.head, self.step, self.bar):
            lay.addWidget(w)
        lay.addWidget(self.text, 1)
        row = QHBoxLayout()
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.clicked.connect(panel.cancel)
        self.b_discard = QPushButton("Discard")
        self.b_discard.clicked.connect(self.discard)
        self.b_use = QPushButton("Use Result")
        self.b_use.clicked.connect(self.use)
        row.addWidget(self.b_cancel)
        row.addStretch(1)
        row.addWidget(self.b_discard)
        row.addWidget(self.b_use)
        lay.addLayout(row)
        panel.solve_started.connect(self.started)
        panel.solve_progress.connect(self.progress)
        panel.solve_done.connect(self.done_ok)
        panel.solve_failed.connect(self.failed)

    def _buttons(self, running: bool, has_result: bool) -> None:
        self.b_cancel.setVisible(running)
        self.b_discard.setVisible(has_result)
        self.b_use.setVisible(not running)
        self.b_use.setText("Use Result" if has_result else "Close")

    def started(self) -> None:
        self._mark = None
        self.head.setText("Calculating...")
        self.head.setStyleSheet(HEAD + f"color: {theme.TEXT};")
        self.step.setText("")
        self.text.clear()
        self.bar.setValue(0)
        self._buttons(True, False)
        if self.win.isVisible():
            self.show()

    def progress(self, frac: float, text: str) -> None:
        self.bar.setValue(int(1000 * max(0.0, min(1.0, frac))))
        self.step.setText(text)

    def done_ok(self, res) -> None:
        from rexjaw.ui.extensions.solve_panel import format_report

        rep = res.report
        stack = self.win.session.undo_stack
        held = self.panel.pending is res
        self._mark = None if held else (stack.depth, stack.undo_label)
        self.bar.setValue(1000)
        bad = bool(rep.warnings)
        self.head.setText(f"Average deviation {rep.average_px:.3f} px")
        self.head.setStyleSheet(HEAD + f"color: {theme.KEY if bad else theme.GOOD};")
        focal = ", ".join(f"{k}: {v:.2f} mm" for k, v in rep.focal_mm.items())
        self.step.setText(f"{rep.frames_solved} frames solved" + (f"   Focal {focal}" if focal else "")
                          + ("   Check the warnings below before you use this." if bad else "")
                          + ("   Not applied yet." if held else ""))
        self.text.setPlainText(format_report(rep, self.win.session.project))
        self._buttons(False, True)
        if not held:
            show_deviation(self.win)

    def use(self) -> None:
        """Apply the held result (one undo step); with an applied one, just close."""
        if self.panel.pending is not None:
            if not self.panel.use_result():
                return
            stack = self.win.session.undo_stack
            self._mark = (stack.depth, stack.undo_label)
            show_deviation(self.win)
        self.accept()

    def reject(self) -> None:
        """Closing the window without Use Result drops a held result."""
        if self.panel.pending is not None and not self.panel.running:
            self.panel.discard_result()
            self.win.statusBar().showMessage("Calc result discarded: the project is unchanged", 5000)
        super().reject()

    def failed(self, text: str) -> None:
        self.bar.setValue(0)
        self.head.setText("Not solved")
        self.head.setStyleSheet(HEAD + f"color: {theme.BAD};")
        self.step.setText("")
        self.text.setPlainText("\n".join(textwrap.wrap(text, 90)))
        self._buttons(False, False)

    def discard(self) -> None:
        """Drop a held result; an applied one is undone, but only while it is
        still the last change."""
        if self.panel.pending is not None:
            self.panel.discard_result()
            super().reject()
            return
        stack = self.win.session.undo_stack
        if self._mark is not None and (stack.depth, stack.undo_label) == self._mark:
            self.win.session.undo()
        else:
            self.win.statusBar().showMessage("The project changed since the solve: use Edit > Undo instead", 6000)
        super().reject()


def show_deviation(window) -> None:
    """The Deviation Browser shows the new solve's deviation, all in view."""
    ctl = getattr(window, "curves", None)
    if ctl is None or getattr(ctl, "deviation", None) is None:
        return
    ctl.deviation.refresh()
    ctl.deviation.view_all()


def install(window):
    ext = window.extensions.get("solve_panel")
    if not ext:
        return None
    w = CalcWindow(window, ext["panel"])
    window.calc_window = w
    return w
