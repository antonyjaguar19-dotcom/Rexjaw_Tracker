"""Parameter adjustment window (Phase 7 UI).

Pick camera and lens parameters, give each a start, min, max and step count,
choose a search (brute force, adaptive, straight solve) and run it. Every trial
is a full solve on a copy of the project in a process pool on all cores; the
window stays live, shows progress, can cancel, and fills a results table and an
error-against-value chart. "Apply best" / "Apply selected" write the
parameter values AND that trial's solve as one undo step.

Hotkey: Shift+F6 opens the window (Solve > Parameter adjustment...).
"""
from __future__ import annotations

import dataclasses
import logging
import math
import threading

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QProgressBar, QPushButton, QSpinBox,
                               QSplitter, QTabBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from rexjaw.ui import theme
from rexjaw.core.adjust import params as P
from rexjaw.core.adjust.search import MODE_LABELS, MODES, AdjustSettings, ParamRange, Trial

log = logging.getLogger("rexjaw.adjust")

LIVE_ROWS = 100      # rows shown while a search runs
PARAM_COLS = ("On", "Parameter", "Current", "Start", "Min", "Max", "Steps")


class _Bridge(QObject):
    progress = Signal(int, int, object)     # done, total, best trial
    finished = Signal(object, object)       # result, error


class ErrorChart(QWidget):
    """Lowest error at each tried value of one parameter; best and the 5 % band highlighted."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(160)
        self.xs = np.zeros(0)
        self.es = np.zeros(0)
        self.lx = self.le = np.zeros(0)
        self.best: tuple[float, float] | None = None
        self.band: tuple[float, float] | None = None
        self.limit = math.nan
        self.title = ""

    def set_data(self, xs, es, best=None, band=None, limit=math.nan, title="", line=None) -> None:
        """Dots at (xs, es); a line through `line` = (x, e) (the grid trials)."""
        self.xs, self.es = np.asarray(xs, float), np.asarray(es, float)
        lx, le = line if line is not None else (xs, es)
        self.lx, self.le = np.asarray(lx, float), np.asarray(le, float)
        self.best, self.band, self.limit, self.title = best, band, limit, title
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(46, 10, -10, -24)
        theme.paint_well(p, self.rect(), "#242524")
        p.setPen(QPen(QColor("#555b61")))
        p.drawRect(r)
        p.setPen(QColor("#c8ccd0"))
        p.drawText(QRectF(self.rect()).adjusted(50, 0, 0, 0), Qt.AlignTop | Qt.AlignLeft, self.title)
        ok = np.isfinite(self.es)
        if ok.sum() == 0:
            p.drawText(r, Qt.AlignCenter, "No trials yet")
            return
        xs, es = self.xs[ok], self.es[ok]
        x0, x1 = float(xs.min()), float(xs.max())
        if x1 <= x0:
            x0, x1 = x0 - 1, x1 + 1
        e0, e1 = 0.0, float(np.percentile(es, 95)) * 1.1 or 1.0
        e1 = max(e1, float(es.min()) * 1.5, 1e-6)

        def pt(x, e):
            return QPointF(r.left() + (x - x0) / (x1 - x0) * r.width(),
                           r.bottom() - (min(e, e1) - e0) / (e1 - e0) * r.height())

        if self.band is not None:
            a, b = pt(self.band[0], 0).x(), pt(self.band[1], 0).x()
            p.fillRect(QRectF(a - 1, r.top(), max(2.0, b - a + 2), r.height()), QColor(76, 217, 100, 50))
        if math.isfinite(self.limit):
            p.setPen(QPen(QColor("#4cd964"), 1, Qt.DashLine))
            y = pt(x0, self.limit).y()
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QPen(QColor("#5ac8fa"), 1.5))
        lok = np.isfinite(self.le)
        line = [pt(x, e) for x, e in zip(self.lx[lok], self.le[lok])]
        for a, b in zip(line, line[1:]):
            p.drawLine(a, b)
        p.setBrush(QBrush(QColor("#5ac8fa")))
        for q in (pt(x, e) for x, e in zip(xs, es)):
            p.drawEllipse(q, 2.2, 2.2)
        if self.best is not None:
            q = pt(*self.best)
            p.setBrush(QBrush(QColor("#ffcc00")))
            p.setPen(QPen(QColor("#ffcc00"), 1))
            p.drawEllipse(q, 5, 5)
        p.setPen(QColor("#9b9c96"))
        f = QFont(p.font())
        f.setPointSizeF(max(6.0, f.pointSizeF() - 1))
        p.setFont(f)
        p.drawText(QRectF(r.left(), r.bottom() + 2, 120, 20), Qt.AlignLeft, f"{x0:.4g}")
        p.drawText(QRectF(r.right() - 120, r.bottom() + 2, 120, 20), Qt.AlignRight, f"{x1:.4g}")
        p.drawText(QRectF(0, r.top() - 6, 44, 16), Qt.AlignRight, f"{e1:.3g}")
        p.drawText(QRectF(0, r.bottom() - 10, 44, 16), Qt.AlignRight, "0 px")


class AdjustWindow(QWidget):
    def __init__(self, window):
        super().__init__(window, Qt.Window)
        self.setWindowTitle("Parameter Adjustment")
        self.resize(1000, 760)
        self.win = window
        self.session = window.session
        self.defs: list[P.ParamDef] = []
        self.result = None
        self.thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._dirty_results = False
        self.bridge = _Bridge()
        self.bridge.progress.connect(self._progress)
        self.bridge.finished.connect(self._finished)

        # Laid out as 3DE's window: the error graph on top, the parameters under
        # it, Advanced Options folded below, the buttons along the bottom.
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.cameras = QComboBox()
        self.cameras.addItems(["All cameras", "Active camera"])
        self.cameras.activated.connect(lambda _i: self.reload())
        self.b_reload = QPushButton("Reload values")
        self.b_reload.clicked.connect(self.reload)
        top.addWidget(QLabel("Parameters of"))
        top.addWidget(self.cameras)
        top.addWidget(self.b_reload)
        top.addStretch(1)

        # Lens / Camera tabs, and the two buttons most shots need
        self.tabs = QTabBar()
        for label in ("All", "Lens", "Camera"):
            self.tabs.addTab(label)
        self.tabs.currentChanged.connect(lambda _i: self._filter_tab())
        self.table = QTableWidget(0, len(PARAM_COLS))
        self.table.setHorizontalHeaderLabels(PARAM_COLS)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.itemChanged.connect(lambda _it: self._update_estimate())

        form = QFormLayout()
        row = QHBoxLayout()
        self.mode = QComboBox()
        for m in MODES:
            self.mode.addItem(MODE_LABELS[m], m)
        self.mode.currentIndexChanged.connect(lambda _i: self._update_estimate())
        self.rounds = QSpinBox()
        self.rounds.setRange(0, 10)
        self.rounds.setValue(2)
        self.rounds.setPrefix("fine rounds ")
        self.rounds.valueChanged.connect(lambda _v: self._update_estimate())
        self.polish = QCheckBox("Refine around the best")
        self.polish.setChecked(True)
        self.polish.setToolTip("After the grid, search locally around the best trial (not limited to the grid)")
        row.addWidget(self.mode)
        row.addWidget(self.rounds)
        row.addWidget(self.polish)
        form.addRow("Search", row)
        row = QHBoxLayout()
        self.refine = QCheckBox("Start each trial from the current solve")
        self.refine.setChecked(True)
        self.use_panel = QCheckBox("Use the Calc Settings")
        self.use_panel.setChecked(True)
        self.use_panel.setToolTip("Camera motion, frame range, robust loss, iterations... from the Solver panel")
        self.workers = QSpinBox()
        self.workers.setRange(0, 256)
        self.workers.setSpecialValueText("all cores")
        row.addWidget(self.refine)
        row.addWidget(self.use_panel)
        row.addWidget(QLabel("Processes"))
        row.addWidget(self.workers)
        form.addRow("Trials", row)

        self.b_brute = QPushButton("Brute Force All")
        self.b_brute.setToolTip("Try every value between Min and Max of the ticked parameters (the focal length "
                                "when none is ticked)")
        self.b_brute.clicked.connect(self.brute_force_all)
        self.b_adjust = QPushButton("Adaptive All")
        self.b_adjust.setToolTip("Start from the project's current values and let the solver fine-tune the ticked "
                                 "parameters. A search result counts only once you press Use Result.")
        self.b_adjust.clicked.connect(self.adjust)
        self.b_start = QPushButton("Adjust...")
        self.b_start.setObjectName("bigButton")
        self.b_start.setToolTip("Run the search set in Advanced Options on the ticked parameters")
        self.b_start.clicked.connect(self.start)
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_measure = QPushButton("Measure current error")
        self.b_measure.clicked.connect(self.measure)
        self.b_none = QPushButton("- All")
        self.b_none.setToolTip("Untick every parameter")
        self.b_none.clicked.connect(lambda: self.tick_all(False))
        self.b_every = QPushButton("+ All")
        self.b_every.setToolTip("Tick every parameter shown")
        self.b_every.clicked.connect(lambda: self.tick_all(True))
        self.estimate = QLabel("")
        self.bar = QProgressBar()
        self.status = QLabel("")
        self.status.setWordWrap(True)

        self.results = QTableWidget(0, 3)
        self.results.setHorizontalHeaderLabels(["#", "Stage", "Error (px)"])
        self.results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results.verticalHeader().hide()
        self.chart_param = QComboBox()
        self.chart_param.currentIndexChanged.connect(lambda _i: self._update_chart())
        self.chart = ErrorChart()
        self.uncertainty = QLabel("")
        self.uncertainty.setWordWrap(True)
        self.b_clear = QPushButton("Clear")
        self.b_clear.setToolTip("Forget the trials shown")
        self.b_clear.clicked.connect(self.clear_results)
        self.b_apply_best = QPushButton("Use Result")
        self.b_apply_best.clicked.connect(self.apply_best)
        self.b_apply_row = QPushButton("Use Selected Row")
        self.b_apply_row.clicked.connect(self.apply_selected)
        for b in (self.b_apply_best, self.b_apply_row):
            b.setEnabled(False)

        # ---- top: the graph (and the trials beside it)
        graph = QWidget()
        gl = QVBoxLayout(graph)
        gl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(self.chart_param)
        row.addStretch(1)
        gl.addLayout(row)
        gl.addWidget(self.chart, 1)
        row = QHBoxLayout()
        row.addWidget(self.uncertainty, 1)
        row.addWidget(self.b_clear)
        gl.addLayout(row)
        upper = QSplitter(Qt.Horizontal)
        upper.addWidget(graph)
        upper.addWidget(self.results)
        upper.setSizes([680, 320])
        # ---- the parameters
        params = QWidget()
        pl = QVBoxLayout(params)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addLayout(top)
        pl.addWidget(self.tabs)
        pl.addWidget(self.table, 1)
        split = QSplitter(Qt.Vertical)
        split.addWidget(upper)
        split.addWidget(params)
        split.setSizes([380, 300])
        lay.addWidget(split, 1)
        # ---- Advanced Options (folded, as in 3DE)
        from rexjaw.ui.fold import FoldSection

        adv = FoldSection("Advanced Options", open_=False)
        box = QWidget()
        box.setLayout(form)
        adv.row("", box)
        row = QHBoxLayout()
        row.addWidget(self.b_measure)
        row.addWidget(self.estimate, 1)
        holder = QWidget()
        holder.setLayout(row)
        adv.row("", holder)
        self.advanced = adv
        lay.addWidget(adv)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        # ---- the buttons along the bottom
        row = QHBoxLayout()
        for b in (self.b_brute, self.b_adjust, self.b_none, self.b_every):
            row.addWidget(b)
        row.addStretch(1)
        for b in (self.b_apply_row, self.b_apply_best, self.b_cancel, self.b_start):
            row.addWidget(b)
        lay.addLayout(row)

        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self._flush_results)
        self.reload()

    # ------------------------------------------------------------ parameters
    def camera_ids(self):
        if self.cameras.currentIndex() == 1 and self.win.active_camera() is not None:
            return [self.win.active_camera().id]
        return None

    def reload(self) -> None:
        """Rebuild the parameter list from the project (keeps ticks and ranges by key)."""
        old = {r.key: r for r in self.ranges(all_rows=True)} if self.table.rowCount() else {}
        self.defs = P.list_parameters(self.session.project, self.camera_ids())
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.defs))
        for i, d in enumerate(self.defs):
            prev = old.get(d.key)
            on = QTableWidgetItem()
            on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled if not d.animated else Qt.NoItemFlags)
            on.setCheckState(Qt.Checked if prev is not None and prev.enabled and not d.animated else Qt.Unchecked)
            self.table.setItem(i, 0, on)
            name = QTableWidgetItem(d.label + (f" ({d.unit})" if d.unit else ""))
            name.setFlags(Qt.ItemIsEnabled)
            if d.note:
                name.setToolTip(d.note)
                name.setForeground(QBrush(QColor("#ff9500" if d.animated else "#9b9c96")))
            self.table.setItem(i, 1, name)
            cur = QTableWidgetItem(f"{d.current:.6g}")
            cur.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, 2, cur)
            vals = (prev.start, prev.minimum, prev.maximum) if prev else (d.current, d.default_min, d.default_max)
            for c, v in zip((3, 4, 5), vals):
                sb = QDoubleSpinBox()
                sb.setRange(-1e9, 1e9)
                sb.setDecimals(6)
                sb.setButtonSymbols(QDoubleSpinBox.NoButtons)
                sb.setValue(float(v))
                sb.valueChanged.connect(lambda _v: self._update_estimate())
                self.table.setCellWidget(i, c, sb)
            st = QSpinBox()
            st.setRange(1, 10000)
            st.setValue(prev.steps if prev else 11)
            st.valueChanged.connect(lambda _v: self._update_estimate())
            self.table.setCellWidget(i, 6, st)
        self.table.blockSignals(False)
        self._filter_tab()
        self._update_estimate()

    def tick_all(self, on: bool) -> None:
        """3DE's + All / - All: tick (or untick) every parameter shown."""
        self.table.blockSignals(True)
        for i, d in enumerate(self.defs):
            it = self.table.item(i, 0)
            if it is not None and not d.animated and (not on or not self.table.isRowHidden(i)):
                it.setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.table.blockSignals(False)
        self._update_estimate()

    def clear_results(self) -> None:
        """Clear: forget the trials (nothing in the project changes)."""
        if self.running:
            return
        self.result = None
        self.results.setRowCount(0)
        self.chart_param.clear()
        self.chart.set_data([], [])
        self.uncertainty.setText("")
        for b in (self.b_apply_best, self.b_apply_row):
            b.setEnabled(False)

    def _filter_tab(self) -> None:
        kind = {1: "lens", 2: "camera"}.get(self.tabs.currentIndex())
        for i, d in enumerate(self.defs):
            node = self.session.project.try_find(d.node_id)
            self.table.setRowHidden(i, kind is not None and (node is None or node.KIND != kind))

    def _tick_default(self) -> None:
        """With nothing ticked, search the focal length of the first lens."""
        if self.ranges():
            return
        for d in self.defs:
            if d.field == "focal_mm" and not d.animated:
                self.set_param(d.key, True)
                return

    def brute_force_all(self) -> None:
        self._tick_default()
        self.mode.setCurrentIndex(self.mode.findData("brute"))
        self.start()

    def adjust(self) -> None:
        """Fine-tune from the project's current values. A finished search is not
        used until Use Result puts it in the project (as in 3DE)."""
        self._tick_default()
        self.reload()                       # current values as the project has them now
        for r in self.ranges():
            d = next((d for d in self.defs if d.key == r.key), None)
            if d is not None:
                self.set_param(r.key, True, start=d.current)
        self.mode.setCurrentIndex(self.mode.findData("straight"))
        self.start()

    def row_of(self, key: str) -> int:
        for i, d in enumerate(self.defs):
            if d.key == key:
                return i
        raise KeyError(key)

    def set_param(self, key: str, enabled: bool = True, start=None, minimum=None, maximum=None, steps=None):
        """Scripting / tests: edit one parameter row."""
        i = self.row_of(key)
        self.table.item(i, 0).setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        for c, v in zip((3, 4, 5), (start, minimum, maximum)):
            if v is not None:
                self.table.cellWidget(i, c).setValue(float(v))
        if steps is not None:
            self.table.cellWidget(i, 6).setValue(int(steps))
        self._update_estimate()

    def ranges(self, all_rows: bool = False) -> list[ParamRange]:
        out = []
        for i, d in enumerate(self.defs[:self.table.rowCount()]):
            it = self.table.item(i, 0)
            if it is None:
                continue
            on = it.checkState() == Qt.Checked
            if not (on or all_rows):
                continue
            w = [self.table.cellWidget(i, c) for c in (3, 4, 5, 6)]
            out.append(ParamRange(d.key, w[0].value(), w[1].value(), w[2].value(), w[3].value(), on))
        return out

    def settings(self) -> AdjustSettings:
        solve = {}
        ext = getattr(self.win, "extensions", {}).get("solve_panel")
        if self.use_panel.isChecked() and isinstance(ext, dict) and "panel" in ext:
            solve = dataclasses.asdict(ext["panel"].options())
            for k in ("refine", "frames"):
                solve.pop(k, None)
        cams = self.camera_ids()
        if cams:
            solve["cameras"] = cams
        return AdjustSettings(self.ranges(), mode=self.mode.currentData(), rounds=self.rounds.value(),
                              polish=self.polish.isChecked(), workers=self.workers.value(),
                              refine=self.refine.isChecked(), solve=solve)

    def _update_estimate(self) -> None:
        r = self.ranges()
        mode = self.mode.currentData()
        self.rounds.setEnabled(mode == "adaptive")
        self.polish.setEnabled(mode != "straight")
        if not r:
            self.estimate.setText("Tick at least one parameter")
            return
        if mode == "straight":
            n = 1
        else:
            from rexjaw.core.adjust.search import FINE_STEPS
            n = int(np.prod([max(1, p.steps) for p in r]))
            if mode == "adaptive":
                n += self.rounds.value() * FINE_STEPS ** len(r)
        self.estimate.setText(f"{n} trial{'s' if n != 1 else ''}" + (" + refinement" if mode != "straight"
                                                                      and self.polish.isChecked() else ""))

    # ------------------------------------------------------------------- run
    @property
    def running(self) -> bool:
        return self.thread is not None

    def start(self, wait: bool = False) -> None:
        if self.running:
            return
        try:
            from rexjaw.core.adjust.backend import load_solver
            load_solver()
        except Exception as exc:
            self.status.setText(str(exc))
            return
        st = self.settings()
        if not st.active():
            self.status.setText("Tick at least one parameter")
            return
        import pickle
        project = pickle.loads(pickle.dumps(self.session.project))   # snapshot: edits during the run are safe
        self._depth = self.session.undo_stack.depth
        self._stop.clear()
        self.result = None
        self._live = []
        for b in (self.b_start, self.b_brute, self.b_adjust):
            b.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.b_apply_best.setEnabled(False)
        self.b_apply_row.setEnabled(False)
        self.bar.setRange(0, 0)
        self.status.setText("Starting worker processes...")

        def run():
            from rexjaw.core.adjust.search import run_adjustment
            try:
                res = run_adjustment(project, st, progress=lambda d, n, t, b: (self._live.append(t),
                                                                               self.bridge.progress.emit(d, n, b)),
                                     cancel=self._stop.is_set)
                self.bridge.finished.emit(res, None)
            except Exception as exc:
                self.bridge.finished.emit(None, exc)

        self._settings = st
        self.thread = threading.Thread(target=run, name="parameter-adjustment", daemon=True)
        self.thread.start()
        self.timer.start()
        if wait:
            while self.running:
                self.thread.join(0.02)
                QApplication.processEvents()

    def cancel(self) -> None:
        if self.running:
            self._stop.set()
            self.status.setText("Cancelling...")

    def _progress(self, done: int, total: int, best) -> None:
        self.bar.setRange(0, max(total, done))
        self.bar.setValue(done)
        b = f", best {best.error:.4f} px" if best is not None else ""
        self.status.setText(f"{done} / {total} trials{b}")
        self._dirty_results = True

    def _flush_results(self) -> None:
        if self._dirty_results and self.running:
            from rexjaw.core.adjust.search import AdjustResult
            self._dirty_results = False
            self._show(AdjustResult(self._settings, list(self._live)), limit=LIVE_ROWS)

    def _finished(self, res, err) -> None:
        if self.thread is not None:
            self.thread.join()
        self.thread = None
        self.timer.stop()
        for b in (self.b_start, self.b_brute, self.b_adjust):
            b.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.bar.setRange(0, 1)
        self.bar.setValue(1 if res is not None and not res.cancelled else 0)
        if err is not None:
            self.status.setText(f"Adjustment failed: {err}")
            log.error("Parameter adjustment failed: %s", err)
            return
        self.result = res
        self._show(res)
        b = res.best
        failed = sum(not t.ok for t in res.trials)
        msg = (f"{'Cancelled' if res.cancelled else 'Done'}: {len(res.trials)} trials in {res.seconds:.1f} s"
               + (f", best {b.error:.4f} px" if b else ", no trial solved")
               + (f", {failed} failed" if failed else ""))
        if res.messages:
            msg += " - " + "; ".join(res.messages)
        if failed and not b:
            first = next(t for t in res.trials if not t.ok)
            msg += f" ({first.message})"
        self.status.setText(msg)
        log.info("Parameter adjustment: %s", msg)
        self.b_apply_best.setEnabled(b is not None)
        self.b_apply_row.setEnabled(b is not None)

    # --------------------------------------------------------------- results
    def _label(self, key: str) -> str:
        for d in self.defs:
            if d.key == key:
                return d.label
        return key

    def _show(self, res, limit: int = 0) -> None:
        """`limit`: only the best rows (while a search runs; the full list comes at the end)."""
        keys = res.keys
        self._rows: list[Trial] = res.ranked()[:limit or None]
        self.results.setColumnCount(3 + len(keys))
        self.results.setHorizontalHeaderLabels(["#", "Stage"] + [self._label(k) for k in keys] + ["Error (px)"])
        self.results.setRowCount(len(self._rows))
        best = res.best
        bold = QFont(self.results.font())
        bold.setBold(True)
        for r, t in enumerate(self._rows):
            vals = t.shown_values
            cells = [str(t.index + 1), t.stage] + [f"{vals.get(k, math.nan):.6g}" for k in keys] + \
                    [f"{t.error:.5f}" if t.ok else f"failed: {t.message}"]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if t is best:
                    it.setFont(bold)
                    it.setBackground(QBrush(QColor(255, 204, 0, 70)))
                self.results.setItem(r, c, it)
        self.results.resizeColumnsToContents()
        keep = self.chart_param.currentData()
        self.chart_param.blockSignals(True)
        self.chart_param.clear()
        for k in keys:
            self.chart_param.addItem(self._label(k), k)
        self.chart_param.setCurrentIndex(max(0, self.chart_param.findData(keep)))
        self.chart_param.blockSignals(False)
        self._chart_result = res
        self._update_chart()
        lines = []
        if best is not None:
            for k in keys:
                lo, hi = res.uncertainty(k)
                lines.append(f"{self._label(k)}: best {best.shown_values[k]:.6g}, "
                             f"within 5 % of the best error: {lo:.6g} to {hi:.6g}")
        self.uncertainty.setText("\n".join(lines))

    def _update_chart(self) -> None:
        res = getattr(self, "_chart_result", None)
        k = self.chart_param.currentData()
        if res is None or not k:
            self.chart.set_data([], [])
            return
        xs, es = res.series(k)
        b = res.best
        if b is None:
            self.chart.set_data(xs, es, title=self._label(k))
            return
        self.chart.set_data(xs, es, best=(b.shown_values[k], b.error), band=res.uncertainty(k),
                            limit=b.error * 1.05, title=f"{self._label(k)}: error against value",
                            line=res.series(k, grid_only=True))

    def selected_trial(self) -> Trial | None:
        rows = self.results.selectionModel().selectedRows() if self.results.selectionModel() else []
        if not rows:
            return None
        return self._rows[rows[0].row()]

    def apply_best(self) -> bool:
        return self.apply(self.result.best if self.result else None)

    def apply_selected(self) -> bool:
        t = self.selected_trial()
        if t is None:
            self.status.setText("Select a row in the results first")
            return False
        return self.apply(t)

    def apply(self, trial: Trial | None) -> bool:
        if trial is None or not trial.ok or self.result is None:
            return False
        s = self.session
        if s.undo_stack.depth != self._depth:
            log.warning("The project changed since the adjustment started; applying on top")
        try:
            cmds = self.result.commands(s.project, trial)
            s.batch(f"Apply parameter adjustment (trial {trial.index + 1})", cmds)
        except Exception as exc:
            self.status.setText(f"Could not apply: {exc}")
            log.error("Could not apply the adjustment: %s", exc)
            return False
        self._depth = s.undo_stack.depth
        vals = ", ".join(f"{self._label(k)} {v:.6g}" for k, v in trial.shown_values.items())
        self.status.setText(f"Applied trial {trial.index + 1}: {vals} ({trial.error:.4f} px)")
        self.reload()
        return True

    def measure(self) -> None:
        """Average error of the current values (no solve)."""
        try:
            from rexjaw.core.adjust.backend import load_solver, make_options
            mod = load_solver()
            st = self.settings()
            err = mod.evaluate_error(self.session.project, make_options(mod, **st.solve))
            self.status.setText(f"Current values: {err:.4f} px average")
        except Exception as exc:
            self.status.setText(f"Could not measure: {exc}")

    def closeEvent(self, ev) -> None:
        self.cancel()
        super().closeEvent(ev)


def _prewarm() -> None:
    try:
        from rexjaw.core.adjust import pool
        pool.prewarm()
    except Exception:
        log.exception("Could not start the adjustment workers early")


def install(window):
    holder: dict = {}

    def open_window():
        w = holder.get("window")
        if w is None:
            w = holder["window"] = AdjustWindow(window)
        else:
            w.reload()
        w.show()
        w.raise_()
        w.activateWindow()
        if QApplication.platformName() != "offscreen":   # start the workers now, so the first search starts at once
            threading.Thread(target=_prewarm, name="adjust-prewarm", daemon=True).start()
        return w

    window.solve_menu.addSeparator()
    window.solve_menu.addAction(window.reg.add("adjust.open", "Parameter &adjustment...", open_window,
                                               "Search camera and lens values for the lowest solve error",
                                               default="Shift+F6"))
    holder["open"] = open_window
    return holder
