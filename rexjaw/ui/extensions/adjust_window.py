"""Parameter adjustment window (3DE parity + RexJaw extensions).

Shows only parameters toggled to "Adjust" in the Attribute Editor (or added via
the Adjustment menu scripts), synchronized both ways. Each parameter row has
its own Method (Brute Force / Adaptive) and Range menu + bounds/steps fields.

While running, ``Adjust...`` switches to ``Stop`` and all other RexJaw windows
are disabled; finishing with a valid result prompts whether to apply it ("Use
Result" stays available if declined). Samples appear in a 3D multi-parameter
browser where Alt + Left-click applies a sample directly to the project.

RexJaw-only options (camera filter, 2D chart, results table, refinement/pool
settings) are placed at the bottom under ``RexJaw Extras``.

Hotkey: Shift+F6 (and Alt+6) opens the window.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
import threading
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.adjust import params as P
from rexjaw.core.adjust.search import MODE_LABELS, MODES, AdjustSettings, ParamRange, Trial
from rexjaw.ui import theme
from rexjaw.ui.fields import wheel_scrolls
from rexjaw.ui.qt_safe import top_level_widgets

log = logging.getLogger("rexjaw.adjust")

LIVE_ROWS = 100
LIVE_TRIALS = 5000            # samples drawn while a run is on (the best ones of a long run)
LONG_RUN = 20000              # trials: the estimate says that Adaptive needs far fewer
PARAM_COLS = ("On", "Parameter", "Current", "Method", "Range", "Min", "Max", "Steps")
COL_ON, COL_NAME, COL_CURRENT, COL_METHOD, COL_RANGE, COL_MIN, COL_MAX, COL_STEPS = range(8)

METHOD_ITEMS = (("brute", "Brute Force"), ("adaptive", "Adaptive"))
# 3DE's Range menu: Wide = the parameter's broad range (Brute Force only),
# Fine = +/- 10 % of the value, Custom = the user's own min / max.
RANGE_ITEMS = (("wide", "Wide"), ("fine", "Fine"), ("custom", "Custom"))
DEFAULT_SAMPLES = 20             # 3DE: "20 Samples" for a new parameter
DEV_SLIDER_SCALE = 100.0   # slider integer = px * 100 (0.10 .. 100.00 px)


class _Bridge(QObject):
    progress = Signal(str, str, object)     # done, total, best trial
    finished = Signal(object, object)       # result, error


class ErrorChart(QWidget):
    """Lowest error at each tried value of one parameter; best and the 5 % band highlighted."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(140)
        self.xs = np.zeros(0)
        self.es = np.zeros(0)
        self.lx = self.le = np.zeros(0)
        self.best: tuple[float, float] | None = None
        self.band: tuple[float, float] | None = None
        self.limit = math.nan
        self.title = ""

    def set_data(self, xs, es, best=None, band=None, limit=math.nan, title="", line=None) -> None:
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


def time_left(seconds: float) -> str:
    """"40 s", "12 min", "3.5 h", "9 days", "2,000 years"."""
    for size, unit in ((365.25 * 86400, "years"), (86400, "days"), (3600, "h"), (60, "min")):
        if seconds >= 2 * size or (size == 3600 and seconds >= size):
            v = seconds / size
            return f"{v:,.1f} {unit}" if v < 10 and unit == "h" else f"{v:,.0f} {unit}"
    return f"{seconds:.0f} s"


def _sample_color(frac: float) -> QColor:
    """Green (low error) -> yellow -> red (high error)."""
    f = max(0.0, min(1.0, float(frac)))
    if f < 0.5:
        t = f * 2.0
        return QColor(int(76 + (255 - 76) * t), int(217 + (204 - 217) * t), int(100 * (1.0 - t)))
    t = (f - 0.5) * 2.0
    return QColor(255, int(204 * (1.0 - t) + 69 * t), int(58 * t))


class SampleBrowser3D(QWidget):
    """Interactive 3D scatter browser of adjustment samples (parameters vs deviation).

    Left-drag orbits, Right-drag zooms, Left-click selects a dot, and
    Alt + Left-click on a dot copies its parameter values into the project.
    """

    sample_activated = Signal(object)   # Trial: Alt + Left click
    sample_selected = Signal(object)    # Trial: plain Left click

    HIT_PX = 14.0

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(200)
        self.setMouseTracking(True)
        self.trials: list[Trial] = []
        self.keys: list[str] = []
        self.labels: dict[str, str] = {}
        self.scales: dict[str, float] = {}
        self.best: Trial | None = None
        self.selected: Trial | None = None
        self.x_key = ""
        self.z_key = ""
        self.show_all = False
        self.auto_dev = True
        self.dev_max = 10.0
        self._yaw = 32.0
        self._pitch = 20.0
        self._zoom = 1.0
        self._drag: str | None = None
        self._press_pos = QPointF()
        self._last_pos = QPointF()
        self._screen_pts: list[tuple[QPointF, Trial]] = []
        self._bounds: tuple[float, float] = (0.0, 10.0)

    def set_results(self, trials: list[Trial], keys: list[str], labels: dict[str, str] | None = None,
                    best: Trial | None = None, x_key: str = "", z_key: str = "",
                    scales: dict[str, float] | None = None) -> None:
        self.trials = [t for t in trials if t.ok and math.isfinite(t.error)]
        self.keys = list(keys)
        if labels is not None:
            self.labels = dict(labels)
        if scales is not None:
            self.scales = dict(scales)
        self.best = best
        if x_key and x_key in self.keys:
            self.x_key = x_key
        elif self.x_key not in self.keys:
            self.x_key = self.keys[0] if self.keys else ""
        if z_key and z_key in self.keys:
            self.z_key = z_key
        elif self.z_key not in self.keys or (len(self.keys) > 1 and self.z_key == self.x_key):
            self.z_key = self.keys[1] if len(self.keys) > 1 else ""
        self._recompute_points()
        self.update()

    def set_display(self, *, show_all: bool | None = None, auto_dev: bool | None = None,
                    dev_max: float | None = None, x_key: str | None = None, z_key: str | None = None) -> None:
        if show_all is not None:
            self.show_all = bool(show_all)
        if auto_dev is not None:
            self.auto_dev = bool(auto_dev)
        if dev_max is not None:
            self.dev_max = max(1e-4, float(dev_max))
        if x_key is not None:
            self.x_key = x_key
        if z_key is not None:
            self.z_key = z_key
        self._recompute_points()
        self.update()

    def visible_trials(self) -> tuple[list[Trial], float, float]:
        """Return (displayed trials, y_min, y_max) respecting Show All, Auto, and Dev. Max."""
        pool = [t for t in self.trials if self.show_all or t.error <= 10.0]
        if not pool:
            e_min = float(self.best.error) if self.best is not None else 0.0
            e_max = e_min + 1.0 if self.auto_dev else max(self.dev_max, e_min + 1e-4)
            return [], e_min, e_max
        e_min = float(min(t.error for t in pool))
        if self.auto_dev:
            hi = float(max(t.error for t in pool))
            e_max = hi if hi > e_min + 1e-6 else e_min + max(0.1, e_min * 0.2)
            return pool, e_min, e_max
        e_max = max(float(self.dev_max), e_min + 1e-6)
        shown = [t for t in pool if t.error <= e_max + 1e-12]
        return shown, e_min, e_max

    def _project(self, x: float, y: float, z: float) -> tuple[QPointF, float]:
        """Project unit cube coords (-1..1)^3 onto widget pixels + camera depth."""
        cy, sy = math.cos(math.radians(self._yaw)), math.sin(math.radians(self._yaw))
        cp, sp = math.cos(math.radians(self._pitch)), math.sin(math.radians(self._pitch))
        rx = cy * x + sy * z
        rz0 = -sy * x + cy * z
        ry = cp * y - sp * rz0
        rz = sp * y + cp * rz0
        dist = 4.2
        scale = min(self.width(), self.height()) * 0.36 * self._zoom
        f = scale * dist / max(0.5, dist - rz)
        cx, cy_px = self.width() * 0.5, self.height() * 0.52
        return QPointF(cx + rx * f, cy_px - ry * f), rz

    def _norm_axis(self, vals: list[float]) -> tuple[float, float]:
        if not vals:
            return 0.0, 1.0
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            return lo - 0.5, hi + 0.5
        return lo, hi

    def _recompute_points(self) -> None:
        shown, e_min, e_max = self.visible_trials()
        self._bounds = (e_min, e_max)
        if not shown:
            self._screen_pts = []
            return
        xk = self.x_key if self.x_key in self.keys else (self.keys[0] if self.keys else "")
        zk = self.z_key if self.z_key in self.keys and self.z_key != xk else ""
        x_lo, x_hi = self._norm_axis([t.shown_values.get(xk, 0.0) for t in shown]) if xk else (-1.0, 1.0)
        z_lo, z_hi = self._norm_axis([t.shown_values.get(zk, 0.0) for t in shown]) if zk else (-1.0, 1.0)
        self._axes = (x_lo, x_hi, z_lo, z_hi)

        pts = []
        for t in shown:
            xv = t.shown_values.get(xk, 0.0) if xk else 0.0
            zv = t.shown_values.get(zk, 0.0) if zk else 0.0
            nx = ((xv - x_lo) / (x_hi - x_lo)) * 2.0 - 1.0 if xk else 0.0
            nz = ((zv - z_lo) / (z_hi - z_lo)) * 2.0 - 1.0 if zk else 0.0
            ny = ((t.error - e_min) / max(1e-9, e_max - e_min)) * 2.0 - 1.0
            pt, depth = self._project(nx, ny, nz)
            pts.append((depth, pt, t))
        pts.sort(key=lambda it: it[0])  # back-to-front
        self._screen_pts = [(pt, t) for _d, pt, t in pts]

    def point_for_trial(self, trial: Trial) -> QPointF | None:
        self._recompute_points()
        for pt, t in self._screen_pts:
            if t is trial or t.index == trial.index:
                return pt
        return None

    def hit_trial(self, pos: QPointF) -> Trial | None:
        best_d = self.HIT_PX
        hit = None
        for pt, t in reversed(self._screen_pts):  # front-most wins ties
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d <= best_d:
                best_d = d
                hit = t
        return hit

    def paintEvent(self, _ev) -> None:
        self._recompute_points()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        theme.paint_well(p, self.rect(), "#1e1f20")
        p.setPen(QPen(QColor("#3e4246")))
        p.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))

        # 3D floor grid and axes box (-1..1)^3
        corners = [self._project(x, y, z)[0] for y in (-1.0, 1.0) for z in (-1.0, 1.0) for x in (-1.0, 1.0)]
        p.setPen(QPen(QColor("#3c4147"), 1))
        for i in range(-2, 3):
            t = i * 0.5
            a, b = self._project(-1.0, -1.0, t)[0], self._project(1.0, -1.0, t)[0]
            p.drawLine(a, b)
            a, b = self._project(t, -1.0, -1.0)[0], self._project(t, -1.0, 1.0)[0]
            p.drawLine(a, b)
        p.setPen(QPen(QColor("#525860"), 1, Qt.DashLine))
        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
            p.drawLine(corners[a], corners[b])
        p.setPen(QPen(QColor("#78c257"), 1.5))
        p.drawLine(self._project(-1.0, -1.0, -1.0)[0], self._project(-1.0, 1.0, -1.0)[0])

        e_min, e_max = self._bounds
        if not self._screen_pts:
            msg = "No samples within Dev. Max" if self.trials else "Run Adjust... to populate 3D sample browser"
            p.setPen(QColor("#8e949a"))
            p.drawText(self.rect(), Qt.AlignCenter, msg)
        else:
            span = max(1e-9, e_max - e_min)
            for pt, t in self._screen_pts:
                col = _sample_color((t.error - e_min) / span)
                is_best = self.best is not None and t.index == self.best.index
                is_sel = self.selected is not None and t.index == self.selected.index
                r = 5.5 if (is_best or is_sel) else 3.5
                p.setBrush(QBrush(col))
                if is_sel:
                    p.setPen(QPen(QColor("#ffffff"), 1.8))
                elif is_best:
                    p.setPen(QPen(QColor("#ffcc00"), 1.6))
                else:
                    p.setPen(QPen(col.darker(150), 0.8))
                p.drawEllipse(pt, r, r)

        # Compact labels
        p.setPen(QColor("#aeb4ba"))
        f = QFont(p.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.0))
        p.setFont(f)
        xlab = self.labels.get(self.x_key, self.x_key) if self.x_key else "Param X"
        zlab = self.labels.get(self.z_key, self.z_key) if self.z_key else "-"
        p.drawText(8, 16, f"Dev: {e_min:.3g} .. {e_max:.3g} px   |   X: {xlab}   Z: {zlab}   (Alt+LMB: apply)")
        # 3DE: tick values along the X and Z edges of the floor, and the best sample's "Min:"
        axes = getattr(self, "_axes", None)
        if self._screen_pts and axes is not None:
            x_lo, x_hi, z_lo, z_hi = axes
            sx = self.scales.get(self.x_key, 1.0) if self.x_key else 1.0
            sz = self.scales.get(self.z_key, 1.0) if self.z_key else 1.0
            for k in range(5):
                u = -1.0 + k * 0.5
                if self.x_key:
                    q = self._project(u, -1.0, 1.0)[0]
                    p.drawText(QPointF(q.x() - 18, q.y() + 14), f"{(x_lo + (u + 1) / 2 * (x_hi - x_lo)) * sx:.4g}")
                if self.z_key:
                    q = self._project(1.0, -1.0, u)[0]
                    p.drawText(QPointF(q.x() + 6, q.y() + 4), f"{(z_lo + (u + 1) / 2 * (z_hi - z_lo)) * sz:.4g}")
            if self.best is not None:
                q = self.point_for_trial(self.best)
                if q is not None:
                    p.setPen(QColor("#ffcc00"))
                    p.drawText(QPointF(q.x() + 8, q.y() - 8), f"Min: {self.best.error:.4f}")

    def mousePressEvent(self, ev) -> None:
        self._press_pos = ev.position()
        self._last_pos = ev.position()
        if ev.button() == Qt.LeftButton and (ev.modifiers() & Qt.AltModifier):
            hit = self.hit_trial(ev.position())
            if hit is not None:
                self.selected = hit
                self.update()
                self.sample_activated.emit(hit)
            ev.accept()
            return
        if ev.button() == Qt.LeftButton:
            self._drag = "orbit"
            ev.accept()
            return
        if ev.button() == Qt.RightButton:
            self._drag = "zoom"
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        pos = ev.position()
        if self._drag == "orbit":
            dx, dy = pos.x() - self._last_pos.x(), pos.y() - self._last_pos.y()
            self._yaw = (self._yaw + dx * 0.6) % 360.0
            self._pitch = max(-85.0, min(85.0, self._pitch + dy * 0.5))
            self._last_pos = pos
            self.update()
            ev.accept()
            return
        if self._drag == "zoom":
            dy = pos.y() - self._last_pos.y()
            self._zoom = max(0.3, min(4.0, self._zoom * math.exp(-dy * 0.01)))
            self._last_pos = pos
            self.update()
            ev.accept()
            return
        hit = self.hit_trial(pos)
        if hit is not None:
            vals = ", ".join(
                f"{self.labels.get(k, k)}={v * self.scales.get(k, 1.0):.4g}"
                for k, v in hit.shown_values.items()
            )
            self.setToolTip(f"#{hit.index + 1}: {hit.error:.4f} px  ({vals})")
        else:
            self.setToolTip("Drag LMB: orbit | Drag RMB: zoom | Alt+LMB on dot: apply sample")
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        was_orbit = self._drag == "orbit"
        self._drag = None
        if was_orbit and ev.button() == Qt.LeftButton and not (ev.modifiers() & Qt.AltModifier):
            if math.hypot(ev.position().x() - self._press_pos.x(), ev.position().y() - self._press_pos.y()) < 4.0:
                hit = self.hit_trial(ev.position())
                if hit is not None:
                    self.selected = hit
                    self.update()
                    self.sample_selected.emit(hit)
        super().mouseReleaseEvent(ev)



class _OnItem(QTableWidgetItem):
    """The Adjust switch of a parameter block (kept as a table item so the
    window's code reads it the same way)."""
    box = None

    def setCheckState(self, st) -> None:  # noqa: N802
        super().setCheckState(st)
        if self.box is not None:
            self.box.blockSignals(True)
            self.box.setChecked(st == Qt.Checked)
            self.box.blockSignals(False)


class _TextItem(QTableWidgetItem):
    on_text = None

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        if self.on_text is not None:
            self.on_text()


class ParamBlocks(QScrollArea):
    """3DE's parameter list: one block per adjusted parameter.

        A: Lens "lens#1": Focal Length            [ Best: 35.02 ]
        [x] Adjust   Range [Fine v]  min - max   [-] [+]
        Visualize [X v]   Method [Brute Force v]   20 Samples   [Remove]

    It answers the table calls the window uses (rowCount, item, cellWidget,
    setRowHidden ...), one row per block."""

    itemChanged = Signal(object)

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setWidgetResizable(True)
        self._host = QWidget()
        self._lay = QVBoxLayout(self._host)
        self._lay.setContentsMargins(2, 2, 2, 2)
        self._lay.setSpacing(6)
        self._lay.addStretch(1)
        self.setWidget(self._host)
        self._rows: list[dict] = []

    # --- table calls
    def rowCount(self) -> int:  # noqa: N802
        return len(self._rows)

    def setRowCount(self, n: int) -> None:  # noqa: N802
        for r in self._rows:
            r["block"].hide()
            r["block"].deleteLater()
        self._rows = []
        for i in range(n):
            self._rows.append(self._make_block(i))

    def item(self, i: int, c: int):
        return self._rows[i]["items"].get(c) if 0 <= i < len(self._rows) else None

    def cellWidget(self, i: int, c: int):  # noqa: N802
        return self._rows[i]["widgets"].get(c) if 0 <= i < len(self._rows) else None

    def isRowHidden(self, i: int) -> bool:  # noqa: N802
        return bool(self._rows[i]["hidden"]) if 0 <= i < len(self._rows) else True

    def setRowHidden(self, i: int, hide: bool) -> None:  # noqa: N802
        if 0 <= i < len(self._rows):
            self._rows[i]["hidden"] = bool(hide)
            self._rows[i]["block"].setVisible(not hide)

    def setItem(self, i: int, c: int, it) -> None:  # noqa: N802
        row = self._rows[i]
        row["items"][c] = it
        if c == COL_ON:
            box = row["adjust"]
            box.setEnabled(bool(it.flags() & Qt.ItemIsUserCheckable))
            box.blockSignals(True)
            box.setChecked(it.checkState() == Qt.Checked)
            box.blockSignals(False)
            if isinstance(it, _OnItem):
                it.box = box
        else:
            if isinstance(it, _TextItem):
                it.on_text = lambda r=row: self._head(r)
            self._head(row)

    def setCellWidget(self, i: int, c: int, w) -> None:  # noqa: N802
        row = self._rows[i]
        old = row["widgets"].get(c)
        if old is not None and old is not w:
            old.hide()
            old.deleteLater()
        row["widgets"][c] = w
        slot = row["slots"].get(c)
        if slot is not None:
            slot.addWidget(w)

    # --- the blocks
    def _make_block(self, i: int) -> dict:
        frame = QFrame()
        frame.setObjectName("paramBlock")
        frame.setFrameShape(QFrame.StyledPanel)
        v = QVBoxLayout(frame)
        v.setContentsMargins(6, 4, 6, 4)
        v.setSpacing(3)
        head = QLabel("")
        f = head.font()
        f.setBold(True)
        head.setFont(f)
        v.addWidget(head)
        r1, r2 = QHBoxLayout(), QHBoxLayout()
        adjust = QCheckBox("Adjust")
        slots = {}

        def slot(c):
            h = QHBoxLayout()
            h.setContentsMargins(0, 0, 0, 0)
            slots[c] = h
            return h

        r1.addWidget(adjust)
        r1.addWidget(QLabel("Range"))
        r1.addLayout(slot(COL_RANGE))
        r1.addLayout(slot(COL_MIN), 1)
        r1.addWidget(QLabel("-"))
        r1.addLayout(slot(COL_MAX), 1)
        minus, plus = QPushButton("-"), QPushButton("+")
        for b in (minus, plus):
            b.setFixedWidth(26)
            b.setFocusPolicy(Qt.NoFocus)
        minus.setToolTip("Narrow this range by 10 %")
        plus.setToolTip("Widen this range by 10 %")
        minus.clicked.connect(lambda _c=False, r=i: self.owner._scale_row(r, 0.9))
        plus.clicked.connect(lambda _c=False, r=i: self.owner._scale_row(r, 1.1))
        r1.addWidget(minus)
        r1.addWidget(plus)
        vis = QComboBox()
        vis.addItem("None", "")
        vis.addItem("X", "x")
        vis.addItem("Z", "z")
        vis.setToolTip("Show this parameter along an axis of the 3D sample browser")
        vis.activated.connect(lambda _k, r=i, cb=vis: self.owner._visualize_row(r, cb.currentData()))
        r2.addWidget(QLabel("Visualize"))
        r2.addWidget(vis)
        r2.addWidget(QLabel("Method"))
        r2.addLayout(slot(COL_METHOD))
        r2.addLayout(slot(COL_STEPS))
        r2.addStretch(1)
        remove = QPushButton("Remove")
        remove.setFocusPolicy(Qt.NoFocus)
        remove.clicked.connect(lambda _c=False, r=i: self.owner._remove_row(r))
        r2.addWidget(remove)
        v.addLayout(r1)
        v.addLayout(r2)
        self._lay.insertWidget(self._lay.count() - 1, frame)
        row = {"block": frame, "head": head, "adjust": adjust, "visualize": vis, "items": {}, "widgets": {},
               "slots": slots, "hidden": False, "index": i}

        def toggled(on, row=row):
            it = row["items"].get(COL_ON)
            if it is None:
                return
            QTableWidgetItem.setCheckState(it, Qt.Checked if on else Qt.Unchecked)
            if not self.signalsBlocked():
                self.itemChanged.emit(it)

        adjust.toggled.connect(toggled)
        return row

    def _head(self, row) -> None:
        i = row["index"]
        letter = chr(ord("A") + i) if i < 26 else str(i + 1)
        name = row["items"].get(COL_NAME)
        cur = row["items"].get(COL_CURRENT)
        text = f"{letter}: {name.text() if name is not None else ''}"
        if cur is not None and cur.text():
            text += f"      [ Best: {cur.text()} ]"
        row["head"].setText(text)
        if name is not None and name.toolTip():
            row["head"].setToolTip(name.toolTip())

    def set_visualize(self, x_key, z_key, keys) -> None:
        for row, k in zip(self._rows, keys):
            cb = row["visualize"]
            cb.blockSignals(True)
            cb.setCurrentIndex(1 if k == x_key else 2 if k == z_key else 0)
            cb.blockSignals(False)

class AdjustWindow(QWidget):
    def __init__(self, window):
        super().__init__(None, Qt.Window)
        self.setWindowTitle("Parameter Adjustment")
        self.resize(1020, 820)
        self.win = window
        self.session = window.session
        window.installEventFilter(self)
        window.destroyed.connect(self.deleteLater)
        self.defs: list[P.ParamDef] = []
        self._starts: dict[str, float] = {}
        self._scales: dict[str, float] = {}
        self.result = None
        self.thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._dirty_results = False
        self._disabled_windows: list[QWidget] = []
        self._prompt_on_finish = False
        self._applying_adjust = False
        self.bridge = _Bridge()
        self.bridge.progress.connect(self._progress)
        self.bridge.finished.connect(self._finished)

        lay = QVBoxLayout(self)

        # ---- Top: 3DE 3D Sample Browser + Display Controls
        top_box = QWidget()
        tbl = QVBoxLayout(top_box)
        tbl.setContentsMargins(0, 0, 0, 0)
        self.browser3d = SampleBrowser3D()
        self.browser3d.sample_activated.connect(self.apply)
        self.browser3d.sample_selected.connect(self._select_trial_row)
        tbl.addWidget(self.browser3d, 1)

        bbar = QHBoxLayout()
        self.chk_show_all = QCheckBox("Show All")
        self.chk_show_all.setToolTip("Show samples above 10 px deviation too")
        self.chk_show_all.toggled.connect(self._update_browser)
        self.chk_auto_dev = QCheckBox("Auto")
        self.chk_auto_dev.setChecked(True)
        self.chk_auto_dev.setToolTip("Fit Dev. Max automatically to visible samples")
        self.chk_auto_dev.toggled.connect(self._update_browser)
        self.dev_max_slider = QSlider(Qt.Horizontal)
        self.dev_max_slider.setRange(10, 10000)
        self.dev_max_slider.setValue(1000)
        self.dev_max_slider.setToolTip("Maximum deviation (px) on the Y axis of the 3D browser")
        self.dev_max_slider.valueChanged.connect(self._dev_slider_moved)
        self.dev_max_label = QLabel("10.0 px")
        self.b_clear = QPushButton("Clear")
        self.b_clear.setToolTip("Forget the trials shown")
        self.b_clear.clicked.connect(self.clear_results)
        self.browser_x = QComboBox()
        self.browser_z = QComboBox()
        self.browser_x.currentIndexChanged.connect(self._update_browser)
        self.browser_z.currentIndexChanged.connect(self._update_browser)
        for w in (self.chk_show_all, self.chk_auto_dev, QLabel("Dev. Max"), self.dev_max_slider,
                  self.dev_max_label, QLabel("X"), self.browser_x, QLabel("Z"), self.browser_z, self.b_clear):
            bbar.addWidget(w)
        tbl.addLayout(bbar)

        # ---- Middle: Parameter table (only adjusted parameters)
        params_box = QWidget()
        pl = QVBoxLayout(params_box)
        pl.setContentsMargins(0, 0, 0, 0)
        self.table = ParamBlocks(self)            # 3DE: one block per parameter
        self.table.itemChanged.connect(lambda _it: self._update_estimate())
        pl.addWidget(self.table, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top_box)
        split.addWidget(params_box)
        split.setSizes([310, 220])
        lay.addWidget(split, 1)

        # ---- 3DE main action buttons
        self.b_brute = QPushButton("Brute Force All")
        self.b_brute.setToolTip("Set every enabled parameter's method to Brute Force")
        self.b_brute.clicked.connect(self.brute_force_all)
        self.b_adjust = QPushButton("Adaptive All")
        self.b_adjust.setToolTip("Set every enabled parameter's method to Adaptive")
        self.b_adjust.clicked.connect(self.adaptive_all)
        self.b_none = QPushButton("- All")
        self.b_none.setToolTip("Decrease enabled parameter ranges by 10%")
        self.b_none.clicked.connect(lambda: self.scale_ranges(0.9))
        self.b_every = QPushButton("+ All")
        self.b_every.setToolTip("Increase enabled parameter ranges by 10%")
        self.b_every.clicked.connect(lambda: self.scale_ranges(1.1))
        self.b_remove_all = QPushButton("Remove All")
        self.b_remove_all.setToolTip("Remove all parameters and turn off their Adjust flags")
        self.b_remove_all.clicked.connect(self.remove_all)
        self.b_apply_best = QPushButton("Use Result")
        self.b_apply_best.setEnabled(False)
        self.b_apply_best.clicked.connect(self.apply_best)
        self.b_start = QPushButton("Adjust...")
        self.b_start.setObjectName("bigButton")
        self.b_start.setToolTip("Start parameter adjustment (press again to Stop)")
        self.b_start.clicked.connect(self._toggle_run)

        row = QHBoxLayout()
        for b in (self.b_brute, self.b_adjust, self.b_none, self.b_every, self.b_remove_all):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.b_apply_best)
        row.addWidget(self.b_start)

        # ---- Advanced Options (3DE): which cameras and point groups the deviation is from
        from rexjaw.ui.fold import FoldSection as _Fold

        adv = _Fold("Advanced Options", open_=False)
        adv_l = QVBoxLayout()
        adv_l.setContentsMargins(0, 0, 0, 0)
        adv_l.addWidget(QLabel("Deviation to be Optimized is Calculated from:"))
        lists = QHBoxLayout()
        self.score_cams = QListWidget()
        self.score_groups = QListWidget()
        for w in (self.score_cams, self.score_groups):
            w.setSelectionMode(QAbstractItemView.MultiSelection)
            w.setMaximumHeight(90)
            lists.addWidget(w, 1)
        adv_l.addLayout(lists)
        adv_host = QWidget()
        adv_host.setLayout(adv_l)
        adv.row("", adv_host)
        self._fill_score_lists()

        # ---- Network Calc row
        net_row = QHBoxLayout()
        self.chk_network = QCheckBox("Network Calc")
        self.chk_network.setToolTip("Run adjustment solves via configured network calculation nodes")
        self.chk_network.toggled.connect(lambda _v: self._refresh_net_stats())
        self.net_stats = QLineEdit()
        self.net_stats.setReadOnly(True)
        self.net_stats.setMaximumWidth(160)
        self.net_stats.setToolTip("cores in use / cores available [hosts]")
        # 3DE: Advanced Options, Network Calc and its statistics on one line,
        # above the bottom buttons
        net_row.addWidget(adv, 1)
        net_row.addWidget(self.chk_network, 0, Qt.AlignTop)
        net_row.addWidget(self.net_stats, 0, Qt.AlignTop)
        lay.addLayout(net_row)
        lay.addLayout(row)

        self.bar = QProgressBar()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.uncertainty = QLabel("")
        self.uncertainty.setWordWrap(True)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)

        # ---- Bottom: RexJaw-only controls under a separator (Rule: RexJaw extras go last)
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        lay.addWidget(sep)

        from rexjaw.ui.fold import FoldSection

        extras = FoldSection("RexJaw Extras", open_=False)
        top = QHBoxLayout()
        self.cameras = QComboBox()
        self.cameras.addItems(["All cameras", "Active camera"])
        self.cameras.activated.connect(lambda _i: self.reload())
        self.b_reload = QPushButton("Reload values")
        self.b_reload.clicked.connect(self.reload)
        self.tabs = QTabBar()
        for label in ("All", "Lens", "Camera"):
            self.tabs.addTab(label)
        self.tabs.currentChanged.connect(lambda _i: self._filter_tab())
        top.addWidget(QLabel("Parameters of"))
        top.addWidget(self.cameras)
        top.addWidget(self.b_reload)
        top.addWidget(self.tabs)
        top.addStretch(1)

        form = QFormLayout()
        srow = QHBoxLayout()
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
        srow.addWidget(self.mode)
        srow.addWidget(self.rounds)
        srow.addWidget(self.polish)
        form.addRow("Search", srow)

        trow = QHBoxLayout()
        self.refine = QCheckBox("Start each trial from the current solve")
        self.refine.setChecked(True)
        self.use_panel = QCheckBox("Use the Calc Settings")
        self.use_panel.setChecked(True)
        self.use_panel.setToolTip("Camera motion, frame range, robust loss, iterations... from the Solver panel")
        self.workers = QSpinBox()
        self.workers.setRange(0, 256)
        self.workers.setSpecialValueText("all cores")
        self.b_measure = QPushButton("Measure current error")
        self.b_measure.clicked.connect(self.measure)
        self.estimate = QLabel("")
        self.estimate.setWordWrap(True)
        trow.addWidget(self.refine)
        trow.addWidget(self.use_panel)
        trow.addWidget(QLabel("Processes"))
        trow.addWidget(self.workers)
        trow.addWidget(self.b_measure)
        trow.addWidget(self.estimate, 1)
        form.addRow("Trials", trow)

        # Bottom 2D chart + results table (RexJaw extras)
        self.results = QTableWidget(0, 3)
        self.results.setHorizontalHeaderLabels(["#", "Stage", "Error (px)"])
        self.results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results.verticalHeader().hide()
        self.chart_param = QComboBox()
        self.chart_param.currentIndexChanged.connect(lambda _i: self._update_chart())
        self.chart = ErrorChart()
        self.b_apply_row = QPushButton("Use Selected Row")
        self.b_apply_row.setEnabled(False)
        self.b_apply_row.clicked.connect(self.apply_selected)

        chart_col = QWidget()
        cl = QVBoxLayout(chart_col)
        cl.setContentsMargins(0, 0, 0, 0)
        crow = QHBoxLayout()
        crow.addWidget(self.chart_param)
        crow.addStretch(1)
        crow.addWidget(self.b_apply_row)
        cl.addLayout(crow)
        cl.addWidget(self.chart, 1)
        cl.addWidget(self.uncertainty)
        bot_split = QSplitter(Qt.Horizontal)
        bot_split.addWidget(chart_col)
        bot_split.addWidget(self.results)
        bot_split.setSizes([580, 380])

        extra_holder = QWidget()
        el = QVBoxLayout(extra_holder)
        el.setContentsMargins(0, 0, 0, 0)
        el.addLayout(top)
        el.addLayout(form)
        el.addWidget(bot_split)
        extras.row("", extra_holder)
        self.advanced = extras
        lay.addWidget(extras)

        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self._flush_results)
        self.session.subscribe(self._on_project_changed)
        self.reload()
        self._refresh_net_stats()

    # ------------------------------------------------------------ session / parameters
    def _on_project_changed(self) -> None:
        if self.running or self._applying_adjust:
            return
        try:
            self.reload()
        except RuntimeError:
            pass

    def _fill_score_lists(self) -> None:
        """Advanced Options lists: every camera and point group, all selected."""
        proj = self.session.project
        for w, nodes in ((self.score_cams, list(proj.cameras)), (self.score_groups, list(proj.groups))):
            old = {w.item(i).data(Qt.UserRole): w.item(i).isSelected() for i in range(w.count())}
            ids = [n.id for n in nodes]
            if [w.item(i).data(Qt.UserRole) for i in range(w.count())] == ids:
                for i, n in enumerate(nodes):
                    w.item(i).setText(n.name)
                continue
            w.clear()
            for n in nodes:
                it = QListWidgetItem(n.name)
                it.setData(Qt.UserRole, n.id)
                w.addItem(it)
                it.setSelected(old.get(n.id, True))

    @staticmethod
    def _chosen(w) -> list | None:
        """Selected ids, or None when all (or none) are selected."""
        sel = [w.item(i).data(Qt.UserRole) for i in range(w.count()) if w.item(i).isSelected()]
        return sel if 0 < len(sel) < w.count() else None

    def camera_ids(self):
        chosen = self._chosen(self.score_cams) if hasattr(self, "score_cams") else None
        if chosen:
            return chosen
        if self.cameras.currentIndex() == 1 and self.win.active_camera() is not None:
            return [self.win.active_camera().id]
        return None

    def _param_scale(self, d: P.ParamDef) -> tuple[float, str]:
        """Return (stored_to_ui_factor, display_unit) for a parameter row (3DE shows rs_readout in seconds)."""
        if d.field == "rs_readout":
            cam = self.session.project.try_find(d.node_id)
            fps = max(1e-6, float(getattr(cam, "fps", 24.0))) if cam is not None else 24.0
            return 1.0 / fps, "s"
        return 1.0, d.unit

    def _ui_val(self, key: str, stored_val: float) -> float:
        return float(stored_val) * self._scales.get(key, 1.0)

    def _row_range_bounds(self, i: int, start: float, mode: str, d: P.ParamDef) -> tuple[float, float] | None:
        s, _ = self._param_scale(d)
        if mode == "fine":
            delta = abs(start) * 0.10 or 0.1 * s
            return start - delta, start + delta
        if mode == "wide":
            return float(d.default_min) * s, float(d.default_max) * s
        return None

    def _apply_row_state(self, row: int) -> None:
        """3DE: min / max are editable only under Custom; Wide forces Brute Force;
        the samples field is empty and off under Adaptive."""
        rc = self.table.cellWidget(row, COL_RANGE)
        mc = self.table.cellWidget(row, COL_METHOD)
        st = self.table.cellWidget(row, COL_STEPS)
        mode = rc.currentData() if rc is not None else "custom"
        for c in (COL_MIN, COL_MAX):
            sb = self.table.cellWidget(row, c)
            if sb is not None:
                sb.setReadOnly(mode != "custom")
                sb.setEnabled(mode == "custom")
        if mc is not None:
            if mode == "wide":
                mc.blockSignals(True)
                mc.setCurrentIndex(max(0, mc.findData("brute")))
                mc.blockSignals(False)
            mc.setEnabled(mode != "wide")
        if st is not None and mc is not None:
            brute = mc.currentData() == "brute"
            st.setEnabled(brute)
            st.setSpecialValueText("" if brute else " ")

    def _on_range_mode(self, row: int, key: str) -> None:
        if self.table.signalsBlocked():
            return
        d = next((x for x in self.defs if x.key == key), None)
        if d is None:
            return
        rng_cb = self.table.cellWidget(row, COL_RANGE)
        sb_min = self.table.cellWidget(row, COL_MIN)
        sb_max = self.table.cellWidget(row, COL_MAX)
        if rng_cb is None or sb_min is None or sb_max is None:
            return
        mode = rng_cb.currentData()
        start = self._starts.get(key, float(d.current))
        bounds = self._row_range_bounds(row, start, mode, d)
        if bounds is not None:
            sb_min.blockSignals(True)
            sb_max.blockSignals(True)
            sb_min.setValue(bounds[0])
            sb_max.setValue(bounds[1])
            sb_min.blockSignals(False)
            sb_max.blockSignals(False)
        self._apply_row_state(row)
        self._update_estimate()

    def _on_bound_edited(self, row: int, key: str, is_max: bool) -> None:
        self._update_estimate()

    def reload(self) -> None:
        """Rebuild the table from parameters currently set to Adjust in the project."""
        if hasattr(self, "score_cams"):
            self._fill_score_lists()
        old: dict[str, tuple[ParamRange, str]] = {}
        for i, d in enumerate(self.defs[:self.table.rowCount()]):
            it = self.table.item(i, COL_ON)
            if it is None:
                continue
            mc = self.table.cellWidget(i, COL_METHOD)
            rc = self.table.cellWidget(i, COL_RANGE)
            s_min, s_max = self.table.cellWidget(i, COL_MIN), self.table.cellWidget(i, COL_MAX)
            s_st = self.table.cellWidget(i, COL_STEPS)
            s_old = self._scales.get(d.key, 1.0) or 1.0
            old[d.key] = (
                ParamRange(d.key, self._starts.get(d.key, d.current * s_old) / s_old,
                           s_min.value() / s_old, s_max.value() / s_old, s_st.value(),
                           it.checkState() == Qt.Checked, mc.currentData() if mc else "brute"),
                rc.currentData() if rc else "fine",
            )
        self.defs = P.list_parameters(self.session.project, self.camera_ids(), adjusted_only=True)
        self._scales = {}
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.defs))
        for i, d in enumerate(self.defs):
            scale, unit = self._param_scale(d)
            self._scales[d.key] = scale
            prev_pair = old.get(d.key)
            prev = prev_pair[0] if prev_pair else None
            prev_rng = prev_pair[1] if prev_pair else "fine"
            self._starts[d.key] = float(d.current) * scale
            on = _OnItem()
            on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled if not d.animated else Qt.NoItemFlags)
            enabled = (prev.enabled if prev is not None else True) and not d.animated
            on.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
            self.table.setItem(i, COL_ON, on)
            name = QTableWidgetItem(d.label + (f" ({unit})" if unit else ""))
            name.setFlags(Qt.ItemIsEnabled)
            if d.note:
                name.setToolTip(d.note)
                name.setForeground(QBrush(QColor(theme.NOTICE if d.animated else "#9b9c96")))
            self.table.setItem(i, COL_NAME, name)
            cur = _TextItem(f"{d.current * scale:.6g}")
            cur.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, COL_CURRENT, cur)

            mc = QComboBox()
            for code, label in METHOD_ITEMS:
                mc.addItem(label, code)
            if prev is not None and prev.method:
                mc.setCurrentIndex(max(0, mc.findData(prev.method)))
            mc.currentIndexChanged.connect(lambda _v, r=i: (self._apply_row_state(r), self._update_estimate()))
            self.table.setCellWidget(i, COL_METHOD, mc)

            rc = QComboBox()
            for code, label in RANGE_ITEMS:
                rc.addItem(label, code)
            rc.setCurrentIndex(max(0, rc.findData(prev_rng)))
            rc.activated.connect(lambda _idx, r=i, k=d.key: self._on_range_mode(r, k))
            self.table.setCellWidget(i, COL_RANGE, rc)

            if prev:
                lo, hi = prev.minimum * scale, prev.maximum * scale
            else:
                lo, hi = self._row_range_bounds(i, self._starts[d.key], prev_rng, d) or (
                    d.default_min * scale, d.default_max * scale)
            for c, v, is_mx in ((COL_MIN, lo, False), (COL_MAX, hi, True)):
                sb = QDoubleSpinBox()
                sb.setRange(-1e9, 1e9)
                sb.setDecimals(6)
                sb.setButtonSymbols(QDoubleSpinBox.NoButtons)
                sb.setValue(float(v))
                sb.valueChanged.connect(lambda _v, r=i, k=d.key, mx=is_mx: self._on_bound_edited(r, k, mx))
                self.table.setCellWidget(i, c, sb)
            st = QSpinBox()
            st.setRange(1, 10000)
            st.setValue(prev.steps if prev else DEFAULT_SAMPLES)
            st.setSuffix(" Samples")
            st.valueChanged.connect(lambda _v: self._update_estimate())
            self.table.setCellWidget(i, COL_STEPS, st)
            self._apply_row_state(i)
        wheel_scrolls(self.table)
        self.table.blockSignals(False)
        self._filter_tab()
        self._sync_axis_combos()
        self._sync_visualize()
        self._update_estimate()

    def _visualize_row(self, i: int, axis: str) -> None:
        """A block's Visualize menu: show its parameter along X or Z of the 3D browser."""
        if not (0 <= i < len(self.defs)):
            return
        key = self.defs[i].key
        cb = self.browser_x if axis == "x" else self.browser_z if axis == "z" else None
        if cb is not None:
            cb.setCurrentIndex(max(0, cb.findData(key)))
        self._sync_visualize()

    def _sync_visualize(self) -> None:
        t = getattr(self, "table", None)
        if isinstance(t, ParamBlocks):
            t.set_visualize(self.browser_x.currentData(), self.browser_z.currentData(),
                            [d.key for d in getattr(self, "defs", [])])

    def _remove_row(self, i: int) -> None:
        """A block's Remove: the parameter leaves the list (its Adjust flag goes off)."""
        if self.running or not (0 <= i < len(self.defs)):
            return
        cmds = P.set_adjusted_commands(self.session.project, [self.defs[i].key], False)
        if cmds:
            self.session.batch("Remove adjust parameter", cmds)
        self.reload()

    def _sync_axis_combos(self) -> None:
        kx, kz = self.browser_x.currentData(), self.browser_z.currentData()
        for cb in (self.browser_x, self.browser_z):
            cb.blockSignals(True)
            cb.clear()
            for d in self.defs:
                cb.addItem(d.label, d.key)
            cb.blockSignals(False)
        if self.defs:
            self.browser_x.blockSignals(True)
            self.browser_x.setCurrentIndex(max(0, self.browser_x.findData(kx)))
            self.browser_x.blockSignals(False)
            self.browser_z.blockSignals(True)
            idx_z = self.browser_z.findData(kz)
            if idx_z < 0:
                idx_z = 1 if len(self.defs) > 1 else 0
            self.browser_z.setCurrentIndex(idx_z)
            self.browser_z.blockSignals(False)

    def _scale_row(self, i: int, factor: float) -> None:
        sb_min = self.table.cellWidget(i, COL_MIN)
        sb_max = self.table.cellWidget(i, COL_MAX)
        if sb_min is None or sb_max is None:
            return
        lo, hi = float(sb_min.value()), float(sb_max.value())
        c, half = (lo + hi) / 2.0, abs(hi - lo) / 2.0
        if half == 0.0 and factor > 1.0:
            d = self.defs[i]
            half = max(abs(c) * 0.1, 1e-3 * self._scales.get(d.key, 1.0))
        else:
            half *= factor
        rc = self.table.cellWidget(i, COL_RANGE)
        if rc is not None and rc.currentData() != "custom":   # 3DE: a changed range is Custom
            rc.setCurrentIndex(max(0, rc.findData("custom")))
            self._apply_row_state(i)
        for sb, v in ((sb_min, c - half), (sb_max, c + half)):
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)

    def scale_ranges(self, factor: float) -> None:
        """3DE's + All / - All (and the row's + / -): widen or narrow each enabled
        range by 10 % of its width, around the range's own centre."""
        for i, d in enumerate(self.defs[:self.table.rowCount()]):
            it = self.table.item(i, COL_ON)
            if it is None or it.checkState() != Qt.Checked or self.table.isRowHidden(i):
                continue
            sb_min = self.table.cellWidget(i, COL_MIN)
            sb_max = self.table.cellWidget(i, COL_MAX)
            if sb_min is None or sb_max is None:
                continue
            self._scale_row(i, factor)
        self._update_estimate()

    def remove_all(self) -> None:
        """3DE's Remove All: clear the list and turn off Attribute Editor Adjust flags."""
        if self.running:
            return
        cmds = P.clear_adjusted_commands(self.session.project)
        if cmds:
            self.session.batch("Remove all adjust parameters", cmds)
        self.reload()

    def clear_results(self) -> None:
        """Clear: forget the trials shown (nothing in the project changes)."""
        if self.running:
            return
        self.result = None
        self.results.setRowCount(0)
        self.chart_param.clear()
        self.chart.set_data([], [])
        self.browser3d.set_results([], [], {}, None)
        self.uncertainty.setText("")
        for b in (self.b_apply_best, self.b_apply_row):
            b.setEnabled(False)

    def _filter_tab(self) -> None:
        kind = {1: "lens", 2: "camera"}.get(self.tabs.currentIndex())
        for i, d in enumerate(self.defs):
            node = self.session.project.try_find(d.node_id)
            self.table.setRowHidden(i, kind is not None and (node is None or node.KIND != kind))

    def _set_all_method(self, code: str) -> None:
        """Set per-parameter Method on every enabled row (does NOT start a run)."""
        for i in range(self.table.rowCount()):
            it = self.table.item(i, COL_ON)
            if it is None or it.checkState() != Qt.Checked or self.table.isRowHidden(i):
                continue
            mc = self.table.cellWidget(i, COL_METHOD)
            if mc is not None:
                idx = mc.findData(code)
                if idx >= 0:
                    mc.setCurrentIndex(idx)
        self._update_estimate()

    def brute_force_all(self) -> None:
        self._set_all_method("brute")

    def adaptive_all(self) -> None:
        self._set_all_method("adaptive")

    # Backwards-compatible alias
    adjust = adaptive_all

    def row_of(self, key: str) -> int:
        for i, d in enumerate(self.defs):
            if d.key == key:
                return i
        raise KeyError(key)

    def set_param(self, key: str, enabled: bool = True, start=None, minimum=None, maximum=None,
                  steps=None, method: str | None = None, range_mode: str | None = None):
        """Scripting / tests: ensure adjusted when enabled=True and edit one parameter row."""
        all_defs = {d.key: d for d in P.list_parameters(self.session.project, self.camera_ids())}
        if key not in all_defs:
            raise KeyError(key)
        if key not in {d.key for d in self.defs}:
            if not enabled:
                return
            cmds = P.set_adjusted_commands(self.session.project, key, True)
            if cmds:
                self._applying_adjust = True
                try:
                    self.session.batch("Set Adjust parameter", cmds)
                finally:
                    self._applying_adjust = False
            self.reload()
        i = self.row_of(key)
        self.table.item(i, COL_ON).setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        if start is not None:
            self._starts[key] = float(start)
        if range_mode is None and (minimum is not None or maximum is not None):
            range_mode = "custom"
        if range_mode is not None:
            rc = self.table.cellWidget(i, COL_RANGE)
            idx = rc.findData(range_mode) if rc is not None else -1
            if idx >= 0:
                rc.setCurrentIndex(idx)
        for c, v in zip((COL_MIN, COL_MAX), (minimum, maximum)):
            if v is not None:
                sb = self.table.cellWidget(i, c)
                sb.blockSignals(True)
                sb.setValue(float(v))
                sb.blockSignals(False)
        if steps is not None:
            self.table.cellWidget(i, COL_STEPS).setValue(int(steps))
        if method is not None:
            mc = self.table.cellWidget(i, COL_METHOD)
            idx = mc.findData(method) if mc is not None else -1
            if idx >= 0:
                mc.setCurrentIndex(idx)
        self._apply_row_state(i)
        self._update_estimate()

    def ranges(self, all_rows: bool = False) -> list[ParamRange]:
        out = []
        for i, d in enumerate(self.defs[:self.table.rowCount()]):
            it = self.table.item(i, COL_ON)
            if it is None:
                continue
            on = it.checkState() == Qt.Checked
            if not (on or all_rows):
                continue
            mc = self.table.cellWidget(i, COL_METHOD)
            method = mc.currentData() if mc is not None else "brute"
            scale = self._scales.get(d.key, 1.0) or 1.0
            start = float(self._starts.get(d.key, d.current * scale)) / scale
            lo = self.table.cellWidget(i, COL_MIN).value() / scale
            hi = self.table.cellWidget(i, COL_MAX).value() / scale
            st = self.table.cellWidget(i, COL_STEPS).value()
            out.append(ParamRange(d.key, start, lo, hi, st, on, method))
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
        active = self.ranges()
        mode = self.mode.currentData()
        if active and mode != "straight":
            methods = {p.method for p in active if p.method}
            if methods == {"brute"}:
                mode = "brute"
            elif "adaptive" in methods:
                mode = "adaptive"
        return AdjustSettings(active, mode=mode, rounds=self.rounds.value(),
                              polish=self.polish.isChecked(), workers=self.workers.value(),
                              refine=self.refine.isChecked(), solve=solve,
                              network_calc=self.chk_network.isChecked(),
                              score_groups=self._chosen(self.score_groups) or [])

    def _update_estimate(self) -> None:
        r = self.ranges()
        mode = self.mode.currentData()
        has_adapt = mode == "adaptive" or any(p.method == "adaptive" for p in r)
        self.rounds.setEnabled(has_adapt and mode != "straight")
        self.polish.setEnabled(mode != "straight")
        if not r:
            self.estimate.setText("Set a parameter to Adjust in Attribute Editor")
            return
        if mode == "straight":
            n = 1
        else:
            from rexjaw.core.adjust.search import plan

            n = plan(AdjustSettings(r, mode=mode, rounds=self.rounds.value()))
        text = (f"{n:,} trial{'s' if n != 1 else ''}"
                + (" + refinement" if mode != "straight" and self.polish.isChecked() else ""))
        if n > LONG_RUN:
            few = plan(AdjustSettings([dataclasses.replace(p, method="adaptive") for p in r], mode="adaptive",
                                      rounds=self.rounds.value()))
            text += f" - long run: Stop keeps the best so far, Adaptive All needs about {few:,}"
        self.estimate.setText(text)

    # ------------------------------------------------------------------- net & modal
    def _refresh_net_stats(self, active: bool = False) -> None:
        from rexjaw.core import netcalc

        used = (self.workers.value() or (os.cpu_count() or 1)) if active else 0
        a, b, c = netcalc.stats(used, use_network=self.chk_network.isChecked())
        self.net_stats.setText(f"{a} / {b} [{c} hosts]")

    def _set_other_windows_enabled(self, enabled: bool) -> None:
        if not enabled:
            self._disabled_windows = []
            for w in top_level_widgets():
                if w is self or self.isAncestorOf(w) or not w.isWindow():
                    continue
                if w.isEnabled():
                    w.setEnabled(False)
                    self._disabled_windows.append(w)
        else:
            for w in self._disabled_windows:
                try:
                    w.setEnabled(True)
                except RuntimeError:
                    pass
            self._disabled_windows = []

    def _dev_slider_moved(self, raw: int) -> None:
        val = raw / DEV_SLIDER_SCALE
        self.dev_max_label.setText(f"{val:.2f} px")
        if self.chk_auto_dev.isChecked():
            self.chk_auto_dev.blockSignals(True)
            self.chk_auto_dev.setChecked(False)
            self.chk_auto_dev.blockSignals(False)
        self._update_browser()

    def _update_browser(self) -> None:
        self._sync_visualize()
        res = getattr(self, "_chart_result", None)
        trials = list(res.trials) if res is not None else []
        keys = list(res.keys) if res is not None else [d.key for d in self.defs]
        best = res.best if res is not None else None
        labels = {d.key: d.label for d in self.defs}
        self.browser3d.set_display(
            show_all=self.chk_show_all.isChecked(),
            auto_dev=self.chk_auto_dev.isChecked(),
            dev_max=self.dev_max_slider.value() / DEV_SLIDER_SCALE,
            x_key=self.browser_x.currentData() or "",
            z_key=self.browser_z.currentData() or "",
        )
        self.browser3d.set_results(trials, keys, labels, best, scales=self._scales)
        if self.chk_auto_dev.isChecked() and res is not None and res.trials:
            _, _, emax = self.browser3d.visible_trials()
            self.dev_max_slider.blockSignals(True)
            self.dev_max_slider.setValue(int(round(max(0.1, min(100.0, emax)) * DEV_SLIDER_SCALE)))
            self.dev_max_slider.blockSignals(False)
            self.dev_max_label.setText(f"{emax:.2f} px")

    # ------------------------------------------------------------------- run
    @property
    def running(self) -> bool:
        return self.thread is not None

    def _toggle_run(self) -> None:
        if self.running:
            self.cancel()
        else:
            self.start()

    def start(self, wait: bool = False, prompt: bool | None = None) -> None:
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
            self.status.setText("Set a parameter to Adjust in Attribute Editor first")
            return
        import pickle
        project = pickle.loads(pickle.dumps(self.session.project))   # snapshot: edits during the run are safe
        self._depth = self.session.undo_stack.depth
        self._stop.clear()
        self.result = None
        self._live = []
        self._t_first = None
        self._prompt_on_finish = (not wait) if prompt is None else bool(prompt)
        for b in (self.b_brute, self.b_adjust, self.b_none, self.b_every, self.b_remove_all,
                  self.b_apply_best, self.b_apply_row):
            b.setEnabled(False)
        self.b_start.setText("Stop")
        self.b_start.setStyleSheet("QPushButton { background: #b3261e; color: white; }")   # 3DE: red while running
        self.b_start.setEnabled(True)
        self._set_other_windows_enabled(False)
        self._refresh_net_stats(active=True)
        self.bar.setRange(0, 0)
        self.status.setText("Starting worker processes...")

        def on_trial(done, total, trial, best) -> None:
            from rexjaw.core.adjust.search import keep_best

            self._live.append(trial)
            self._live = keep_best(self._live, LIVE_TRIALS)
            # the counts go as text: a brute force grid can pass a signal's 32 bit integers
            self.bridge.progress.emit(str(done), str(total), best)

        def run():
            from rexjaw.core.adjust.search import run_adjustment
            try:
                res = run_adjustment(project, st, progress=on_trial, cancel=self._stop.is_set)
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
            self.status.setText("Stopping...")

    def _progress(self, done: str, total: str, best) -> None:
        done, total = int(done), int(total)
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(1000 * done / max(total, done, 1)))
        b = f", best {best.error:.4f} px" if best is not None else ""
        if self._t_first is None:
            self._t_first = (time.perf_counter(), done)
        t0, d0 = self._t_first
        left = ""
        if done - d0 >= 10:
            left = ", " + time_left((time.perf_counter() - t0) / (done - d0) * max(0, total - done)) + " left"
        self.status.setText(f"{done:,} / {total:,} trials{left}{b}")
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
        self._set_other_windows_enabled(True)
        self._refresh_net_stats(active=False)
        self.b_start.setText("Adjust...")
        self.b_start.setStyleSheet("")
        for b in (self.b_start, self.b_brute, self.b_adjust, self.b_none, self.b_every, self.b_remove_all):
            b.setEnabled(True)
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
        msg = (f"{'Stopped' if res.cancelled else 'Done'}: {res.tried or len(res.trials):,} trials in {res.seconds:.1f} s"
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
        if b is not None and not res.cancelled and self._prompt_on_finish:
            if self.ask_transfer(b.error):
                self.apply_best()

    def ask_transfer(self, deviation: float) -> bool:
        """3DE's end-of-run question: Transfer Parameters (True) or Cancel."""
        box = QMessageBox(self)
        box.setWindowTitle("Adjust Project Parameters...")
        box.setText("Transfer best result's parameters back into project database "
                    f"(deviation: {deviation:.4f} pixel)?")
        transfer = box.addButton("Transfer Parameters", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(transfer)
        box.exec()
        return box.clickedButton() is transfer

    # --------------------------------------------------------------- results
    def _label(self, key: str) -> str:
        for d in self.defs:
            if d.key == key:
                return d.label
        return key

    def _select_trial_row(self, trial: Trial) -> None:
        for r, t in enumerate(getattr(self, "_rows", [])):
            if t.index == trial.index:
                self.results.selectRow(r)
                return

    def _show(self, res, limit: int = 0) -> None:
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
            cells = ([str(t.index + 1), t.stage]
                     + [f"{self._ui_val(k, vals.get(k, math.nan)):.6g}" for k in keys]
                     + [f"{t.error:.5f}" if t.ok else f"failed: {t.message}"])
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
        self._update_browser()
        lines = []
        if best is not None:
            for k in keys:
                lo, hi = res.uncertainty(k)
                lines.append(f"{self._label(k)}: best {self._ui_val(k, best.shown_values[k]):.6g}, "
                             f"within 5 % of the best error: {self._ui_val(k, lo):.6g} to {self._ui_val(k, hi):.6g}")
        self.uncertainty.setText("\n".join(lines))

    def _update_chart(self) -> None:
        res = getattr(self, "_chart_result", None)
        k = self.chart_param.currentData()
        if res is None or not k:
            self.chart.set_data([], [])
            return
        s = self._scales.get(k, 1.0)
        xs, es = res.series(k)
        lxs, les = res.series(k, grid_only=True)
        b = res.best
        if b is None:
            self.chart.set_data(xs * s, es, title=self._label(k))
            return
        lo, hi = res.uncertainty(k)
        self.chart.set_data(xs * s, es, best=(b.shown_values[k] * s, b.error), band=(lo * s, hi * s),
                            limit=b.error * 1.05, title=f"{self._label(k)}: error against value",
                            line=(lxs * s, les))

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
            self._applying_adjust = True
            try:
                s.batch(f"Apply parameter adjustment (trial {trial.index + 1})", cmds)
            finally:
                self._applying_adjust = False
        except Exception as exc:
            self.status.setText(f"Could not apply: {exc}")
            log.error("Could not apply the adjustment: %s", exc)
            return False
        self._depth = s.undo_stack.depth
        vals = ", ".join(f"{self._label(k)} {self._ui_val(k, v):.6g}" for k, v in trial.shown_values.items())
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

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is getattr(self, "win", None) and ev.type() == QEvent.Close:
            self.close()
        return super().eventFilter(obj, ev)

    def closeEvent(self, ev) -> None:
        self.cancel()
        self._set_other_windows_enabled(True)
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
        if QApplication.platformName() != "offscreen":
            threading.Thread(target=_prewarm, name="adjust-prewarm", daemon=True).start()
        return w

    window.solve_menu.addSeparator()
    window.solve_menu.addAction(window.reg.add("adjust.open", "Parameter &adjustment...", open_window,
                                               "Search camera and lens values for the lowest solve error",
                                               default="Shift+F6"))
    holder["open"] = open_window
    return holder
