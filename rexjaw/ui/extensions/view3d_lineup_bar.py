"""Lineup bar (3DE's lineup view): Camera Roll, Focal Length and Distortion
along the bottom of the 2D plate in the Lineup environment (F5).

Each field shows the value at the current frame. Drag left / right on it to
change the value and watch the plate overlay follow (Shift: fine, Ctrl:
coarse); release to commit one undo step, Esc while dragging to cancel.
Double-click to type a value. What each field changes is described in
``rexjaw.core.geometry.lineup_adjust``: roll and focal apply to the whole shot.

View > Show > "Roll / focal / distortion bar (Lineup)" hides it.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QWidget

from rexjaw.core.geometry import lineup_adjust as LA
from rexjaw.core.geometry import xform
from rexjaw.ui.view3d.context import get_context

log = logging.getLogger("rexjaw.view3d")

BAR_H = 24


class DragField(QWidget):
    """A 3DE-style value strip: label and value, ruler ticks, drag to change."""

    def __init__(self, label: str, unit: str, step: float, decimals: int, bar: "LineupBar", key: str):
        super().__init__(bar)
        self.label, self.unit, self.step, self.decimals = label, unit, step, decimals
        self.bar, self.key = bar, key
        self.value: float | None = None
        self._press = None
        self._start = None
        self.setCursor(Qt.SizeHorCursor)
        self.setMinimumWidth(160)
        self.setFixedHeight(BAR_H - 4)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setToolTip(f"{label}: drag left or right to change (Shift fine, Ctrl coarse, Esc cancels), "
                        "double-click to type a value")

    def text(self) -> str:
        if self.value is None:
            return f"{self.label} -"
        return f"{self.label} {self.value:.{self.decimals}f}{(' ' + self.unit) if self.unit else ''}"

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        active = self._press is not None
        p.setPen(QPen(QColor(110, 114, 120), 1))
        p.setBrush(QColor(52, 54, 58) if not active else QColor(66, 70, 76))
        p.drawRect(r)
        # ruler ticks along the bottom, as on 3DE's sliders
        p.setPen(QPen(QColor(120, 124, 130), 1))
        w = self.width()
        for i, x in enumerate(range(6, w - 4, 8)):
            h = 5 if i % 5 == 0 else 3
            p.drawLine(QPointF(x, self.height() - 1), QPointF(x, self.height() - 1 - h))
        enabled = self.value is not None
        p.setPen(QColor(232, 232, 232) if enabled else QColor(130, 132, 136))
        f = QFont(self.font())
        f.setItalic(True)
        p.setFont(f)
        txt = self.text()
        tw = p.fontMetrics().horizontalAdvance(txt)
        tx = 6 if self.key == "roll" else (w - tw) / 2 if self.key == "focal" else w - tw - 6
        p.drawText(QPointF(tx, self.height() / 2 + 4), txt)
        # the drag handle (triangle) next to the text
        hx = tx + tw + 8 if self.key == "roll" else tx - 10
        tri = QPolygonF([QPointF(hx - 4, self.height() / 2 + 4), QPointF(hx + 4, self.height() / 2 + 4),
                         QPointF(hx, self.height() / 2 - 4)])
        p.setPen(QPen(QColor(220, 220, 220) if enabled else QColor(120, 120, 120), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(tri)

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or self.value is None:
            return
        self._press = e.position().x()
        self._start = self.value
        self.bar.begin(self.key)
        self.setFocus()
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        k = 0.1 if e.modifiers() & Qt.ShiftModifier else 10.0 if e.modifiers() & Qt.ControlModifier else 1.0
        v = self._start + (e.position().x() - self._press) * self.step * k
        self.bar.preview(self.key, v)

    def mouseReleaseEvent(self, e) -> None:
        if self._press is None:
            return
        self._press = None
        self.bar.commit(self.key)
        self.update()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape and self._press is not None:
            self._press = None
            self.bar.cancel()
            self.update()
            return
        super().keyPressEvent(e)

    def mouseDoubleClickEvent(self, _e) -> None:
        if self.value is None:
            return
        v, ok = QInputDialog.getDouble(self, self.label, f"{self.label} ({self.unit or 'value'}):",
                                       self.value, -1e6, 1e6, max(self.decimals, 4))
        if ok:
            self.bar.set_value(self.key, v)


class LineupBar(QWidget):
    def __init__(self, window):
        super().__init__(window.viewport)
        self.w = window
        self.ctx = get_context(window)
        self.setAutoFillBackground(False)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(10)
        self.fields = {
            "roll": DragField("Camera Roll", "deg.", 0.02, 2, self, "roll"),
            "focal": DragField("Focal Length", "mm", 0.02, 2, self, "focal"),
            "dist": DragField("Distortion", "", 0.0002, 4, self, "dist"),
        }
        for f in self.fields.values():
            lay.addWidget(f, 1)
        self._preview: list = []        # commands applied for the live preview (not on the undo stack)
        self._busy = False
        window.viewport.installEventFilter(self)
        window.session.subscribe(self.refresh)
        if getattr(window, "playback", None) is not None:
            window.playback.frame_changed.connect(lambda _f: self.refresh())
        window.active_camera_changed.connect(lambda _c: self.refresh())
        if hasattr(window, "environment_changed"):
            window.environment_changed.connect(lambda _n: self.sync_visible())
        self.ctx.changed.connect(self.sync_visible)
        self.sync_visible()

    # ------------------------------------------------------------- layout

    def eventFilter(self, obj: QObject, e: QEvent) -> bool:
        if obj is self.w.viewport and e.type() in (QEvent.Resize, QEvent.Show):
            self.place()
        return False

    def place(self) -> None:
        vp = self.w.viewport
        self.setGeometry(0, vp.height() - BAR_H, vp.width(), BAR_H)
        self.raise_()

    def sync_visible(self, *_a) -> None:
        on = getattr(self.w, "environment", "") == "Lineup" and bool(getattr(self.ctx.settings, "lineup_bar", True))
        self.setVisible(on)
        if on:
            self.place()
            self.refresh()

    # -------------------------------------------------------------- values

    def _targets(self):
        cam = self.ctx.camera()
        if cam is None:
            return None, None, float(self.ctx.frame)
        return cam, xform.lens_of(self.ctx.project, cam), float(self.ctx.frame)

    def read(self, key: str):
        cam, lens, f = self._targets()
        if cam is None:
            return None
        if key == "roll":
            return LA.camera_roll(cam, f) if xform.has_motion(cam) else 0.0
        if key == "focal":
            return LA.focal(self.ctx.project, cam, f)
        return LA.distortion(lens, cam, f)

    def commands(self, key: str, value: float) -> list:
        cmds = self._commands(key, value)
        nav = getattr(self.w, "lineup_nav", None)
        if nav is not None and nav.respect_locks:
            from rexjaw.core.geometry.lineup_pose import respect_locks

            cmds = respect_locks(self.ctx.project, cmds)
        return cmds

    def _commands(self, key: str, value: float) -> list:
        cam, lens, f = self._targets()
        if cam is None:
            return []
        if key == "roll":
            return LA.roll_commands(cam, f, value)
        if key == "focal":
            return LA.focal_commands(self.ctx.project, cam, f, value)
        return LA.distortion_commands(lens, cam, f, value) if lens is not None else []

    def refresh(self) -> None:
        if self._busy or not self.isVisible():
            return
        for key, fld in self.fields.items():
            try:
                fld.value = self.read(key)
            except Exception:          # a half-built camera must not break the view
                log.debug("lineup bar: cannot read %s", key, exc_info=True)
                fld.value = None
            if key == "dist":
                _cam, lens, _f = self._targets()
                name = LA.distortion_param(lens)
                fld.setToolTip(f"{name or 'No distortion model on this lens'}: drag to change, double-click to type")
            fld.update()

    # ------------------------------------------------- drag: preview, commit

    def _undo_preview(self) -> None:
        p = self.w.session.project
        for cmd in reversed(self._preview):
            cmd.undo(p)
        self._preview = []

    def begin(self, key: str) -> None:
        self._undo_preview()

    def preview(self, key: str, value: float) -> None:
        p = self.w.session.project
        self._busy = True
        try:
            self._undo_preview()
            cmds = self.commands(key, value)
            for cmd in cmds:
                cmd.do(p)
            self._preview = cmds
            self.fields[key].value = value
            self.fields[key].update()
            self.w.session._notify()          # views and the lens warp follow the drag
        finally:
            self._busy = False

    def commit(self, key: str) -> None:
        value = self.fields[key].value
        self._undo_preview()
        self.set_value(key, value)

    def cancel(self) -> None:
        self._undo_preview()
        self.w.session._notify()
        self.refresh()

    def set_value(self, key: str, value) -> None:
        if value is None:
            return
        cmds = self.commands(key, float(value))
        if cmds:
            label = {"roll": "Lineup camera roll", "focal": "Lineup focal length", "dist": "Lineup distortion"}[key]
            self.w.session.batch(label, cmds)
        self.refresh()


def install(window):
    bar = LineupBar(window)
    window.lineup_bar = bar
    return bar
