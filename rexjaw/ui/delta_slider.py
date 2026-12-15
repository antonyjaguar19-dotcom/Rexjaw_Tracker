"""3DEqualizer's value slider: a dark strip with ruler ticks along its edges and
a small triangle marking the value, the value written next to it.

Two kinds, as in 3DE:

* bounded (``minimum`` and ``maximum`` given): the triangle sits where the value
  lies in the range; click or drag anywhere on the strip to set it
  (Image Cache Size, Compression Quality, Brightness ...);
* open (no range): the triangle stays in the middle and dragging left / right
  changes the value by ``step`` per pixel (Shift fine, Ctrl coarse), as on 3DE's
  lens parameter sliders.

``moved`` is sent while dragging, ``committed`` once on release (one undo step
for the callers that record one), ``released`` when a drag ended without a change. Double-click types a value. Left / Right
keys step. ``setValue`` never sends a signal.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QInputDialog, QSizePolicy, QWidget

from rexjaw.ui import theme


class DeltaSlider(QWidget):
    moved = Signal(float)
    committed = Signal(float)
    released = Signal()

    def __init__(self, minimum: float | None = None, maximum: float | None = None, decimals: int = 2,
                 suffix: str = "", step: float | None = None, parent=None, label: str = ""):
        super().__init__(parent)
        self.label = label        # written after the value, inside the strip ("0.5467 Gamma")
        self.minimum, self.maximum = minimum, maximum
        self.decimals = decimals
        self.suffix = suffix
        self.step = step if step is not None else 10.0 ** -decimals
        self._value = minimum if minimum is not None else 0.0
        self._press: float | None = None
        self._start = 0.0
        self.setFocusPolicy(Qt.ClickFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(20)
        self.setCursor(Qt.SizeHorCursor)

    # ------------------------------------------------------------------ value

    @property
    def bounded(self) -> bool:
        return self.minimum is not None and self.maximum is not None and self.maximum > self.minimum

    def value(self) -> float:
        return self._value

    def _clamp(self, v: float) -> float:
        if self.minimum is not None:
            v = max(self.minimum, v)
        if self.maximum is not None:
            v = min(self.maximum, v)
        return round(float(v), self.decimals)

    def setValue(self, v: float) -> None:  # noqa: N802  (Qt name)
        v = self._clamp(v)
        if v != self._value:
            self._value = v
            self.update()

    def setRange(self, lo: float | None, hi: float | None) -> None:  # noqa: N802
        self.minimum, self.maximum = lo, hi
        self.setValue(self._value)

    def text(self) -> str:
        return f"{self._value:.{self.decimals}f}{self.suffix}"

    def _set_live(self, v: float) -> None:
        v = self._clamp(v)
        if v != self._value:
            self._value = v
            self.update()
            self.moved.emit(v)

    def _from_x(self, x: float) -> float:
        span = max(1.0, self.width() - 12.0)
        t = min(1.0, max(0.0, (x - 6.0) / span))
        return self.minimum + t * (self.maximum - self.minimum)

    def _marker_x(self) -> float:
        if not self.bounded:
            return self.width() / 2.0
        t = (self._value - self.minimum) / (self.maximum - self.minimum)
        return 6.0 + t * max(1.0, self.width() - 12.0)

    # ------------------------------------------------------------------ input

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.LeftButton or not self.isEnabled():
            return super().mousePressEvent(e)
        self._press = e.position().x()
        self._start = self._value
        if self.bounded:
            self._set_live(self._from_x(self._press))

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        x = e.position().x()
        if self.bounded:
            self._set_live(self._from_x(x))
            return
        m = e.modifiers()
        k = 0.1 if m & Qt.ShiftModifier else 10.0 if m & Qt.ControlModifier else 1.0
        self._set_live(self._start + (x - self._press) * self.step * k)

    def mouseReleaseEvent(self, e) -> None:
        if self._press is None:
            return
        self._press = None
        if self._value != self._start:
            self.committed.emit(self._value)
        else:
            self.released.emit()

    def mouseDoubleClickEvent(self, _e) -> None:
        if not self.isEnabled():
            return
        lo = self.minimum if self.minimum is not None else -1e9
        hi = self.maximum if self.maximum is not None else 1e9
        label = self.label or self.accessibleName() or self.toolTip() or "Value"
        v, ok = QInputDialog.getDouble(self, "Value", label, self._value, lo, hi, self.decimals)
        if ok:
            old = self._value
            self._set_live(v)
            if self._value != old:
                self.committed.emit(self._value)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape and self._press is not None:
            self._press = None
            self._set_live(self._start)
            self.released.emit()
            return
        step = (self.maximum - self.minimum) / 100.0 if self.bounded else self.step
        if e.key() in (Qt.Key_Left, Qt.Key_Right):
            old = self._value
            self._set_live(self._value + (step if e.key() == Qt.Key_Right else -step))
            if self._value != old:
                self.committed.emit(self._value)
            return
        super().keyPressEvent(e)

    # ------------------------------------------------------------------ paint

    def sizeHint(self) -> QSize:
        return QSize(160, 20)

    def minimumSizeHint(self) -> QSize:
        return QSize(60, 20)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        on = self.isEnabled()
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(getattr(theme, "TAB", theme.RECESS)))
        p.setPen(QPen(QColor(theme.EDGE_LO), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(0.5, 0.5, w - 1, h - 1))
        # ruler ticks along both edges, a longer one every fifth
        p.setPen(QPen(QColor(theme.INK_OFF if on else theme.EDGE_LO), 1))
        n = max(4, int((w - 12) / 40))
        for i in range(n + 1):
            x = 6.0 + i * (w - 12.0) / n
            t = 4 if i % 5 == 0 else 2
            p.drawLine(QPointF(x, 1), QPointF(x, 1 + t))
            p.drawLine(QPointF(x, h - 1), QPointF(x, h - 1 - t))
        # the triangle and the value beside it
        ink = QColor(theme.INK if on else theme.INK_OFF)
        mx = self._marker_x()
        cy = h / 2.0
        f = p.font()
        f.setItalic(not theme.modern())
        p.setFont(f)
        txt = self.text() + (f" {self.label}" if self.label else "")
        tw = p.fontMetrics().horizontalAdvance(txt)
        text_left = mx + tw + 14 > w           # no room right of the triangle: write it on the left
        p.setPen(QPen(ink, 1))
        p.drawPolygon(QPolygonF([QPointF(mx - 5, cy + 5), QPointF(mx + 5, cy + 5), QPointF(mx, cy - 5)]))
        tx = mx - 7 - tw if text_left else mx + 7
        p.drawText(QPointF(tx, cy + p.fontMetrics().ascent() / 2.0 - 1), txt)
