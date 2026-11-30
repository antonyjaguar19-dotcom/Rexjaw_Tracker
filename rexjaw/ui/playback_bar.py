"""Playback bar: transport buttons, frame field, in/out range, cache strip."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw.ui.playback import PlaybackController

PROXY_CHOICES = (("Full", 1), ("Half", 2), ("Quarter", 4))


class CacheStrip(QWidget):
    """Thin bar showing which frames of the range are decoded."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(4)
        self.first, self.last = 1, 100
        self.cached: set[int] = set()

    def set_state(self, first: int, last: int, cached: set[int]) -> None:
        self.first, self.last, self.cached = first, last, cached
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(45, 49, 53))
        n = max(1, self.last - self.first + 1)
        w = self.width() / n
        col = QColor(232, 163, 61)
        for f in self.cached:
            if self.first <= f <= self.last:
                p.fillRect(QRectF((f - self.first) * w, 0, max(1.0, w), self.height()), col)


class PlaybackBar(QWidget):
    proxy_changed = Signal(int)

    def __init__(self, ctrl: PlaybackController, parent=None):
        super().__init__(parent)
        self.ctrl = ctrl

        def btn(text: str, tip: str, slot) -> QToolButton:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(slot)
            return b

        self.b_first = btn("|<", "First frame", lambda: ctrl.seek(ctrl.first))
        self.b_prev = btn("<", "Previous frame", lambda: ctrl.step(-1))
        self.b_back = btn("<<", "Play backwards", lambda: ctrl.toggle(-1))
        self.b_play = btn(">>", "Play", lambda: ctrl.toggle(1))
        self.b_next = btn(">", "Next frame", lambda: ctrl.step(1))
        self.b_last = btn(">|", "Last frame", lambda: ctrl.seek(ctrl.last))

        self.frame_box = QSpinBox()
        self.frame_box.setRange(-10_000_000, 10_000_000)
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.valueChanged.connect(ctrl.seek)
        self.in_box = QSpinBox()
        self.out_box = QSpinBox()
        for b in (self.in_box, self.out_box):
            b.setRange(-10_000_000, 10_000_000)
            b.setKeyboardTracking(False)
            # the +-10,000,000 range alone asks for twice the width a frame needs (QA m6)
            b.setMinimumWidth(72)
        self.in_box.valueChanged.connect(lambda v: ctrl.set_range(v, max(v, ctrl.last)))
        self.out_box.valueChanged.connect(lambda v: ctrl.set_range(min(v, ctrl.first), v))

        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(ctrl.seek)
        self.strip = CacheStrip()

        self.loop = QCheckBox("Loop")
        self.loop.setChecked(ctrl.loop)
        self.loop.toggled.connect(lambda v: setattr(ctrl, "loop", v))
        self.mode = QComboBox()
        self.mode.addItems(["Real time", "Every frame"])
        self.mode.currentIndexChanged.connect(lambda i: setattr(ctrl, "realtime", i == 0))
        self.proxy = QComboBox()
        for label, factor in PROXY_CHOICES:
            self.proxy.addItem(label, factor)
        self.proxy.currentIndexChanged.connect(lambda _i: self.proxy_changed.emit(self.proxy.currentData()))
        self.fps_label = QLabel("")
        self.fps_label.setMinimumWidth(80)

        top = QHBoxLayout()
        top.setContentsMargins(6, 2, 6, 0)
        for w in (self.b_first, self.b_prev, self.b_back, self.b_play, self.b_next, self.b_last):
            top.addWidget(w)
        top.addWidget(QLabel("Frame"))
        top.addWidget(self.frame_box)
        top.addSpacing(12)
        top.addWidget(QLabel("In"))
        top.addWidget(self.in_box)
        top.addWidget(QLabel("Out"))
        top.addWidget(self.out_box)
        top.addStretch(1)
        top.addWidget(self.loop)
        top.addWidget(self.mode)
        top.addWidget(QLabel("Proxy"))
        top.addWidget(self.proxy)
        top.addWidget(self.fps_label)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(1)
        lay.addLayout(top)
        lay.addWidget(self.slider)
        lay.addWidget(self.strip)

        ctrl.frame_changed.connect(self._on_frame)
        ctrl.range_changed.connect(self._on_range)
        ctrl.playing_changed.connect(self._on_playing)
        ctrl.fps_measured.connect(lambda f: self.fps_label.setText(f"{f:.1f} fps"))
        self._on_range(ctrl.first, ctrl.last)
        self._on_frame(ctrl.frame)

    def _on_frame(self, f: int) -> None:
        for w in (self.frame_box, self.slider):
            w.blockSignals(True)
            w.setValue(f)
            w.blockSignals(False)

    def _on_range(self, first: int, last: int) -> None:
        for w, v in ((self.in_box, first), (self.out_box, last)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        # The frame box only accepts frames in the range (QA m13: 999999 stayed
        # in the box while the last frame was shown).
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(first, last)
        self.frame_box.setValue(min(max(self.ctrl.frame, first), last))
        self.frame_box.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(first, last)
        self.slider.blockSignals(False)
        self.strip.set_state(first, last, self.strip.cached)

    def _on_playing(self, playing: bool) -> None:
        self.b_play.setText("||" if playing and self.ctrl.direction > 0 else ">>")
        self.b_back.setText("||" if playing and self.ctrl.direction < 0 else "<<")
        if not playing:
            self.fps_label.setText("")

    @property
    def proxy_factor(self) -> int:
        return int(self.proxy.currentData())
