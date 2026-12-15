"""Image controls: viewing and tracking aids for the active camera.

Laid out as 3DEqualizer's Image Controls window, top to bottom:

* the wide "Image Controls Enabled" switch, the preset menu and Reset All;
* Chroma Key (not in RexJaw yet: shown greyed in its place);
* Curves: a tone curve (click to add a point, drag to move it, right-click or
  Delete to remove it), with its own Edit and View menus;
* Color Controls: Gamma, Red, Green, Blue, Brightness, Contrast, Saturation;
* Blur/Sharpen: one slider, right sharpens, left blurs.

Every section has its own "... Enabled" switch and Reset button, as in 3DE.
RexJaw's own controls (Exposure, Channel, Invert) sit below a line at the
bottom.

Sliders preview live in the viewport; the value is committed (one undo step)
when the slider is released or a value is typed. What the controls do is in
``rexjaw.core.image_controls``; the tracker sees the same image.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenuBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.ui import theme
from rexjaw.core import image_controls as IC
from rexjaw.core.scene import CHANNELS, Camera
from rexjaw.ui.delta_slider import DeltaSlider
from rexjaw.ui.fields import wheel_scrolls

NOT_YET = "Not in RexJaw yet"

# attr, label, min, max (as shown), shown offset (stored = shown + offset)
_COLOR = (
    ("ic_gamma", "Gamma", 0.05, 4.0, 0.0),
    ("ic_red", "Red", -1.0, 1.0, 0.0),
    ("ic_green", "Green", -1.0, 1.0, 0.0),
    ("ic_blue", "Blue", -1.0, 1.0, 0.0),
    ("ic_brightness", "Brightness", -1.0, 1.0, 0.0),
    ("ic_contrast", "Contrast", -1.0, 3.0, 1.0),        # 3DE shows contrast and saturation around 0
    ("ic_saturation", "Saturation", -1.0, 3.0, 1.0),
)
_SHARPEN = ("ic_sharpen", "3x3 Sharpen", -1.0, 2.0, 0.0)
_EXTRA = (("ic_exposure", "Exposure (stops)", -8.0, 8.0, 0.0),)
SECTION_KEYS = {
    "chroma": ("ic_chroma_on", ("ic_chroma", "ic_chroma_tol", "ic_chroma_invert", "ic_chroma_contrast")),
    "curves": ("ic_curves_on", ("ic_curve",)),
    "color": ("ic_color_on", tuple(a for a, *_r in _COLOR)),
    "blur": ("ic_blur_on", ("ic_sharpen",)),
}


class _SliderRow(QWidget):
    """One image control: 3DE's full-width slider with its name inside (drag:
    live preview, commit on release). ``spin`` holds the same value for code
    and tests that type a number. Values are shown as stored minus ``offset``."""

    def __init__(self, lo: float, hi: float, preview: Callable[[float], None],
                 commit: Callable[[float], None], label: str = "", offset: float = 0.0):
        super().__init__()
        self.offset = offset
        self.slider = DeltaSlider(lo, hi, 4, label=label)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo + offset, hi + offset)
        self.spin.setDecimals(4)
        self.spin.setSingleStep(0.05)
        self.spin.setKeyboardTracking(False)
        self.spin.hide()                       # 3DE types into the slider (double-click)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.moved.connect(lambda v: (self._show_spin(v + offset), preview(v + offset)))
        self.slider.committed.connect(lambda v: (self._show_spin(v + offset), commit(v + offset)))
        self.spin.valueChanged.connect(lambda v: (self._show_slider(v), commit(v)))

    def _show_spin(self, v: float) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)

    def _show_slider(self, v: float) -> None:
        self.slider.setValue(v - self.offset)

    def show(self, v: float) -> None:  # noqa: A003 - widget API name kept on purpose
        self._show_spin(v)
        self._show_slider(v)
        super().show()


class CurveEdit(QWidget):
    """The Curves section's tone curve: input 0..1 across, output 0..1 up.

    Click on the curve area to add a point, drag a point to move it (the end
    points only up and down), right-click a point or press Delete to remove the
    selected one. ``moved`` while dragging, ``committed`` on release, both with
    the curve as text (``rexjaw.core.image_controls.curve_text``)."""

    moved = Signal(str)
    committed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = IC.parse_curve("")
        self.selected: int | None = None
        self._drag: int | None = None
        self.show_grid = True
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setToolTip("Tone curve: click to add a point, drag to move, right-click or Delete removes it")

    # mapping
    def _plot(self) -> QRectF:
        return QRectF(self.rect()).adjusted(30, 8, -8, -18)

    def to_widget(self, x: float, y: float) -> QPointF:
        r = self._plot()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def to_curve(self, pos: QPointF) -> tuple[float, float]:
        r = self._plot()
        x = (pos.x() - r.left()) / max(1.0, r.width())
        y = (r.bottom() - pos.y()) / max(1.0, r.height())
        return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))

    def set_text(self, text: str) -> None:
        if self._drag is None:
            self.points = IC.parse_curve(text)
            if self.selected is not None and self.selected >= len(self.points):
                self.selected = None
            self.update()

    def text(self) -> str:
        return IC.curve_text(self.points)

    def _hit(self, pos: QPointF) -> int | None:
        best, bd = None, 8.0
        for i, (x, y) in enumerate(self.points):
            p = self.to_widget(x, y)
            d = ((p.x() - pos.x()) ** 2 + (p.y() - pos.y()) ** 2) ** 0.5
            if d <= bd:
                best, bd = i, d
        return best

    def delete_selected(self) -> None:
        i = self.selected
        if i is None or i in (0, len(self.points) - 1):
            return
        self.points = np.delete(self.points, i, axis=0)
        self.selected = None
        self.update()
        self.committed.emit(self.text())

    def reset(self) -> None:
        self.points = IC.parse_curve("")
        self.selected = None
        self.update()
        self.committed.emit("")

    # events
    def mousePressEvent(self, e) -> None:
        if not self.isEnabled():
            return
        pos = e.position()
        i = self._hit(pos)
        if e.button() == Qt.RightButton:
            if i is not None:
                self.selected = i
                self.delete_selected()
            return
        if e.button() != Qt.LeftButton:
            return
        if i is None and len(self.points) < IC.MAX_CURVE_POINTS:
            x, y = self.to_curve(pos)
            if 0.0 < x < 1.0:
                pts = np.vstack([self.points, [x, y]])
                order = np.argsort(pts[:, 0], kind="stable")
                self.points = pts[order]
                i = int(np.nonzero(order == len(pts) - 1)[0][0])
        self.selected = i
        self._drag = i
        self.update()
        if i is not None:
            self.moved.emit(self.text())

    def mouseMoveEvent(self, e) -> None:
        i = self._drag
        if i is None:
            return
        x, y = self.to_curve(e.position())
        n = len(self.points)
        if i == 0:
            x = 0.0
        elif i == n - 1:
            x = 1.0
        else:                            # stays between its neighbours
            x = min(max(x, self.points[i - 1, 0] + 1e-3), self.points[i + 1, 0] - 1e-3)
        self.points[i] = (x, y)
        self.update()
        self.moved.emit(self.text())

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is None:
            return
        self._drag = None
        self.committed.emit(self.text())

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
            return
        super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(58, 58, 58))
        r = self._plot()
        if self.show_grid:
            p.setPen(QPen(QColor(78, 78, 78), 1))
            for k in range(11):
                x = r.left() + r.width() * k / 10
                y = r.top() + r.height() * k / 10
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QColor(150, 150, 150))
        for k in (0, 5, 10):
            v = k / 10
            p.drawText(QPointF(2, r.bottom() - r.height() * v + 4), f"{v:.2f}")
            p.drawText(QPointF(r.left() + r.width() * v - 10, r.bottom() + 14), f"{v:.2f}")
        on = self.isEnabled()
        p.setPen(QPen(QColor(225, 225, 225) if on else QColor(120, 120, 120), 1.2))
        pts = [self.to_widget(x, y) for x, y in self.points]
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        for i, q in enumerate(pts):
            p.setBrush(QColor(235, 235, 235) if i != self.selected
                       else QColor(theme.ACCENT_UI) if theme.modern() else QColor(255, 160, 40))
            p.drawEllipse(q, 3, 3)


class _Section(QWidget):
    """A 3DE Image Controls section head: the wide "... Enabled" switch, Reset."""

    def __init__(self, title: str, panel: "ImageControlsPanel", key: str | None):
        super().__init__()
        self.key = key
        self.switch = QPushButton(f"{title} Enabled")
        self.switch.setObjectName("wideToggle")
        self.switch.setCheckable(True)
        self.reset = QPushButton("Reset")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.addStretch(1)
        lay.addWidget(self.switch, 4)
        lay.addStretch(1)
        lay.addWidget(self.reset)
        if key is None:                       # a section RexJaw does not have yet
            for b in (self.switch, self.reset):
                b.setEnabled(False)
                b.setToolTip(NOT_YET)
            return
        on_attr = SECTION_KEYS[key][0]
        self.switch.toggled.connect(lambda v: panel._commit(on_attr, bool(v)))
        self.reset.clicked.connect(lambda: panel.reset_section(key))
        self.reset.setToolTip(f"{title} back to neutral values")


def _rule() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setObjectName("icRule")
    return f


class ImageControlsPanel(QWidget):
    preview = Signal(dict)   # live values while dragging

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.camera_id = ""
        self.rows: dict[str, _SliderRow] = {}
        self.sections: dict[str, _Section] = {}
        self.pending: list[QWidget] = []
        self._live: dict = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)
        # top: 3DE's wide "Image Controls Enabled" switch, the preset menu and Reset All
        self.enabled = QPushButton("Image Controls Enabled")
        self.enabled.setObjectName("wideToggle")
        self.enabled.setCheckable(True)
        self.enabled.setChecked(True)
        self.enabled.setToolTip("Show the plate with or without the image controls (I)")
        self.preset = QToolButton()
        self.preset.setText("Preset #1")
        self.preset.setToolTip("Image control presets: store this camera's controls, or recall them")
        self.preset.setPopupMode(QToolButton.InstantPopup)
        self.preset.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._preset_menu()
        self.actions = None          # the main window's action registry (Pick + / Pick -)
        reset = QPushButton("Reset All")
        reset.setToolTip("Every image control back to its neutral value")
        reset.clicked.connect(self._reset)
        top = QHBoxLayout()
        top.addWidget(self.enabled, 3)
        top.addWidget(self.preset, 2)
        top.addWidget(reset)
        lay.addLayout(top)

        # Chroma Key: colours picked on the plate (Pick + / Pick -) turn the image into a key
        sec = _Section("Chroma Key", self, "chroma")
        self.sections["chroma"] = sec
        lay.addWidget(sec)
        chroma = QHBoxLayout()
        self.chroma_cube = QLabel()
        self.chroma_cube.setMinimumHeight(90)
        self.chroma_cube.setStyleSheet("background: black;")
        self.chroma_cube.setToolTip("The picked colours: + on top, - below")
        chroma.addWidget(self.chroma_cube, 1)
        col = QVBoxLayout()
        self.chroma_buttons = {}
        for t, slot in (("Pick +", lambda: self._pick(1)), ("Pick -", lambda: self._pick(-1)),
                        ("Undo", self._chroma_undo), ("Mask", None)):
            b = QPushButton(t)
            if slot is None:
                b.setCheckable(True)
                b.setToolTip("Invert the key: picked colours black, the rest white")
                b.toggled.connect(lambda v: self._commit("ic_chroma_invert", bool(v)))
            else:
                b.clicked.connect(slot)
            self.chroma_buttons[t] = b
            col.addWidget(b)
        self.chroma_buttons["Pick +"].setToolTip("Click colours on the plate to key in")
        self.chroma_buttons["Pick -"].setToolTip("Click colours on the plate to leave out of the key")
        self.chroma_buttons["Undo"].setToolTip("Take the last picked colour away")
        col.addStretch(1)
        chroma.addLayout(col)
        lay.addLayout(chroma)
        self.chroma_sliders = {}
        for t, attr, lo, hi in (("Range", "ic_chroma_tol", 0.001, 1.0), ("Contrast", "ic_chroma_contrast", 0.0, 1.0)):
            s = DeltaSlider(lo, hi, 4, label=t)
            s.committed.connect(lambda v, a=attr: self._commit(a, float(v)))
            self.chroma_sliders[attr] = s
            lay.addWidget(s)
        lay.addWidget(_rule())

        # Curves
        sec = _Section("Curves", self, "curves")
        self.sections["curves"] = sec
        lay.addWidget(sec)
        self.curve = CurveEdit()
        bar = QMenuBar()
        bar.setNativeMenuBar(False)
        edit = bar.addMenu("Edit")
        self.curve_reset = QAction("Reset Curve", self)
        self.curve_reset.triggered.connect(self.curve.reset)
        self.curve_delete = QAction("Delete Selected Point", self)
        self.curve_delete.triggered.connect(self.curve.delete_selected)
        edit.addActions([self.curve_reset, self.curve_delete])
        view = bar.addMenu("View")
        self.curve_grid = QAction("Show Grid", self, checkable=True, checked=True)
        self.curve_grid.toggled.connect(lambda v: (setattr(self.curve, "show_grid", v), self.curve.update()))
        view.addAction(self.curve_grid)
        lay.addWidget(bar)
        lay.addWidget(self.curve, 1)
        self.curve.moved.connect(lambda t: self._preview("ic_curve", t))
        self.curve.committed.connect(lambda t: self._commit("ic_curve", t))

        # Color Controls
        sec = _Section("Color Controls", self, "color")
        self.sections["color"] = sec
        lay.addWidget(sec)
        for attr, label, lo, hi, off in _COLOR:
            lay.addWidget(self._slider(attr, label, lo, hi, off))

        # Blur/Sharpen
        sec = _Section("Blur/Sharpen", self, "blur")
        self.sections["blur"] = sec
        lay.addWidget(sec)
        attr, label, lo, hi, off = _SHARPEN
        lay.addWidget(self._slider(attr, label, lo, hi, off))
        self.rows[attr].slider.moved.connect(self._sharpen_label)

        # RexJaw's own controls, below a line
        lay.addSpacing(8)
        lay.addWidget(_rule())
        for attr, label, lo, hi, off in _EXTRA:
            lay.addWidget(self._slider(attr, label, lo, hi, off))
        self.channel = QComboBox()
        self.channel.addItems([c.capitalize() if c != "rgb" else "RGB" for c in CHANNELS])
        self.channel.activated.connect(lambda i: self._commit("ic_channel", CHANNELS[i]))
        self.channel.setToolTip("Channel shown and tracked")
        self.invert = QCheckBox("Invert")
        self.invert.toggled.connect(lambda v: self._commit("ic_invert", bool(v)))
        row = QHBoxLayout()
        row.addWidget(QLabel("Channel"))
        row.addWidget(self.channel, 1)
        row.addWidget(self.invert)
        lay.addLayout(row)
        lay.addStretch(1)
        wheel_scrolls(body)
        session.subscribe(self.refresh)

    def _slider(self, attr, label, lo, hi, off) -> _SliderRow:
        row = _SliderRow(lo, hi, lambda v, a=attr: self._preview(a, v), lambda v, a=attr: self._commit(a, v),
                         label, off)
        self.rows[attr] = row
        return row

    def _sharpen_label(self, v: float) -> None:
        s = self.rows["ic_sharpen"].slider
        s.label = "3x3 Blur" if v < 0 else "3x3 Sharpen"
        s.update()

    def bind_switch(self, action) -> None:
        """The wide switch and the window's View > Image Controls Enabled (I) are one."""
        self.enabled.setChecked(action.isChecked())
        self.enabled.toggled.connect(lambda on: action.isChecked() != on and action.trigger())
        action.toggled.connect(lambda on: self.enabled.isChecked() != on and self.enabled.setChecked(on))

    def camera(self) -> Camera | None:
        node = self.session.project.try_find(self.camera_id) if self.camera_id else None
        return node if isinstance(node, Camera) else None

    def set_camera(self, camera_id: str) -> None:
        self.camera_id = camera_id
        self.refresh()

    def values(self) -> dict:
        cam = self.camera()
        if cam is None:
            return {}
        from rexjaw.core import image_controls as IC

        v = {s.name: getattr(cam, s.name) for s in cam.ATTRS if s.name.startswith("ic_")}
        pb = getattr(self, "playback", None)          # set by the main window
        if pb is not None and IC.animated(cam):          # Image Controls Animation Tool keys
            v.update({k: x for k, x in IC.at_frame(cam, pb.frame).items() if k in IC.ANIMATABLE})
        return v

    def refresh(self) -> None:
        cam = self.camera()
        self.setEnabled(cam is not None)
        if cam is None:
            return
        self._live = {}
        for attr, row in self.rows.items():
            row.show(getattr(cam, attr))
        self._sharpen_label(cam.ic_sharpen)
        self.curve.set_text(cam.ic_curve)
        for key, (on_attr, attrs) in SECTION_KEYS.items():
            sec = self.sections[key]
            on = bool(getattr(cam, on_attr))
            sec.switch.blockSignals(True)
            sec.switch.setChecked(on)
            sec.switch.blockSignals(False)
        self.channel.blockSignals(True)
        self.channel.setCurrentIndex(CHANNELS.index(cam.ic_channel))
        self.channel.blockSignals(False)
        self.invert.blockSignals(True)
        self.invert.setChecked(cam.ic_invert)
        self.invert.blockSignals(False)
        self._show_chroma(cam)

    # ------------------------------------------------------------ chroma key

    def _pick(self, sign: int) -> None:
        aid = "mt.pick_plus" if sign > 0 else "mt.pick_minus"
        act = self.actions.get(aid) if self.actions is not None else None
        if act is not None:
            act.trigger()

    def _chroma_undo(self) -> None:
        from rexjaw.core import image_controls as IC

        cam = self.camera()
        if cam is None or not cam.ic_chroma:
            return
        picks = IC.parse_chroma(cam.ic_chroma)[:-1]
        self.session.set_attr(cam.id, "ic_chroma", IC.chroma_text(picks))

    def _show_chroma(self, cam) -> None:
        from rexjaw.core import image_controls as IC

        picks = IC.parse_chroma(cam.ic_chroma)
        plus = [c for s, c in picks if s > 0] or [(0.0, 0.0, 0.0)]
        minus = [c for s, c in picks if s < 0]
        stops = []
        allc = plus + minus
        for k, c in enumerate(allc):
            col = "rgb({},{},{})".format(*(int(max(0.0, min(1.0, v)) * 255) for v in c))
            stops.append(f"stop:{k / max(1, len(allc))} {col}, stop:{(k + 1) / len(allc) - 1e-4} {col}")
        self.chroma_cube.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:0, y2:1, " +
                                       ", ".join(stops) + ");")
        b = self.chroma_buttons["Mask"]
        b.blockSignals(True)
        b.setChecked(bool(cam.ic_chroma_invert))
        b.blockSignals(False)
        for attr, s in self.chroma_sliders.items():
            s.blockSignals(True)
            s.setValue(float(getattr(cam, attr)))
            s.blockSignals(False)

    # ------------------------------------------------------------ presets

    PRESETS = 4

    def _preset_menu(self) -> None:
        from PySide6.QtWidgets import QMenu

        m = QMenu(self.preset)
        for k in range(1, self.PRESETS + 1):
            sub = m.addMenu(f"Preset #{k}")
            sub.addAction("Recall", lambda k=k: self.recall_preset(k))
            sub.addAction("Store", lambda k=k: self.store_preset(k))
        self.preset.setMenu(m)

    def _preset_keys(self, cam) -> list[str]:
        return [s.name for s in cam.ATTRS if s.name.startswith("ic_") and s.name not in ("ic_enabled",)]

    def store_preset(self, k: int) -> None:
        from rexjaw.core.commands import SetData

        cam = self.camera()
        if cam is None:
            return
        p = self.session.project
        ex = dict(p.extra)
        presets = dict(ex.get("ic_presets", {}))
        presets[str(k)] = {n: getattr(cam, n) for n in self._preset_keys(cam)}
        ex["ic_presets"] = presets
        self.session.batch(f"Store image controls preset #{k}", [SetData(p.id, "extra", ex, "Image controls preset")])
        self.preset.setText(f"Preset #{k}")

    def recall_preset(self, k: int) -> bool:
        cam = self.camera()
        pre = self.session.project.extra.get("ic_presets", {}).get(str(k)) if cam is not None else None
        if not pre:
            return False
        edits = [(cam.id, n, v) for n, v in pre.items() if hasattr(cam, n) and getattr(cam, n) != v]
        if edits:
            self.session.set_attrs(edits, f"Recall image controls preset #{k}")
        self.preset.setText(f"Preset #{k}")
        return True

    def _preview(self, attr: str, value) -> None:
        self._live[attr] = value
        self.preview.emit({**self.values(), **self._live})

    def _commit(self, attr: str, value) -> None:
        cam = self.camera()
        self._live.pop(attr, None)
        if cam is not None and getattr(cam, attr) != value:
            self.session.set_attr(cam.id, attr, value)

    def _reset_attrs(self, names, label: str) -> None:
        cam = self.camera()
        if cam is None:
            return
        defaults = Camera()
        edits = [(cam.id, n, getattr(defaults, n)) for n in names if getattr(cam, n) != getattr(defaults, n)]
        if edits:
            self.session.set_attrs(edits, label)

    def reset_section(self, key: str) -> None:
        """A section's Reset: its values back to neutral (its switch stays)."""
        self._reset_attrs(SECTION_KEYS[key][1], "Reset image controls")

    def _reset(self) -> None:
        cam = self.camera()
        if cam is None:
            return
        self._reset_attrs([s.name for s in cam.ATTRS if s.name.startswith("ic_")], "Reset image controls")
