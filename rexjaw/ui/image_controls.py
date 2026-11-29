"""Image controls: viewing and tracking aids for the active camera.

Sliders preview live in the viewport; the value is committed (one undo step)
when the slider is released or a number is typed.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.scene import CHANNELS, Camera

# attr, label, min, max, default, slider steps per unit
_SLIDERS = (
    ("ic_exposure", "Exposure (stops)", -8.0, 8.0, 0.0, 100),
    ("ic_gamma", "Gamma", 0.2, 4.0, 1.0, 100),
    ("ic_contrast", "Contrast", 0.0, 4.0, 1.0, 100),
    ("ic_saturation", "Saturation", 0.0, 4.0, 1.0, 100),
    ("ic_sharpen", "Sharpen", 0.0, 2.0, 0.0, 100),
)


class _SliderRow(QWidget):
    def __init__(self, lo: float, hi: float, scale: int, preview: Callable[[float], None],
                 commit: Callable[[float], None]):
        super().__init__()
        self.scale = scale
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(lo * scale), int(hi * scale))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(2)
        self.spin.setSingleStep(1.0 / scale * 5)
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(70)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(lambda v: (self._show_spin(v / scale), preview(v / scale)))
        self.slider.sliderReleased.connect(lambda: commit(self.slider.value() / scale))
        self.spin.valueChanged.connect(lambda v: (self._show_slider(v), commit(v)))

    def _show_spin(self, v: float) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)

    def _show_slider(self, v: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * self.scale)))
        self.slider.blockSignals(False)

    def show(self, v: float) -> None:  # noqa: A003 - widget API name kept on purpose
        self._show_spin(v)
        self._show_slider(v)
        super().show()


class ImageControlsPanel(QWidget):
    preview = Signal(dict)   # live values while dragging

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.camera_id = ""
        self.rows: dict[str, _SliderRow] = {}
        self._live: dict = {}
        form = QFormLayout()
        for attr, label, lo, hi, _d, scale in _SLIDERS:
            row = _SliderRow(lo, hi, scale,
                             lambda v, a=attr: self._preview(a, v),
                             lambda v, a=attr: self._commit(a, v))
            self.rows[attr] = row
            form.addRow(label, row)
        self.channel = QComboBox()
        self.channel.addItems([c.capitalize() if c != "rgb" else "RGB" for c in CHANNELS])
        self.channel.activated.connect(lambda i: self._commit("ic_channel", CHANNELS[i]))
        self.invert = QCheckBox()
        self.invert.toggled.connect(lambda v: self._commit("ic_invert", bool(v)))
        form.addRow("Channel", self.channel)
        form.addRow("Invert", self.invert)
        reset = QPushButton("Reset all")
        reset.clicked.connect(self._reset)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(reset)
        lay.addStretch(1)
        session.subscribe(self.refresh)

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
        return {s.name: getattr(cam, s.name) for s in cam.ATTRS if s.name.startswith("ic_")}

    def refresh(self) -> None:
        cam = self.camera()
        self.setEnabled(cam is not None)
        if cam is None:
            return
        self._live = {}
        for attr, row in self.rows.items():
            row.show(getattr(cam, attr))
        self.channel.blockSignals(True)
        self.channel.setCurrentIndex(CHANNELS.index(cam.ic_channel))
        self.channel.blockSignals(False)
        self.invert.blockSignals(True)
        self.invert.setChecked(cam.ic_invert)
        self.invert.blockSignals(False)

    def _preview(self, attr: str, value: float) -> None:
        self._live[attr] = value
        self.preview.emit({**self.values(), **self._live})

    def _commit(self, attr: str, value) -> None:
        cam = self.camera()
        self._live.pop(attr, None)
        if cam is not None and getattr(cam, attr) != value:
            self.session.set_attr(cam.id, attr, value)

    def _reset(self) -> None:
        cam = self.camera()
        if cam is None:
            return
        defaults = Camera()
        edits = [(cam.id, s.name, getattr(defaults, s.name)) for s in cam.ATTRS
                 if s.name.startswith("ic_") and getattr(cam, s.name) != getattr(defaults, s.name)]
        if edits:
            self.session.set_attrs(edits, "Reset image controls")
