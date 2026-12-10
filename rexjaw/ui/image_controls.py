"""Image controls: viewing and tracking aids for the active camera.

Laid out as 3DEqualizer's Image Controls window: one wide switch turns them all
on or off, then sections of full-width sliders, each with its name written
inside next to its value (``0.5467 Gamma``). Double-click a slider to type a
value.

Sliders preview live in the viewport; the value is committed (one undo step)
when the slider is released or a value is typed.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.scene import CHANNELS, Camera
from rexjaw.ui.delta_slider import DeltaSlider

# attr, label, min, max, default, slider steps per unit
_SLIDERS = (
    ("ic_exposure", "Exposure (stops)", -8.0, 8.0, 0.0, 100),
    ("ic_gamma", "Gamma", 0.2, 4.0, 1.0, 100),
    ("ic_contrast", "Contrast", 0.0, 4.0, 1.0, 100),
    ("ic_saturation", "Saturation", 0.0, 4.0, 1.0, 100),
    ("ic_sharpen", "Sharpen", 0.0, 2.0, 0.0, 100),
)
# 3DE's sections: title, attributes
_SECTIONS = (
    ("Color Controls", ("ic_exposure", "ic_gamma", "ic_contrast", "ic_saturation")),
    ("Blur/Sharpen", ("ic_sharpen",)),
)


class _SliderRow(QWidget):
    """One image control: 3DE's full-width slider with its name inside (drag:
    live preview, commit on release). ``spin`` holds the same value for code
    and tests that type a number."""

    def __init__(self, lo: float, hi: float, scale: int, preview: Callable[[float], None],
                 commit: Callable[[float], None], label: str = ""):
        super().__init__()
        self.scale = scale
        self.slider = DeltaSlider(lo, hi, 4 if hi - lo <= 4 else 2, label=label)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(4)
        self.spin.setSingleStep(1.0 / scale * 5)
        self.spin.setKeyboardTracking(False)
        self.spin.hide()                       # 3DE types into the slider (double-click)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.moved.connect(lambda v: (self._show_spin(v), preview(v)))
        self.slider.committed.connect(lambda v: (self._show_spin(v), commit(v)))
        self.spin.valueChanged.connect(lambda v: (self._show_slider(v), commit(v)))

    def _show_spin(self, v: float) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)

    def _show_slider(self, v: float) -> None:
        self.slider.setValue(v)

    def show(self, v: float) -> None:  # noqa: A003 - widget API name kept on purpose
        self._show_spin(v)
        self._show_slider(v)
        super().show()


def _section_title(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("icSection")
    lab.setAlignment(Qt.AlignCenter)
    return lab


class ImageControlsPanel(QWidget):
    preview = Signal(dict)   # live values while dragging

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.camera_id = ""
        self.rows: dict[str, _SliderRow] = {}
        self._live: dict = {}
        # top: 3DE's wide "Image Controls Enabled" switch and Reset All
        self.enabled = QPushButton("Image Controls Enabled")
        self.enabled.setObjectName("wideToggle")
        self.enabled.setCheckable(True)
        self.enabled.setChecked(True)
        self.enabled.setToolTip("Show the plate with or without the image controls (I)")
        reset = QPushButton("Reset All")
        reset.setToolTip("Every image control back to its neutral value")
        reset.clicked.connect(self._reset)
        top = QHBoxLayout()
        top.addWidget(self.enabled, 1)
        top.addWidget(reset)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)
        lay.addLayout(top)
        labels = {a: lab for a, lab, *_r in _SLIDERS}
        for title, attrs in _SECTIONS:
            lay.addSpacing(6)
            lay.addWidget(_section_title(title))
            for attr in attrs:
                lo, hi, scale = next((lo, hi, sc) for a, _l, lo, hi, _d, sc in _SLIDERS if a == attr)
                row = _SliderRow(lo, hi, scale,
                                 lambda v, a=attr: self._preview(a, v),
                                 lambda v, a=attr: self._commit(a, v), labels[attr])
                self.rows[attr] = row
                lay.addWidget(row)
        lay.addSpacing(6)
        lay.addWidget(_section_title("Channel"))
        self.channel = QComboBox()
        self.channel.addItems([c.capitalize() if c != "rgb" else "RGB" for c in CHANNELS])
        self.channel.activated.connect(lambda i: self._commit("ic_channel", CHANNELS[i]))
        self.invert = QCheckBox("Invert")
        self.invert.toggled.connect(lambda v: self._commit("ic_invert", bool(v)))
        row = QHBoxLayout()
        row.addWidget(self.channel, 1)
        row.addWidget(self.invert)
        lay.addLayout(row)
        lay.addStretch(1)
        session.subscribe(self.refresh)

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
