"""Number and text boxes that change the project only when the artist means it.

Qt reports "editing finished" whenever a box loses the focus, also when nobody
typed in it. Committing then rounds a solved value to the decimals on show, and
when the selection, the camera or the frame changed meanwhile it gives one object
the value of another. ``Typed`` tells what was typed from what the box was given.

The wheel turns the number box or menu that happens to be under the mouse while
a panel scrolls. ``wheel_scrolls`` leaves it to the panel.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QWidget


class Typed:
    """One box (text, number or notes) and whether something was typed in it."""

    def __init__(self, box: QWidget):
        self.box = box
        self.of: Any = None            # what the text belongs to: a camera, a frame, a project
        self._edited = False
        self._shown = self.now()
        line = box.lineEdit() if isinstance(box, QAbstractSpinBox) else box
        if isinstance(line, QLineEdit):
            line.textEdited.connect(self._keyed)

    def _keyed(self, _text: str) -> None:
        # Also when it is the text on show: typing 35 over a solved 35.0004 means 35.
        # A text that is no number is put back by the box, so it does not count.
        self._edited = self.box.hasAcceptableInput()

    def now(self) -> Any:
        b = self.box
        if isinstance(b, QPlainTextEdit):
            return b.toPlainText()
        return b.text() if isinstance(b, QLineEdit) else b.value()

    def changed(self) -> bool:
        return self._edited or self.now() != self._shown

    def settle(self) -> None:
        """What the box holds now counts as shown: it is not typed, or it was dealt with."""
        self._edited = False
        self._shown = self.now()

    def show_text(self, text: str, of: Any = None) -> None:
        """Give a text box its text, unless one is being typed for the same object."""
        if self.box.hasFocus() and of == self.of and self.changed():
            return
        self.of = of
        if self.now() != text:
            self.box.setPlainText(text) if isinstance(self.box, QPlainTextEdit) else self.box.setText(text)
        self.settle()


class _WheelToPanel(QObject):
    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() == QEvent.Wheel and not (isinstance(obj, QAbstractSpinBox) and obj.hasFocus()):
            ev.ignore()                # goes on to the panel, which scrolls
            return True
        return False


_WHEEL = _WheelToPanel()


def wheel_scrolls(panel: QWidget) -> None:
    """The wheel over ``panel`` scrolls it; only a number box clicked before still turns."""
    kinds = (QAbstractSpinBox, QComboBox)
    for b in [panel] if isinstance(panel, kinds) else [b for k in kinds for b in panel.findChildren(k)]:
        if b.focusPolicy() == Qt.WheelFocus:
            b.setFocusPolicy(Qt.StrongFocus)       # else the wheel gives it the focus first
        b.installEventFilter(_WHEEL)               # Qt keeps one, however often it is installed
