"""The frame deck along the bottom of the window, laid out as in 3DEqualizer:

    |<   Key-   -1   [frame]   ...... time deck ......   Play >   +1   Key+   >|

Large italic lettering on flat cells. The time deck in the middle is the
scrubber (and shows where a shot is weak, see rexjaw.ui.time_deck). Looping,
real time or every frame, the proxy size and the playback range are in the
Playback menu (``menu_actions``), as in 3DE.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QToolButton,
    QWidget,
)

from rexjaw.ui import theme
from rexjaw.ui.playback import PlaybackController
from rexjaw.ui.time_deck import TimeDeck

PROXY_CHOICES = (("Full size", 1), ("Half size", 2), ("Quarter size", 4))
SPEED_CHOICES = (("12.5 %", 0.125), ("25 %", 0.25), ("50 %", 0.5), ("100 %", 1.0), ("Fullspeed", 0.0))
HEIGHT = 64


def deck_font(size: float = 19.0):
    f = theme.ui_font(size)
    f.setItalic(True)
    return f


class DeckButton(QToolButton):
    """One cell of the deck: big italic text, a dark line on its right."""

    def __init__(self, text: str, tip: str, slot, width: int):
        super().__init__()
        self.setText(text)
        self.setToolTip(tip)
        self.setFixedSize(width, HEIGHT)
        self.setFocusPolicy(Qt.NoFocus)
        self.setObjectName("deckButton")
        self.setFont(deck_font())
        self.clicked.connect(slot)


class FrameBox(QSpinBox):
    """The current frame, large, on a warm dark cell; type a frame and press Enter."""

    def __init__(self):
        super().__init__()
        self.setObjectName("deckFrame")
        self.setRange(-10_000_000, 10_000_000)
        self.setKeyboardTracking(False)
        self.setButtonSymbols(QSpinBox.NoButtons)
        self.setAlignment(Qt.AlignCenter)
        self.setFont(deck_font(24))
        self.setFixedSize(112, HEIGHT)
        self.setFrame(False)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.lineEdit().setGeometry(self.rect())    # a style sheet must not squeeze the digits

    offset = 0      # shown number - frame: the camera's First Frame is Frame (Attribute Editor)

    def textFromValue(self, v: int) -> str:
        return str(int(v) + self.offset)

    def valueFromText(self, text: str) -> int:
        try:
            return int(text.strip()) - self.offset
        except ValueError:
            return self.value()

    def validate(self, text, pos):
        from PySide6.QtGui import QValidator

        t = text.strip()
        ok = t in ("", "-") or t.lstrip("-").isdigit()
        return (QValidator.Acceptable if ok and t not in ("", "-") else
                QValidator.Intermediate if ok else QValidator.Invalid, text, pos)


class RangeDialog(QDialog):
    """Playback > Adjust Playback Range."""

    def __init__(self, ctrl: PlaybackController, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Adjust Playback Range")
        self.first, self.last = QSpinBox(), QSpinBox()
        for b, v in ((self.first, ctrl.first), (self.last, ctrl.last)):
            b.setRange(-10_000_000, 10_000_000)
            b.setValue(v)
            b.setMinimumWidth(90)
        form = QFormLayout(self)
        form.addRow("First frame", self.first)
        form.addRow("Last frame", self.last)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)


class PlaybackBar(QWidget):
    proxy_changed = Signal(int)

    def __init__(self, ctrl: PlaybackController, parent=None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.key_jump = None           # set by the window: step -> jump to the previous / next key
        self.full_range = None         # set by the window: () -> (first, last) of the shot
        self._proxy = 1
        self.setObjectName("deckBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(HEIGHT)

        self.b_first = DeckButton("|<", "First frame (Home)", lambda: ctrl.seek(ctrl.first), 64)
        self.b_key_prev = DeckButton("Key-", "Previous key of the selected points", lambda: self._key(-1), 82)
        self.b_prev = DeckButton("-1", "Previous frame (Left)", lambda: ctrl.step(-1), 70)
        self.frame_box = FrameBox()
        self.frame_box.valueChanged.connect(ctrl.seek)
        self.strip = TimeDeck()            # scrubber, coverage and deviation in one
        self.strip.seek.connect(ctrl.seek)
        self.b_play = DeckButton("Play >", "Play (Space); Shift+Space plays backwards", lambda: ctrl.toggle(1), 104)
        self.b_back = self.b_play          # one button, as in 3DE; the action still plays backwards
        self.b_next = DeckButton("+1", "Next frame (Right)", lambda: ctrl.step(1), 70)
        self.b_key_next = DeckButton("Key+", "Next key of the selected points", lambda: self._key(1), 82)
        self.b_last = DeckButton(">|", "Last frame (End)", lambda: ctrl.seek(ctrl.last), 64)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        for w in (self.b_first, self.b_key_prev, self.b_prev, self.frame_box):
            lay.addWidget(w)
        lay.addWidget(self.strip, 1, Qt.AlignVCenter)
        for w in (self.b_play, self.b_next, self.b_key_next, self.b_last):
            lay.addWidget(w)

        # Playback menu entries (3DE keeps these in the menu, not on the deck)
        self.play_mode_group = QActionGroup(self)
        self.a_once = QAction("Play Once", self, checkable=True)
        self.a_loop = QAction("Loop", self, checkable=True)
        self.a_swing = QAction("Swing", self, checkable=True)
        for a in (self.a_once, self.a_loop, self.a_swing):
            self.play_mode_group.addAction(a)
        if ctrl.swing:
            self.a_swing.setChecked(True)
        elif ctrl.loop:
            self.a_loop.setChecked(True)
        else:
            self.a_once.setChecked(True)
        self.a_once.toggled.connect(lambda on: on and self._set_play_mode("once"))
        self.a_loop.toggled.connect(lambda on: on and self._set_play_mode("loop"))
        self.a_swing.toggled.connect(lambda on: on and self._set_play_mode("swing"))
        self.speed_group = QActionGroup(self)
        self.speed_actions: list[QAction] = []
        for label, factor in SPEED_CHOICES:
            a = QAction(label, self, checkable=True)
            a.setChecked(factor == 1.0)
            a.toggled.connect(lambda on, f=factor: on and self.ctrl.set_speed(f))
            self.speed_group.addAction(a)
            self.speed_actions.append(a)
        self.proxy_group = QActionGroup(self)
        self.proxy_actions: list[QAction] = []
        for label, factor in PROXY_CHOICES:
            a = QAction(label, self, checkable=True)
            a.setChecked(factor == 1)
            a.toggled.connect(lambda on, f=factor: on and self.set_proxy(f))
            self.proxy_group.addAction(a)
            self.proxy_actions.append(a)
        self.a_range = QAction("Adjust Playback Range...", self)
        self.a_range.setObjectName("play.adjust_range")
        self.a_range.triggered.connect(self.adjust_range)
        self.a_reset_range = QAction("Reset Playback Range...", self)
        self.a_reset_range.setObjectName("play.reset_range")
        self.a_reset_range.triggered.connect(self.reset_range)
        self.fps_label = QLabel("")

        ctrl.frame_changed.connect(self._on_frame)
        ctrl.range_changed.connect(self._on_range)
        ctrl.playing_changed.connect(self._on_playing)
        ctrl.fps_measured.connect(lambda f: self.fps_label.setText(f"{f:.1f} fps"))
        self._on_range(ctrl.first, ctrl.last)
        self._on_frame(ctrl.frame)

    # ------------------------------------------------------------ menu entries

    def bind_range_actions(self, adjust_act: QAction, reset_act: QAction) -> None:
        self.a_range = adjust_act
        self.a_reset_range = reset_act

    def fill_menu(self, menu) -> None:
        """Playback mode, speed and range entries for the Playback menu."""
        mode = menu.addMenu("Playback Mode")
        mode.addAction(self.a_once)
        mode.addAction(self.a_loop)
        mode.addAction(self.a_swing)
        speed = menu.addMenu("Playback Speed")
        for a in self.speed_actions:
            speed.addAction(a)
        menu.addSeparator()
        menu.addAction(self.a_range)
        menu.addAction(self.a_reset_range)

    def fill_proxy_menu(self, menu) -> None:
        """RexJaw-only proxy size submenu placed at the bottom of Playback."""
        size = menu.addMenu("Playback Size")
        for a in self.proxy_actions:
            size.addAction(a)

    def set_proxy(self, factor: int) -> None:
        if factor != self._proxy:
            self._proxy = int(factor)
            for a, (_l, f) in zip(self.proxy_actions, PROXY_CHOICES):
                a.setChecked(f == factor)
            self.proxy_changed.emit(self._proxy)

    @property
    def proxy_factor(self) -> int:
        return self._proxy

    def adjust_range(self) -> None:
        d = RangeDialog(self.ctrl, self.window())
        if d.exec() == QDialog.Accepted:
            self.ctrl.set_range(d.first.value(), d.last.value())

    def _set_play_mode(self, mode: str) -> None:
        self.ctrl.loop = mode == "loop"
        self.ctrl.swing = mode == "swing"

    def reset_range(self) -> None:
        if self.full_range is not None:
            first, last = self.full_range()
            self.ctrl.set_range(first, last)
            win = self.window()
            if hasattr(win, "statusBar"):
                win.statusBar().showMessage(f"Playback range: {first}..{last}", 4000)

    # ------------------------------------------------------------------ deck

    def _key(self, step: int) -> None:
        if self.key_jump is not None:
            self.key_jump(step)

    def _on_frame(self, f: int) -> None:
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(f)
        self.frame_box.blockSignals(False)
        self.strip.set_frame(f)

    def _on_range(self, first: int, last: int) -> None:
        # The frame box only accepts frames in the range (QA m13).
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(first, last)
        self.frame_box.setValue(min(max(self.ctrl.frame, first), last))
        self.frame_box.blockSignals(False)
        self.strip.set_state(first, last, self.strip.cached)

    def _on_playing(self, playing: bool) -> None:
        self.b_play.setText("Stop" if playing else "Play >")
        if not playing:
            self.fps_label.setText("")
