"""A short message shown over the views, so a hint like "select a point first"
is seen where the artist is looking instead of only in the status bar.

Every status bar message is mirrored: commands keep calling
statusBar().showMessage() and the toast follows it. It fades after a few
seconds, never takes focus and lets mouse clicks through."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QMainWindow

from rexjaw.ui import theme

# messages that only report the state the window is already showing
QUIET = ("Ready",)


class Toast(QLabel):
    def __init__(self, window: QMainWindow):
        super().__init__(window)
        self.window_ = window
        self.setObjectName("toast")
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignCenter)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._edge = ""
        self.effect = QGraphicsOpacityEffect(self)
        self.effect.setOpacity(1.0)
        self.setGraphicsEffect(self.effect)
        self.fade = QPropertyAnimation(self.effect, b"opacity", self)
        self.fade.setDuration(450)
        self.fade.setEasingCurve(QEasingCurve.InQuad)
        self.fade.finished.connect(self._faded)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._fade_out)
        self.enabled = True
        self.hide()
        window.statusBar().messageChanged.connect(self.show_text)
        window.installEventFilter(self)

    def show_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text or not self.enabled or text in QUIET or not self.window_.isVisible():
            return
        self.fade.stop()
        self.effect.setOpacity(1.0)
        edge = theme.ACCENT_UI if theme.modern() else "#e8a33a"
        if edge != self._edge:                     # first time, or the look changed
            self._edge = edge
            self.setStyleSheet("QLabel#toast { background: rgba(28, 28, 28, 225); color: #f2f2f2;"
                               f" border: 1px solid {edge}; border-radius: 6px; padding: 8px 16px; }}")
        self.setText(text)
        self._place()
        self.show()
        self.raise_()
        self.timer.start(max(2500, min(7000, 1800 + 45 * len(text))))

    def _place(self) -> None:
        w = self.window_
        cw = w.centralWidget()
        area = cw.geometry() if cw is not None and cw.isVisible() else w.rect()
        width = min(max(260, area.width() // 2), 720)
        self.setFixedWidth(width)
        self.adjustSize()
        # top centre, under the pane's menu bar: never over the view's button rows
        self.move(area.center().x() - width // 2, area.top() + 36)

    def _fade_out(self) -> None:
        self.fade.setStartValue(self.effect.opacity())
        self.fade.setEndValue(0.0)
        self.fade.start()

    def _faded(self) -> None:
        if self.effect.opacity() <= 0.01:
            self.hide()

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self.window_ and ev.type() == QEvent.Resize and self.isVisible():
            self._place()
        return False
