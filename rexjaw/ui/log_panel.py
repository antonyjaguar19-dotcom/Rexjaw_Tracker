"""Log window: warnings, errors and reports from every part of the app."""
from __future__ import annotations

import logging
import time

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

_COLORS = {logging.WARNING: "#e8a33d", logging.ERROR: "#e5534b", logging.CRITICAL: "#e5534b"}


class _Bridge(QObject):
    line = Signal(str)


class _QtHandler(logging.Handler):
    def __init__(self, bridge: _Bridge):
        super().__init__()
        self.bridge = bridge

    def emit(self, record: logging.LogRecord) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        color = _COLORS.get(record.levelno, "#d9dcdf")
        msg = self.format(record).replace("&", "&amp;").replace("<", "&lt;")
        self.bridge.line.emit(f'<span style="color:{color}">{stamp}  {record.levelname:<7} {msg}</span>')


class LogPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(5000)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.view.clear)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        lay.addWidget(clear)
        self._bridge = _Bridge()
        self._bridge.line.connect(self.view.appendHtml)
        self.handler = _QtHandler(self._bridge)
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        logger = logging.getLogger("rexjaw")
        if logger.level == logging.NOTSET or logger.level > logging.INFO:
            logger.setLevel(logging.INFO)
        logger.addHandler(self.handler)

    def detach(self) -> None:
        logging.getLogger("rexjaw").removeHandler(self.handler)
