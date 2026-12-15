"""Log window: warnings, errors and reports from every part of the app."""
from __future__ import annotations

import logging
import time

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

_COLORS = {logging.WARNING: "#f0cf4a", logging.ERROR: "#e0604e", logging.CRITICAL: "#e0604e"}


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
        if "\n" in msg:                    # a traceback: keep its lines and indents
            msg = msg.replace("  ", "&nbsp; ").replace("\n", "<br>")
        self.bridge.line.emit(f'<span style="color:{color}">{stamp}  {record.levelname:<7} {msg}</span>')


class LogPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(5000)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.view.clear)
        folder = QPushButton("Open Log Folder")
        folder.setToolTip("The log files of the last sessions and the reports of crashes")
        folder.clicked.connect(self._open_folder)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        row = QHBoxLayout()
        row.addWidget(clear)
        row.addWidget(folder)
        lay.addLayout(row)
        self._bridge = _Bridge()
        self._bridge.line.connect(self.view.appendHtml)
        self.handler = _QtHandler(self._bridge)
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        logger = logging.getLogger("rexjaw")
        if logger.level == logging.NOTSET or logger.level > logging.INFO:
            logger.setLevel(logging.INFO)
        logger.addHandler(self.handler)

    def _open_folder(self) -> None:
        from rexjaw.core.diagnostics import logs_dir

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir())))

    def detach(self) -> None:
        logging.getLogger("rexjaw").removeHandler(self.handler)
