"""2D viewport. Phase 0 placeholder; Phase 1 replaces it with the OpenGL plate view."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel


class Viewport2D(QLabel):
    def __init__(self, parent=None):
        super().__init__("2D viewport\n(plate playback arrives in Phase 1)", parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 200)
        self.setStyleSheet("background: #141618; color: #5d636a; font-size: 15px;")
