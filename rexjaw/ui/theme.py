"""RexJaw Tracker look: a neutral dark theme with one warm accent."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#e8a33d"
BG = "#232629"
PANEL = "#2c3034"
BASE = "#1c1f22"
TEXT = "#d9dcdf"
MUTED = "#8b9197"


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base, QColor(BASE))
    pal.setColor(QPalette.AlternateBase, QColor(PANEL))
    pal.setColor(QPalette.ToolTipBase, QColor(PANEL))
    pal.setColor(QPalette.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.Text, QColor(TEXT))
    pal.setColor(QPalette.Button, QColor(PANEL))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("#151515"))
    pal.setColor(QPalette.PlaceholderText, QColor(MUTED))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(MUTED))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(MUTED))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(MUTED))
    app.setPalette(pal)
    app.setStyleSheet(
        f"""
        QDockWidget::title {{ background: {PANEL}; padding: 4px 8px; }}
        QToolBar {{ border: none; spacing: 4px; }}
        QStatusBar {{ color: {MUTED}; }}
        QGroupBox {{ border: 1px solid #3a3f44; border-radius: 4px; margin-top: 10px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {MUTED}; }}
        """
    )
