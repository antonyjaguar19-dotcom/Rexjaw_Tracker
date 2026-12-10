"""Entry point: python -m rexjaw"""
from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from rexjaw.core.autosave import AutosaveSession
from rexjaw.core.config import Prefs
from rexjaw.ui import theme
from rexjaw.ui.main_window import MainWindow
from rexjaw.ui.viewport import set_default_gl_format


def offer_recovery(win: MainWindow) -> None:
    for rec in AutosaveSession.find_recoverable():
        src = rec.original or "an unsaved project"
        r = QMessageBox.question(
            win, "Recover work",
            f"RexJaw Tracker closed unexpectedly while working on {src}.\n\n"
            "Recover the autosaved version?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if r == QMessageBox.Yes:
            try:
                win.session.adopt(rec.load(), rec.original or None, dirty=True)
                logging.getLogger("rexjaw").warning("Recovered autosave of %s - save it to keep it", src)
            except (OSError, ValueError, KeyError) as exc:
                QMessageBox.critical(win, "Recovery failed", str(exc))
                continue
        rec.discard()
        break  # one recovery per start; older autosaves stay for next time


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    set_default_gl_format()
    app = QApplication(argv)
    app.setApplicationName("RexJaw Tracker")
    prefs = Prefs.load()
    theme.apply(app, prefs.ui_theme)
    win = MainWindow(prefs)
    win.show()
    offer_recovery(win)
    if len(argv) > 1 and argv[1].lower().endswith(".rjt"):
        win.file_open(argv[1])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
