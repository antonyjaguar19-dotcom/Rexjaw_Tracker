"""Entry point: python -m rexjaw"""
from __future__ import annotations

import logging
import sys
import time

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QtMsgType, Signal, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QMessageBox

from rexjaw import show_fatal
from rexjaw.core import diagnostics
from rexjaw.core.autosave import AutosaveSession, Recoverable
from rexjaw.core.config import Prefs
from rexjaw.ui import theme
from rexjaw.ui.main_window import MainWindow
from rexjaw.ui.viewport import set_default_gl_format

log = logging.getLogger("rexjaw")


def _ask_recovery(win: MainWindow, rec: Recoverable) -> str:
    """"recover", "later" or "delete". Closing the question deletes nothing."""
    src = rec.original or "an unsaved project"
    try:
        when = time.strftime("%d %B, %H:%M", time.localtime(rec.autosave.stat().st_mtime))
    except OSError:
        when = "an unknown time"
    box = QMessageBox(QMessageBox.Question, "Recover work",
                      f"RexJaw Tracker closed unexpectedly while working on {src}.\n\n"
                      f"Recover the version saved automatically on {when}?", parent=win)
    yes = box.addButton("Recover", QMessageBox.AcceptRole)
    later = box.addButton("Ask Next Time", QMessageBox.RejectRole)
    delete = box.addButton("Delete It", QMessageBox.DestructiveRole)
    box.setDefaultButton(yes)
    box.setEscapeButton(later)
    box.exec()
    clicked = box.clickedButton()
    box.deleteLater()
    return "recover" if clicked is yes else "delete" if clicked is delete else "later"


def offer_recovery(win: MainWindow) -> bool:
    """Offer the work of crashed sessions, newest first; True when one was recovered."""
    for rec in AutosaveSession.find_recoverable():
        answer = _ask_recovery(win, rec)
        if answer == "later":
            return False
        if answer == "delete":
            rec.discard()
            continue
        try:
            win.session.adopt(rec.load(), rec.original or None, dirty=True)
        except (OSError, ValueError, KeyError) as exc:
            log.error("Recovery failed: %s", exc)
            QMessageBox.critical(win, "Recovery failed", f"{exc}\n\nThe file is kept: {rec.autosave}")
            continue
        log.warning("Recovered %s - save it to keep it", rec.original or "an unsaved project")
        if win.autosave_now():        # the old copy goes only when this session has one of its own
            rec.discard()
        return True
    return False


class _Notice(QObject):
    """Brings errors of any thread to the window."""

    happened = Signal(str)

    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.win = win
        self.happened.connect(self._show)

    def _show(self, text: str) -> None:
        self.win.statusBar().showMessage(f"Something went wrong: {text}  (the Log panel has the details)", 15000)


_QT_LEVELS = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO,
              QtMsgType.QtWarningMsg: logging.WARNING, QtMsgType.QtCriticalMsg: logging.ERROR,
              QtMsgType.QtFatalMsg: logging.CRITICAL}


def _qt_message(kind, _context, message) -> None:
    logging.getLogger("qt").log(_QT_LEVELS.get(kind, logging.WARNING), "%s", message)


def _first_words(win: MainWindow, recovered: bool) -> None:
    """What the artist should know before starting to work."""
    missing = diagnostics.missing_native()
    if missing:
        text = "The C++ core is not built: tracking, lenses and solving work, but much slower"
        log.warning("%s (missing: %s). Build it with: %s", text, ", ".join(missing), diagnostics.BUILD_HINT)
        win.statusBar().showMessage(f"{text}. See the Log panel.", 15000)
    reports = diagnostics.crash_reports()
    for p in reports:
        log.warning("RexJaw did not end normally. Report: %s", p)
    if reports and not recovered:
        win.statusBar().showMessage("RexJaw did not end normally last time. The Log panel names the report.", 12000)


def _run(argv: list[str], hooks: diagnostics.ErrorHooks) -> int:
    set_default_gl_format()
    app = QApplication(argv)
    app.setApplicationName("RexJaw Tracker")
    qInstallMessageHandler(_qt_message)
    try:
        for line in diagnostics.system_report().splitlines():
            log.info("%s", line)
        prefs = Prefs.load()
        theme.apply(app, prefs.ui_theme)
        win = MainWindow(prefs)
        hooks.tell = _Notice(win).happened.emit
        win.show()
        _first_words(win, offer_recovery(win))
        if len(argv) > 1 and argv[1].lower().endswith(".rjt"):
            win.file_open(argv[1])
        code = app.exec()
        hooks.tell = None
        # the window goes while Qt is complete, not at some point of Python's own end
        win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        return code
    finally:
        qInstallMessageHandler(None)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    session_log = diagnostics.start()
    hooks = diagnostics.ErrorHooks()
    hooks.install()
    try:
        return _run(argv, hooks)
    except Exception as exc:           # the window could not be built
        log.critical("RexJaw could not start", exc_info=True)
        show_fatal("RexJaw Tracker could not start",
                   f"{type(exc).__name__}: {exc}"
                   + (f"\n\nDetails are in\n{session_log.path}" if session_log is not None else ""))
        return 1
    finally:
        hooks.uninstall()
        if session_log is not None:
            session_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
