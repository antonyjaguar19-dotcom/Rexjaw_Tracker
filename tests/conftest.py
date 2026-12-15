import os
import sys
import threading
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    # Keep tests away from the artist's real preferences and autosaves.
    import tempfile

    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp(prefix="rexjaw_test_cfg_")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_hidden_errors(request):
    """Qt goes on after an error in a button or a timer, and so does a thread: the
    test would pass with the error on the console only. Make it fail instead.
    (The sweep in tests/qa has an error trap of its own.)"""
    if "qa" in request.node.path.parts:
        yield
        return
    seen: list[str] = []
    before = sys.excepthook, threading.excepthook
    sys.excepthook = lambda *e: seen.append("".join(traceback.format_exception(*e)))
    threading.excepthook = lambda a: seen.append(
        "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))
    yield
    sys.excepthook, threading.excepthook = before
    if seen:
        pytest.fail("errors in Qt callbacks or threads:\n" + "\n".join(seen), pytrace=False)


@pytest.fixture(autouse=True, scope="module")
def _no_waiting_message_boxes(request):
    """A question nobody answers would stop the run for good. Fail the test that asks
    it. (Tests that expect one set their answer; tests/qa closes them by itself.)"""
    try:
        from PySide6.QtWidgets import QMessageBox
    except ImportError:
        QMessageBox = None
    if QMessageBox is None or "qa" in request.path.parts:
        yield
        return

    def unexpected(kind):
        def box(_parent=None, title="", text="", *_a, **_k):
            raise AssertionError(f"unexpected QMessageBox.{kind}: {title}: {text}")
        return box

    with pytest.MonkeyPatch.context() as m:
        for kind in ("question", "critical", "warning", "information"):
            m.setattr(QMessageBox, kind, unexpected(kind))
        yield


@pytest.fixture(autouse=True)
def _free_closed_windows():
    """Delete the main windows a test made and closed. Closing only hides a
    window: its hundreds of widgets (every menu is a top-level widget) would
    stay, and each later theme change and window would get slower. Windows of
    module-wide fixtures exist before the test starts and are left alone."""
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QMainWindow

        from rexjaw.ui.qt_safe import top_level_widgets
    except ImportError:
        yield
        return

    def windows():
        return [w for w in top_level_widgets() if isinstance(w, QMainWindow)]

    before = {id(w) for w in windows()}
    yield
    gone = [w for w in windows() if id(w) not in before and w.isHidden()]
    for w in gone:
        w.deleteLater()
    if gone:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def pytest_sessionfinish(session, exitstatus):
    """Delete every widget left before Python shuts down: Qt objects freed in
    no particular order at interpreter exit can crash the process after all
    tests passed."""
    try:
        import gc

        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication

        from rexjaw.ui.qt_safe import top_level_widgets
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    for w in top_level_widgets():
        try:
            w.hide()
            w.deleteLater()
        except RuntimeError:
            pass
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()
