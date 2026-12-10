import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    # Keep tests away from the artist's real preferences and autosaves.
    import tempfile

    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp(prefix="rexjaw_test_cfg_")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _free_closed_windows():
    """Delete the main windows a test made and closed. Closing only hides a
    window: its hundreds of widgets (every menu is a top-level widget) would
    stay, and each later theme change and window would get slower. Windows of
    module-wide fixtures exist before the test starts and are left alone."""
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication, QMainWindow
    except ImportError:
        yield
        return

    def windows():
        app = QApplication.instance()
        return [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)] if app is not None else []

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
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    for w in app.topLevelWidgets():
        try:
            w.hide()
            w.deleteLater()
        except RuntimeError:
            pass
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()
