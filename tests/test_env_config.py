"""Environments > Configure Environments (rexjaw.ui.env_config)."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402


@pytest.fixture()
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    QApplication.instance() or QApplication([])
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys(), load_extensions=False)
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_configure_environments_add_startup_delete(win):
    from rexjaw.ui.env_config import STARTUP, EnvironmentsDialog

    d = EnvironmentsDialog(win)
    labels = [d.list.item(i).text() for i in range(d.list.count())]
    assert "Basic" in labels and "Lineup" in labels
    d.name.setText("Mine")
    d.add()
    assert "Mine" in win.layouts.saved and d.current() == "Mine"
    d.make_startup()
    assert win.prefs.startup_environment == "Mine"
    assert d.list.currentItem().text() == "Mine" + STARTUP
    d.delete()
    assert "Mine" not in win.layouts.saved and win.prefs.startup_environment == ""
    assert win.reg["env.configure"] in win.env_menu.actions()


def test_add_asks_before_replacing(win, monkeypatch):
    from rexjaw.ui.env_config import EnvironmentsDialog

    d = EnvironmentsDialog(win)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a) or QMessageBox.No)
    d.name.setText("Lineup")                 # a built-in's label
    d.add()
    assert asked and "Lineup" not in win.layouts.saved
