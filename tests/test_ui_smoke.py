"""Main window builds offscreen and its actions drive the session."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_window_create_edit_undo(app, tmp_path):
    win = MainWindow(Prefs(), Hotkeys())
    s = win.session
    win.reg["create.lens"].trigger()
    win.reg["create.camera"].trigger()
    win.reg["create.group_camera"].trigger()
    win.reg["create.point"].trigger()
    assert len(s.project.cameras) == 1
    assert s.project.cameras[0].lens_id == s.project.lenses[0].id
    assert s.project.groups[0].camera_id == s.project.cameras[0].id
    assert len(s.project.groups[0].points) == 1
    assert "*" in win.windowTitle()

    # Attribute editor follows the browser selection and commits edits.
    cam = s.project.cameras[0]
    win.browser.select([cam.id])
    assert win.attrs.title.text() == cam.name
    win.attrs._commit("fps", 25.0)
    assert cam.fps == 25.0

    win.reg["edit.undo"].trigger()
    assert cam.fps == 24.0
    win.reg["edit.redo"].trigger()
    assert cam.fps == 25.0

    win.browser.select([cam.id])
    win.reg["edit.delete"].trigger()
    assert s.project.cameras == []
    assert s.project.groups[0].camera_id == ""

    assert win._save_to(tmp_path / "ui.rjt")
    assert "*" not in win.windowTitle()
    win.close()


def test_layouts_switch_and_save(app):
    win = MainWindow(Prefs(), Hotkeys())
    win.layouts.apply("Lineup")
    assert win.dock_browser.isHidden()
    win.layouts.apply("Solving")
    assert not win.dock_log.isHidden()
    win.layouts.save_current("Mine")
    assert "Mine" in win.layouts.names()
    win.session.undo_stack.set_clean()
    win.close()


def test_hotkey_conflicts_detected():
    hk = Hotkeys({"file.new": "Ctrl+S"})
    assert "ctrl+s" in hk.conflicts(["file.new", "file.save"])
