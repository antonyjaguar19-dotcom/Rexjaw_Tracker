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
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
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
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.layouts.apply("Lineup")
    assert not win.dock_browser.isHidden()     # the left column stays in every environment
    assert win.dock_log.isHidden()
    win.layouts.apply("Solving")
    assert not win.dock_log.isHidden()
    win.layouts.save_current("Mine")
    assert "Mine" in win.layouts.names()
    win.session.undo_stack.set_clean()
    win.close()


def test_footage_panel_sets_camera_and_shows_frames(app, tmp_path):
    import numpy as np

    from rexjaw.core import image_io

    for f in (11, 12, 14):
        image_io.write(str(tmp_path / f"sh.{f:04d}.exr"), np.full((8, 16, 4), 0.5, np.float32))
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s = win.session
    cam = s.add_camera()
    win.set_active_camera(cam.id)
    win.footage._set_footage(str(tmp_path / "sh.0012.exr"))
    assert (cam.first_frame, cam.last_frame) == (11, 14)
    assert (cam.width, cam.height) == (16, 8)
    assert cam.footage.endswith("sh.####.exr")
    assert cam.input_colorspace == "Linear Rec.709 (sRGB)"
    assert (win.playback.first, win.playback.last) == (11, 14)
    assert win._layer_choices(cam) == [("RGBA", "0:")]
    assert win.plates.frame_blocking(cam, 12) is not None
    assert win.plates.is_missing(cam, 13)
    s.undo()  # one step undoes footage, range and colour space
    assert cam.footage == "" and cam.last_frame == 100
    s.undo_stack.set_clean()
    win.close()


def test_browse_with_no_camera_creates_one(app, tmp_path):
    import numpy as np

    from rexjaw.core import image_io

    image_io.write(str(tmp_path / "a.0001.exr"), np.full((4, 4, 4), 0.5, np.float32))
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    assert win.session.project.cameras == []
    assert win.footage.isEnabled()
    win.footage._set_footage(str(tmp_path / "a.0001.exr"))
    cams = win.session.project.cameras
    assert len(cams) == 1 and cams[0].footage.endswith("a.####.exr")
    assert win.camera_id == cams[0].id and len(win.session.project.lenses) == 1
    assert "file.import_footage" in win.reg.actions
    win.session.undo_stack.set_clean()
    win.close()


def test_extensions_load_and_register(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    assert isinstance(win.extensions, dict)
    win.close()


def test_hotkey_conflicts_detected():
    hk = Hotkeys({"file.new": "Ctrl+S"})
    assert "ctrl+s" in hk.conflicts(["file.new", "file.save"])
