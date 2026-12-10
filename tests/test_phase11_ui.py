"""Pipeline UI: export and render dialogs, script editor, custom tools menu."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs, config_dir  # noqa: E402
from rexjaw.core.export.demo import solved_shot  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app, tmp_path):
    solved_shot(tmp_path, n_frames=3)
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.session.open(tmp_path / "shot.rjt")
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_hotkeys_and_menus(win):
    keys = {a: win.reg[a].shortcut().toString() for a in (
        "pipeline.export", "pipeline.export_again", "pipeline.export_tracks", "pipeline.render_ud",
        "pipeline.render_playblast", "pipeline.script_editor", "pipeline.run_script")}
    assert keys == {"pipeline.export": "Ctrl+Alt+P", "pipeline.export_again": "Ctrl+Shift+E",
                    "pipeline.export_tracks": "Ctrl+Alt+E", "pipeline.render_ud": "Ctrl+R",
                    "pipeline.render_playblast": "Ctrl+Shift+R", "pipeline.script_editor": "F9",
                    "pipeline.run_script": "Shift+F9"}
    assert win.render_menu.title() == "&Render"
    labels = [a.text() for a in win.export_menu.actions()]
    assert "Maya ASCII (.ma)..." in labels and "Scene &Export..." in labels


def test_export_dialog_writes_and_verifies(win, tmp_path):
    from rexjaw.ui.extensions.pipeline_export import open_dialog, repeat_last

    dlg = open_dialog(win, "nuke")
    dlg.path.setText(str(tmp_path / "ui.nk"))
    dlg.verify.setChecked(True)
    res = dlg.do_export()
    assert res and (tmp_path / "ui.nk").is_file()
    assert "Verified" in dlg.report.text()
    (tmp_path / "ui.nk").unlink()
    assert repeat_last(win) and (tmp_path / "ui.nk").is_file()
    dlg.close()


def test_render_dialog_runs_in_background_and_cancels(win, tmp_path):
    from rexjaw.ui.extensions.pipeline_render import open_dialog

    dlg = open_dialog(win, "ud")
    dlg.output.setText(str(tmp_path / "r" / "ud.####.exr"))
    dlg.start(wait=True)
    assert dlg.error is None and len(dlg.result.files) == 3
    dlg.set_kind("playblast")
    dlg.output.setText(str(tmp_path / "r" / "pb.####.jpg"))
    dlg.start()
    dlg.cancel()
    dlg.job.wait()
    assert dlg.result is not None or dlg.error is not None
    dlg.close()


def test_script_editor_and_custom_tools(win, tmp_path):
    st = win.extensions["pipeline_script"]
    ed = st["editor"]
    assert ed.run("x = len(session.project.cameras)\nx + 1")
    assert "2" in ed.output.toPlainText()
    assert not ed.run("raise ValueError('boom')")
    assert "ValueError: boom" in ed.output.toPlainText()
    ed.code.setPlainText("session.set_attr(project.cameras[0].id, 'fps', 25.0)")
    ed.run()
    assert win.session.project.cameras[0].fps == 25.0
    win.session.undo()
    assert win.session.project.cameras[0].fps == 24.0

    tool = config_dir() / "tools" / "rename_cam.py"
    tool.write_text('"""Rename the first camera."""\nTOOL_NAME = "Rename Camera"\n'
                    "session.set_attr(project.cameras[0].id, 'name', 'hero')\n")
    menu = win.extensions["pipeline_tools"]["menu"]
    menu.aboutToShow.emit()
    act = next(a for a in menu.actions() if a.text() == "Rename Camera")
    assert act.statusTip() == "Rename the first camera."
    act.trigger()
    assert win.session.project.cameras[0].name == "hero"
    tool.unlink()


def test_python_console_line(win):
    ed = win.extensions["pipeline_script"]["editor"] if "pipeline_script" in win.extensions else None
    if ed is None:
        import pytest

        pytest.skip("script extension not loaded")
    ed.output.clear()
    ed.prompt.setText("1 + 2")
    assert ed.run_line()
    assert ">>> 1 + 2" in ed.output.toPlainText() and "3" in ed.output.toPlainText()
    assert ed.prompt.text() == "" and ed.history[-1] == "1 + 2"
