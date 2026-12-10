"""Phase 4 of the 3DE look: rootframes, Add Pane, Project Notes, menu painting."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.scene import NO_FRAME  # noqa: E402


def test_root_rows_follow_the_camera_rootframes():
    from rexjaw.core.solve.api import SolveOptions
    from rexjaw.core.solve.build import build_problem
    from rexjaw.core.solve.pipeline import _root_rows
    from tests.phase9_util import solved_shot

    s, _t, cam, _p = solved_shot(n_frames=12)
    b = build_problem(s.project, SolveOptions())
    assert _root_rows(b, 0) is None                    # automatic
    cam.rootframe_a, cam.rootframe_b = 2, 9
    c = b.problem.cams[0]
    rows = _root_rows(b, 0)
    assert rows is not None
    assert [int(c.frames[r - c.row0]) for r in rows] == [2, 9]
    cam.rootframe_b = 2                                 # the same frame twice: automatic
    assert _root_rows(b, 0) is None
    cam.rootframe_b = 999                               # not a tracked frame: automatic
    assert _root_rows(b, 0) is None


@pytest.fixture()
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    QApplication.instance() or QApplication([])
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_rootframe_actions(win):
    cam = win.session.add_camera()
    win.set_active_camera(cam.id)
    win.playback.seek(cam.first_frame + 3)
    win.reg["frames.root_a"].trigger()
    assert cam.rootframe_a == cam.first_frame + 3
    win.playback.seek(cam.first_frame + 7)
    win.reg["frames.root_b"].trigger()
    win.reg["frames.jump_root_a"].trigger()
    assert win.playback.frame == cam.first_frame + 3
    win.reg["frames.root_clear"].trigger()
    assert cam.rootframe_a == cam.rootframe_b == NO_FRAME
    win.session.undo()                                   # one undo step brings both back
    assert cam.rootframe_a == cam.first_frame + 3 and cam.rootframe_b == cam.first_frame + 7


def test_add_pane_steps_through_the_layouts(win):
    va = win.view_area
    va.set_layout("single")
    win._add_pane(True, "perspective")
    assert va.layout_name == "side" and va.panes[1].kind == "perspective"
    win._add_pane(True, "top")
    assert va.layout_name == "quad" and va.panes[3].kind == "top"
    win._add_pane(False, "front")                        # four already: nothing changes
    assert va.layout_name == "quad"


def test_project_notes_commit_on_focus_out(win):
    ae = win.attrs
    ae.show_kind("project")
    ae.notes.setPlainText("shot notes")
    ae._commit_notes()
    assert win.session.project.notes == "shot notes"
    win.session.undo()
    assert win.session.project.notes != "shot notes"


def test_menu_look_marks_and_shortcuts(win):
    from rexjaw.ui import menu_look

    m = QMenu()
    a = m.addAction("Run")
    assert not menu_look.is_orange(a)
    menu_look.orange(a)
    assert menu_look.is_orange(a)
    menu_look.orange(m)
    assert menu_look.is_orange(m.menuAction())
    assert menu_look.shortcut_text(win.reg["solve.run"]) == "(Alt+C)"
    assert menu_look.shortcut_text(a) == ""
    # painting a menu and the menu bar must not fail (the Studio look paints them by hand)
    m.addSeparator()
    sub = m.addMenu("More")
    sub.addAction("x")
    chk = m.addAction("On")
    chk.setCheckable(True)
    chk.setChecked(True)
    m.show()
    m.repaint()
    win.main_menu.repaint()
    m.hide()
    assert menu_look.is_orange(win.reg["adjust.open"]) if "adjust.open" in win.reg.actions else True


def test_f_toggles_full_screen(win):
    va = win.view_area
    va.set_layout("side")
    win.show()
    shown = {d.objectName() for d in win.docks if d.isVisible()}
    assert win.reg["view.fullscreen"].shortcut().toString() == "Ctrl+F"
    assert win.reg["view.fit"].shortcut().toString() == "H"
    win.reg["view.fullscreen"].trigger()
    assert win.isFullScreen() and va.layout_name == "single"
    assert not any(d.isVisible() and not d.isFloating() for d in win.docks)
    win.reg["view.fullscreen"].trigger()
    assert not win.isFullScreen() and va.layout_name == "side"
    assert {d.objectName() for d in win.docks if d.isVisible()} == shown
    assert not win.reg["view.fullscreen"].isChecked()
