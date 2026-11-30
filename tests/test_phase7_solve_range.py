"""The Solver panel's frame range is the project's solve range (timeline), both ways."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.curves.ranges import KEY, set_solve_range_cmd  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from test_phase7_shot import make_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_solver_panel_follows_and_sets_solve_range(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s0, _ = make_shot(frames=12, points=30, presolve=False)
    win.session.adopt(s0.project, dirty=False)
    win.session.undo_stack.clear()
    cam = win.session.project.cameras[0]
    win.set_active_camera(cam.id)
    panel = win.extensions["solve_panel"]["panel"]
    p = win.session.project

    # no solve range: whole shot, the camera's frames shown
    assert panel.whole.isChecked() and not panel.first.isEnabled()
    assert (panel.first.value(), panel.last.value()) == (cam.first_frame, cam.last_frame)
    assert panel.options().frame_range is None

    # timeline / script sets it -> the panel follows
    win.session.run(set_solve_range_cmd(3, 8))
    assert not panel.whole.isChecked() and (panel.first.value(), panel.last.value()) == (3, 8)
    assert panel.options().frame_range == (3, 8)

    # the panel edits it -> the project follows, one undo step each
    depth = win.session.undo_stack.depth
    panel.first.setValue(4)
    panel.first.editingFinished.emit()
    assert p.extra[KEY] == [4, 8] and win.session.undo_stack.depth == depth + 1
    panel.first.editingFinished.emit()          # no change, no undo step
    assert win.session.undo_stack.depth == depth + 1
    win.session.undo()
    assert p.extra[KEY] == [3, 8] and panel.first.value() == 3

    panel.whole.setChecked(True)                # whole shot clears it
    assert KEY not in p.extra and panel.options().frame_range is None
    win.session.undo()
    assert p.extra[KEY] == [3, 8] and not panel.whole.isChecked()
    panel.whole.setChecked(True)
    panel.whole.setChecked(False)               # unticking writes the shown range
    assert p.extra[KEY] == [cam.first_frame, cam.last_frame]

    # a solve uses it
    win.session.run(set_solve_range_cmd(2, 9))
    panel.start(wait=True)
    assert panel.last_result is not None, panel.status.text()
    assert set(panel.last_result.report.per_frame[cam.id]) <= set(range(2, 10))
    win.session.undo_stack.set_clean()
    win.close()
