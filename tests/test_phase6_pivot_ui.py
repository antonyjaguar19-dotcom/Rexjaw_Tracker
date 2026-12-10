"""Phase 6 UI: the pivot editor panel drives the session (one undo step per change)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.solve import SolveOptions, solve  # noqa: E402
from rexjaw.core.solve import synthetic as sy  # noqa: E402
from rexjaw.core.solve.transforms import euler_to_matrix, group_to_world  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

N = 24


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def solved_door():
    s, truth, theta = sy.door_shot(N, noise=0.1)
    s.batch("Solve", solve(s.project, SolveOptions()).commands())
    return s.project, truth


@pytest.fixture
def win(app, solved_door):
    import copy

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.session.adopt(copy.deepcopy(solved_door[0]), dirty=False)
    w.session.undo_stack.clear()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def _door(win):
    return next(g for g in win.session.project.groups if g.kind == "object")


def _panel(win):
    return win.extensions["pivot_editor"]["panel"]


def test_panel_follows_selection_and_channels_lock(win):
    pe = _panel(win)
    door = _door(win)
    win.browser.select([door.points[0].id])          # a point selects its group
    assert pe.group_id == door.id and door.name in pe.title.text()
    assert all(cb.isChecked() for cb in pe.ch.values())
    for c in ("tx", "ty", "tz", "rx", "rz"):
        pe.ch[c].setChecked(False)
    assert door.solve_channels == "ry"
    assert door.locked == {"tx", "ty", "tz", "rx", "rz"}
    depth = win.session.undo_stack.depth
    assert depth == 5                                 # one step per tick
    win.session.undo()
    assert door.solve_channels == "ry rz" and "rz" not in door.locked
    assert "never solved" in pe.scale.text()


def test_camera_group_channels_lock_the_camera(win):
    pe = _panel(win)
    g = next(g for g in win.session.project.groups if g.kind == "camera")
    cam = win.session.project.find(g.camera_id)
    win.browser.select([g.id])
    pe.ch["tz"].setChecked(False)
    assert "tz" in cam.locked and "tz" not in g.solve_channels.split()
    pe.order.setCurrentText("XYZ")
    pe.set_rotation_order("XYZ")
    assert cam.rotation_order == "XYZ" and g.rotation_order == "XYZ"


def test_pick_position_plane_and_change_keeping_motion(win):
    pe = _panel(win)
    s = win.session
    door = _door(win)
    win.browser.select([door.id])
    p0, p1, p2 = door.points[0], door.points[6], door.points[1]   # three points on the door panel
    win.browser.select([p0.id, p1.id, p2.id])
    pe.picks_from_selection()                      # browser (tree) order
    assert {c.currentData() for c in pe.picks} == {p0.id, p1.id, p2.id}
    for c, pid in zip(pe.picks, (p0.id, p1.id, p2.id)):
        c.setCurrentIndex(c.findData(pid))
    pe.position_from_pick()
    assert np.allclose(pe.values()[0], p0.pos, atol=1e-4)
    assert pe._pending and "not applied" in pe.pivot_state.text()
    pe.orient_from_plane()
    R = euler_to_matrix(pe.values()[1], door.rotation_order)
    n = np.cross(np.subtract(p1.pos, p0.pos), np.subtract(p2.pos, p0.pos))
    assert abs(abs(np.dot(R[:, 1], n / np.linalg.norm(n))) - 1) < 1e-6
    pe.orient_from_two()
    R = euler_to_matrix(pe.values()[1], door.rotation_order)
    d = np.subtract(p1.pos, p0.pos)
    assert np.allclose(R[:, 0], d / np.linalg.norm(d), atol=1e-4)  # angles shown to 0.001 deg

    before = [group_to_world(s.project, door, f) for f in range(1, N + 1)]
    curves_before = {c: door.curves[c].copy() for c in door.curves}
    depth = s.undo_stack.depth
    pe.change_pivot_keeping_motion()
    assert s.undo_stack.depth == depth + 1 and s.undo_stack.undo_label == "Change pivot keeping motion"
    assert np.allclose(door.pivot_pos, pe.values()[0])
    after = [group_to_world(s.project, door, f) for f in range(1, N + 1)]
    assert max(np.abs(a - b).max() for a, b in zip(before, after)) < 1e-6
    s.undo()
    assert door.pivot_pos == (0.0, 0.0, 0.0)
    assert all(door.curves[c] == curves_before[c] for c in curves_before)

    # "Set pivot" writes only the pivot: curves stay, so the object moves.
    pe.set_values((10.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    pe.set_pivot()
    assert door.pivot_pos == (10.0, 0.0, 0.0)
    assert all(door.curves[c] == curves_before[c] for c in curves_before)
    pe.reset_default()
    assert pe.values() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) and "Default" in pe.pivot_state.text()
    pe.load()
    assert pe.values()[0] == (10.0, 0.0, 0.0) and not pe._pending


def test_parent_loop_refused(win):
    pe = _panel(win)
    s = win.session
    door = _door(win)
    child = s.add_group("object", name="Handle")
    s.set_attr(child.id, "pivot_parent_id", door.id)
    win.browser.select([door.id])
    pe._fill_lists()
    assert pe.parent.findData(child.id) >= 0
    depth = s.undo_stack.depth
    pe.set_parent(child.id)
    assert door.pivot_parent_id == "" and "loop" in pe.status.text()
    assert s.undo_stack.depth == depth
    win.browser.select([child.id])
    pe.set_parent("")
    assert child.pivot_parent_id == ""


def test_solve_this_group_is_one_undo_step(win):
    pe = _panel(win)
    s = win.session
    door = _door(win)
    cam = s.project.cameras[0]
    cam_curves = {c: cam.curves[c].copy() for c in ("tx", "ty", "tz", "rx", "ry", "rz")}
    win.browser.select([door.id])
    opts = pe.solve_options()
    assert opts.groups == [door.id] and opts.cameras == [door.id]   # cameras held
    depth = s.undo_stack.depth
    pe.solve_group(wait=True)
    assert pe.last_result is not None, pe.status.text()
    assert s.undo_stack.depth == depth + 1 and s.undo_stack.undo_label.startswith("Solve group")
    assert pe.last_result.report.average_px < 0.5
    assert all(cam.curves[c] == cam_curves[c] for c in cam_curves)     # camera untouched
    assert "pivot.editor" in win.reg.actions and win.reg["pivot.editor"].shortcut().toString() == "Alt+F6"
    assert win.reg["pivot.solve_group"].shortcut().toString() == "Ctrl+F6"
