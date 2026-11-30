"""Phase 4 timeline: ruler, playback and solve ranges, witness rows, lifespan bars."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.api import Session  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.curves.ranges import set_solve_range_cmd, solve_range  # noqa: E402
from rexjaw.core.scene import Track2D  # noqa: E402
from rexjaw.ui.curves.timeline import LABEL_W, ROW_H  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_solve_range_command_undo_and_save(tmp_path):
    s = Session()
    cam = s.add_camera(first_frame=10, last_frame=90)
    assert solve_range(s.project, cam) == (10, 90)
    s.run(set_solve_range_cmd(40, 20))
    assert s.project.extra["solve_range"] == [20, 40] and solve_range(s.project, cam) == (20, 40)
    path = s.save(tmp_path / "r.rjt")
    s2 = Session()
    s2.open(path)
    assert solve_range(s2.project) == (20, 40)
    s.undo()
    assert "solve_range" not in s.project.extra


def _win(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s = win.session
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id, first_frame=1, last_frame=100)
    wit = s.add_camera(lens_id=lens.id, first_frame=1, last_frame=50, kind="reference", frame_offset=20)
    g = s.add_group("camera", camera_id=cam.id)
    pts = [s.add_point(g.id) for _ in range(3)]
    f = np.arange(10, 61)
    keyed = np.zeros(len(f), bool)
    keyed[[0, 25]] = True
    for p in pts:
        s.set_track(p.id, cam.id, Track2D(f, np.c_[f * 1.0, f * 2.0], np.ones(len(f), bool), keyed))
    win.set_active_camera(cam.id)
    win.resize(1400, 900)
    win.show()
    tl = win.curves.timeline
    win.curves.dock_timeline.show()
    tl.resize(1000, 200)
    tl.canvas.resize(980, 200)
    tl.fit()
    return win, s, cam, wit, pts, tl


def test_timeline_rows_scrub_and_ranges(app):
    win, s, cam, wit, pts, tl = _win(app)
    cv = tl.canvas
    kinds = [k for k, _p, _y in cv.rows()]
    assert kinds[:2] == ["solve", "witness"] and kinds.count("point") == 3
    assert tl.witness_span(wit) == (21, 70)
    cv.grab()
    # click on the ruler seeks
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(42)), 15))
    assert win.playback.frame == 42
    # drag the Out marker: playback range changes, no undo step
    depth = s.undo_stack.depth
    xout = int(cv.sx(100.5))
    QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(xout, 15))
    QTest.mouseMove(cv, QPoint(int(cv.sx(80)), 15))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(80)), 15))
    assert (win.playback.first, win.playback.last) == (1, 80)
    # Shift+drag draws a new playback range
    QTest.mousePress(cv, Qt.LeftButton, Qt.ShiftModifier, QPoint(int(cv.sx(20)), 15))
    QTest.mouseMove(cv, QPoint(int(cv.sx(30)), 15))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.ShiftModifier, QPoint(int(cv.sx(30)), 15))
    assert (win.playback.first, win.playback.last) == (20, 30)
    assert s.undo_stack.depth == depth
    # the playback range survives an unrelated edit (main window no longer resets it)
    s.set_attr(pts[0].id, "name", "Renamed")
    assert (win.playback.first, win.playback.last) == (20, 30)
    # solve range: ctrl+drag on its row draws one, separate from playback
    y = int(next(t for k, _p, t in cv.rows() if k == "solve")) + ROW_H // 2
    QTest.mousePress(cv, Qt.LeftButton, Qt.ControlModifier, QPoint(int(cv.sx(15)), y))
    QTest.mouseMove(cv, QPoint(int(cv.sx(60)), y))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.ControlModifier, QPoint(int(cv.sx(60)), y))
    assert s.project.extra["solve_range"] == [15, 60] and s.undo_stack.depth == depth + 2
    # drag its end
    QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(60.5)), y))
    QTest.mouseMove(cv, QPoint(int(cv.sx(70.5)), y))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(70.5)), y))
    assert s.project.extra["solve_range"] == [15, 70]
    assert (win.playback.first, win.playback.last) == (20, 30)
    # double-click clears it
    QTest.mouseDClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(40)), y))
    assert "solve_range" not in s.project.extra
    s.undo_stack.set_clean()
    win.close()


def test_witness_drag_changes_offset_and_bar_paints_valid(app):
    win, s, cam, wit, pts, tl = _win(app)
    cv = tl.canvas
    y = int(next(t for k, _p, t in cv.rows() if k == "witness")) + ROW_H // 2
    QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(40)), y))
    QTest.mouseMove(cv, QPoint(int(cv.sx(45)), y))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(45)), y))
    assert wit.frame_offset == 25
    s.undo()
    assert wit.frame_offset == 20
    # right-drag on a point row: frames invalid, one undo step
    rows = [(p, t) for k, p, t in cv.rows() if k == "point"]
    pt, top = rows[0]
    y = int(top) + ROW_H // 2
    depth = s.undo_stack.depth
    QTest.mousePress(cv, Qt.RightButton, Qt.NoModifier, QPoint(int(cv.sx(20)), y))
    QTest.mouseMove(cv, QPoint(int(cv.sx(25)), y))
    QTest.mouseRelease(cv, Qt.RightButton, Qt.NoModifier, QPoint(int(cv.sx(25)), y))
    t = pt.tracks[cam.id]
    assert s.undo_stack.depth == depth + 1
    assert not t.valid[(t.frames >= 20) & (t.frames <= 25)].any() and t.valid[t.frames == 26].all()
    # left-drag makes them valid again; frames outside the track are ignored
    QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(5)), y))
    QTest.mouseMove(cv, QPoint(int(cv.sx(22)), y))
    QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(int(cv.sx(22)), y))
    t = pt.tracks[cam.id]
    assert t.valid[t.frames <= 22].all() and not t.valid[(t.frames > 22) & (t.frames <= 25)].any()
    assert t.frames[0] == 10
    # locked track refuses
    s.set_locked(pt.id, ["track2d"])
    before = pt.tracks[cam.id].copy()
    tl.set_valid(pt.id, range(30, 40), False)
    assert pt.tracks[cam.id] == before
    # clicking a name selects the point; key ticks show its keyed frames
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(10, y))
    assert win.browser.selected_ids() == [pt.id]
    assert {10, 35} <= tl.key_ticks()
    cv.grab()
    s.undo_stack.set_clean()
    win.close()
