"""Interactive lineup (3DE-style): camera / object moves dragged in the 2D view
and lineup from surveyed points."""
import numpy as np
import pytest

from rexjaw.core.geometry import lineup_pose as LP
from rexjaw.core.geometry import xform
from rexjaw.core.solve import transforms as T
from tests.tde_fake import shot


def _apply(p, cmds):
    for c in cmds:
        c.do(p)


def _view_with(view, C):
    return xform.CameraView(np.asarray(C, np.float64), view.fx, view.fy, view.cx, view.cy, view.width,
                            view.height, view.camera, view.lens, view.frame)


def _ideal(view, X):
    return view.project_ideal(np.asarray(X, np.float64).reshape(-1, 3))[0]


@pytest.fixture
def scene():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    return p, cam, xform.camera_view(p, cam, 8)


def test_rotate_keeps_the_point_under_the_cursor(scene):
    _p, _cam, v = scene
    uv0, uv1 = np.array([700.0, 400.0]), np.array([760.0, 350.0])
    X = v.cam2world[:3, :3] @ (LP.cam_dir(v, uv0) * 300.0) + v.center
    C = LP.gesture_pose(v, "rotate", uv0, uv1)
    assert np.allclose(C[:3, 3], v.center)                     # turns on the spot
    assert np.allclose(_ideal(_view_with(v, C), X)[0], uv1, atol=1e-6)


def test_orbit_pan_dolly_roll_keep_the_pivot(scene):
    p, _cam, v = scene
    pivot = np.median(xform.solved_points_world(p, 8)[1], 0)
    at = _ideal(v, pivot)[0]
    for kind in ("rotate", "dolly", "roll"):
        C = LP.gesture_pose(v, kind, at + (5, 7), at + (45, -20), pivot=pivot)
        assert np.allclose(_ideal(_view_with(v, C), pivot)[0], at, atol=1e-6), kind
        assert not np.allclose(C, v.cam2world)
    # dolly: drag right moves in
    C = LP.gesture_pose(v, "dolly", at, at + (40, 0), pivot=pivot)
    assert np.linalg.norm(C[:3, 3] - pivot) < np.linalg.norm(v.center - pivot)
    # pan: the pivot follows the cursor
    C = LP.gesture_pose(v, "pan", at, at + (30, -12), pivot=pivot)
    assert np.allclose(_ideal(_view_with(v, C), pivot)[0], at + (30, -12), atol=1e-6)


def test_roll_follows_the_cursor_around_the_centre(scene):
    _p, _cam, v = scene
    c = np.array([v.cx, v.cy])
    uv0, uv1 = c + (200.0, 0.0), c + (0.0, 200.0)
    X = v.cam2world[:3, :3] @ (LP.cam_dir(v, uv0) * 300.0) + v.center
    C = LP.gesture_pose(v, "roll", uv0, uv1)
    assert np.allclose(_ideal(_view_with(v, C), X)[0], uv1, atol=1e-6)


def test_camera_commands_whole_shot_and_this_frame(scene):
    p, cam, v = scene
    before = {f: T.camera_to_world(cam, f) for f in (1, 8, 16)}
    newC = LP.gesture_pose(v, "rotate", (700, 400), (740, 380))
    cmds = LP.camera_commands(cam, 8, newC, whole_shot=True)
    _apply(p, cmds)
    assert np.allclose(T.camera_to_world(cam, 8), newC, atol=1e-9)
    # the path keeps its shape: relative moves between frames unchanged
    for f in (1, 16):
        a = T.invert(before[8]) @ before[f]
        b = T.invert(T.camera_to_world(cam, 8)) @ T.camera_to_world(cam, f)
        assert np.allclose(a, b, atol=1e-8)
    for c in reversed(cmds):
        c.undo(p)
    assert np.allclose(T.camera_to_world(cam, 8), before[8])
    _apply(p, LP.camera_commands(cam, 8, newC, whole_shot=False))
    assert np.allclose(T.camera_to_world(cam, 8), newC, atol=1e-9)
    assert np.allclose(T.camera_to_world(cam, 1), before[1])
    assert np.allclose(T.camera_to_world(cam, 16), before[16])


def test_object_moves_as_the_camera_would():
    s = shot(object_group=True, mesh=False)
    p = s.project
    cam = p.cameras[0]
    g = next(g for g in p.groups if g.kind == "object")
    v = xform.camera_view(p, cam, 8)
    X = np.array([pt.pos for pt in g.points])
    newC = LP.gesture_pose(v, "pan", (600, 400), (650, 430), depth=200.0)
    want = _ideal(_view_with(v, newC), xform.apply(T.group_to_world(p, g, 8), X))
    _apply(p, LP.object_commands(p, g, cam, 8, newC, whole_shot=True))
    assert np.allclose(T.camera_to_world(cam, 8), v.cam2world)      # camera untouched
    got = _ideal(v, xform.apply(T.group_to_world(p, g, 8), X))
    assert np.allclose(got, want, atol=1e-6)


def test_survey_lineup_recovers_the_camera(scene):
    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    for pt in g.points[:8]:
        pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    truth = T.camera_to_world(cam, 8)
    off = LP.gesture_pose(v, "rotate", (700, 400), (760, 330))
    off[:3, 3] += (4.0, -3.0, 6.0)
    _apply(p, LP.camera_commands(cam, 8, off, whole_shot=False))
    pose, s, rms, n = LP.survey_lineup(p, cam, 8, g)
    assert n >= 6 and rms < 1e-3 and s == 1.0
    assert np.allclose(pose, truth, atol=1e-5)
    # with focal: the focal scale is found too
    pose, s, rms, n = LP.survey_lineup(p, cam, 8, g, focal=True)
    assert abs(s - 1.0) < 1e-5 and rms < 1e-3


def test_drag_one_surveyed_point(scene):
    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    pt = g.points[0]
    pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    at = _ideal(v, pt.pos)[0]
    mouse = at + (25.0, -15.0)
    cons = LP.drag_targets(p, cam, 8, g, pt.id, mouse, v)
    assert len(cons) == 1
    H, _s, rms = LP.solve_pose(v, LP.rest_to_camera(p, cam, 8, g), cons)
    assert rms < 1e-3
    C = T.invert(H)
    assert np.allclose(C[:3, 3], v.center)          # one point: the camera only turns
    assert np.allclose(_ideal(_view_with(v, C), pt.pos)[0], mouse, atol=1e-3)


def test_lineup_drags_in_the_viewport():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        vp = w.viewport
        p = w.session.project
        cam = p.cameras[0]
        f = int(w.playback.frame)
        before = {k: T.camera_to_world(cam, k) for k in (f, 1, 16)}
        depth0 = w.session.undo_stack.depth

        def ev(kind, x, y, button, mods):
            buttons = Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else button
            return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, mods)

        cx, cy = vp.width() / 2, vp.height() / 2
        # Shift + left drag: rotate the camera, live, one undo step on release
        vp.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, cx, cy, Qt.LeftButton, Qt.ShiftModifier))
        vp.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, cx + 40, cy - 10, Qt.LeftButton, Qt.ShiftModifier))
        live = T.camera_to_world(cam, f)
        assert not np.allclose(live, before[f]) and np.allclose(live[:3, 3], before[f][:3, 3])
        vp.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, cx + 40, cy - 10, Qt.LeftButton,
                                Qt.ShiftModifier))
        assert w.session.undo_stack.depth == depth0 + 1
        a = T.invert(before[f]) @ before[1]
        b = T.invert(T.camera_to_world(cam, f)) @ T.camera_to_world(cam, 1)
        assert np.allclose(a, b, atol=1e-8)                      # whole shot: path keeps its shape
        w.session.undo()
        assert np.allclose(T.camera_to_world(cam, f), before[f])
        # Shift + right drag: pan; Esc cancels
        vp.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, cx, cy, Qt.RightButton, Qt.ShiftModifier))
        vp.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, cx + 30, cy, Qt.RightButton, Qt.ShiftModifier))
        assert not np.allclose(T.camera_to_world(cam, f)[:3, 3], before[f][:3, 3])
        from PySide6.QtGui import QKeyEvent
        vp.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        assert np.allclose(T.camera_to_world(cam, f), before[f])
        assert w.session.undo_stack.depth == depth0
        # survey lineup from the toolbar action
        g = next(g for g in p.groups if g.kind == "camera")
        for pt in g.points[:8]:
            pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
        off = before[f].copy()
        off[:3, 3] += (5.0, 0.0, -4.0)
        w.session.batch("off", LP.camera_commands(cam, f, off, whole_shot=True))
        w.reg["lineup.from_survey"].trigger()
        assert np.allclose(T.camera_to_world(cam, f), before[f], atol=1e-5)
        # outside Lineup the drags are not taken
        w.reg["env.tracking"].trigger()
        app.processEvents()
        assert not w.lineup_nav.press(ev(QMouseEvent.Type.MouseButtonPress, cx, cy, Qt.LeftButton,
                                         Qt.ShiftModifier), 0, 0)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_respect_locks_keeps_locked_channels(scene):
    from rexjaw.core.commands import SetLocked
    from rexjaw.core.curves import frame_locks as FL

    p, cam, v = scene
    before = {ch: cam.curves[ch].copy() for ch in LP.CH if ch in cam.curves}
    newC = LP.gesture_pose(v, "rotate", (700, 400), (760, 350))
    SetLocked(cam.id, ["ry"], True).do(p)
    for c in FL.set_frames_cmds(cam, "tx", range(1, 6), True):
        c.do(p)
    cmds = LP.respect_locks(p, LP.camera_commands(cam, 8, newC, whole_shot=True))
    assert all(getattr(c, "channel", "") != "ry" for c in cmds)
    _apply(p, cmds)
    assert cam.curves["ry"] == before["ry"]
    f = np.arange(1, 6).astype(float)
    assert np.allclose(cam.curves["tx"].evaluate(f), before["tx"].evaluate(f))
    assert not np.allclose(cam.curves["rx"].values, before["rx"].values)


def test_survey_lineup_through_free_channels_only(scene):
    from rexjaw.core.commands import SetLocked

    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    for pt in g.points[:8]:
        pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    truth = T.camera_to_world(cam, 8)
    ty0 = cam.value("ty", 8.0)
    off = truth.copy()
    off[:3, 3] += (4.0, 0.0, 6.0)                     # off in x / z only
    _apply(p, LP.camera_commands(cam, 8, off, whole_shot=False))
    SetLocked(cam.id, ["ty"], True).do(p)
    cons = LP.survey_constraints(p, cam, 8, g, xform.camera_view(p, cam, 8))
    pose, _s, rms = LP.solve_pose_locked(p, cam, 8, g, cons)
    assert rms < 1e-2 and np.allclose(pose, truth, atol=1e-3)
    _apply(p, LP.respect_locks(p, LP.camera_commands(cam, 8, pose, whole_shot=False)))
    assert cam.value("ty", 8.0) == pytest.approx(ty0)
    # virtual constraints: a gesture with a locked channel moves the free ones to match the plate
    newC = LP.gesture_pose(xform.camera_view(p, cam, 8), "pan", (600, 400), (640, 400), depth=200.0)
    vc = LP.virtual_constraints(p, cam, 8, None, newC, xform.camera_view(p, cam, 8), 200.0)
    pose2, _s, rms2 = LP.solve_pose_locked(p, cam, 8, g, vc)
    assert np.isfinite(rms2) and pose2[1, 3] == pytest.approx(cam.value("ty", 8.0))


def test_lineup_point_is_free_for_the_calc_and_dragged_with_plain_lmb():
    """3DE's Lineup Only Surveyed: extracted points are dragged onto the plate in
    the Lineup view with a plain left drag; the camera follows and the point gets
    a 2D key where it was dropped. The calc ignores the survey position."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.commands import AddNode
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.scene import Point
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        vp, p, nav = w.viewport, w.session.project, w.lineup_nav
        cam = p.cameras[0]
        g = next(g for g in p.groups if g.kind == "camera")
        f = int(w.playback.frame)
        view = xform.camera_view(p, cam, f)
        X = np.median(xform.solved_points_world(p, f)[1], 0)
        lp = Point(name="lineup 1", survey="lineup", survey_pos=tuple(X), pos=tuple(X), solved=True)
        w.session.batch("add", [AddNode(lp, g.id)])
        before = T.camera_to_world(cam, f)
        depth0 = w.session.undo_stack.depth
        row = next(r for r in nav._survey_rows(view, vp.xf) if r[1].id == lp.id)
        x0, y0 = float(row[2][0]), float(row[2][1])

        def ev(kind, x, y, mods=Qt.NoModifier):
            buttons = Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else Qt.LeftButton
            return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.LeftButton, buttons, mods)

        # plain left click away from any lineup point is not taken
        assert not nav.press(ev(QMouseEvent.Type.MouseButtonPress, x0 + 200, y0 + 150), 0, 0)
        vp.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, x0, y0))
        assert nav.drag is not None and nav.drag["kind"] == "survey"
        assert lp.id in w.view3d.selected_point_ids()
        vp.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, x0 + 40, y0 - 25))
        vp.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, x0 + 40, y0 - 25))
        assert w.session.undo_stack.depth == depth0 + 1
        C = T.camera_to_world(cam, f)
        assert not np.allclose(C, before) and np.allclose(C[:3, 3], before[:3, 3])   # one point: turns only
        # the point now projects under the mouse, and has a 2D key there
        ix, iy = vp.xf.widget_to_image(x0 + 40, y0 - 25)
        drop = vp.view_to_plate(np.array([[ix, iy]], np.float64))[0]
        key = lp.tracks[cam.id].at(f)
        assert key is not None and np.allclose(key, drop, atol=1e-6)
        got = xform.camera_view(p, cam, f).project(X.reshape(1, 3))[0][0]
        assert np.allclose(got, drop, atol=0.5)
        w.session.undo()
        assert np.allclose(T.camera_to_world(cam, f), before) and lp.tracks.get(cam.id) is None or             lp.tracks[cam.id].at(f) is None
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_lineup_points_stay_out_of_the_calc():
    """3DE's Lineup Only Surveyed: the calc leaves lineup points out completely
    (not solved, not passive, their frames do not count) and keeps their position."""
    from rexjaw.core.solve.api import SolveOptions
    from rexjaw.core.solve.build import build_problem
    from rexjaw.core.solve.survey import find_outliers

    s = shot(object_group=False, mesh=False)
    pt = next(g for g in s.project.groups if g.kind == "camera").points[0]
    pt.survey, pt.survey_pos, pt.error_px = "lineup", (1e4, 1e4, 1e4), 99.0
    b = build_problem(s.project, SolveOptions())
    assert pt.id not in b.problem.point_ids
    assert all(q is not pt for q, _g in b.passive)
    assert pt.id not in [o[0] for o in find_outliers(s.project, 1.0)]


def test_lineup_points_have_their_own_colour():
    from rexjaw.core.scene import LINEUP_COLOR, Point, point_color

    assert point_color(Point(name="a", survey="lineup", color="#ffcc33")) == LINEUP_COLOR
    assert point_color(Point(name="b", survey="exact", color="#ffcc33")) == "#ffcc33"


# ------------------------------------------- Shift drags held by surveyed points


def _track_uv(p, cam, g, pt, f=8):
    return next(c.uv for c in LP.survey_constraints(p, cam, f, g) if c.point_id == pt.id)


@pytest.mark.parametrize("kind", ["rotate", "pan", "dolly", "roll"])
def test_one_surveyed_point_holds_the_gesture(scene, kind):
    """Once a point is surveyed (e.g. projected on a model), Shift drags keep it on its 2D track."""
    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    pt = g.points[0]
    pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    want = _track_uv(p, cam, g, pt)
    at = np.array([v.width * 0.3, v.height * 0.6])
    new_C = LP.gesture_pose(v, kind, at, at + (60.0, -25.0), depth=LP.scene_depth(p, v, 8))
    free = _ideal(_view_with(v, new_C), pt.pos)[0]
    assert np.linalg.norm(free - want) > 1.0                  # unheld, the gesture would move it
    pose, rms, n = LP.held_gesture(p, cam, 8, None, new_C, v, LP.scene_depth(p, v, 8))
    assert n == 1 and rms < 0.05
    assert np.allclose(_ideal(_view_with(v, pose), pt.pos)[0], want, atol=0.05)
    assert not np.allclose(pose, v.cam2world, atol=1e-6)      # the camera still moved


def test_many_surveyed_points_hold_the_camera(scene):
    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    for pt in g.points[:6]:
        pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    at = np.array([v.width * 0.5, v.height * 0.5])
    new_C = LP.gesture_pose(v, "rotate", at, at + (80.0, 30.0))
    pose, rms, n = LP.held_gesture(p, cam, 8, None, new_C, v, LP.scene_depth(p, v, 8))
    assert n >= 3 and rms < 0.05                               # those tracked at this frame
    assert np.allclose(pose, v.cam2world, atol=1e-3)          # fully held: nothing left to move


def test_no_survey_no_hold(scene):
    p, cam, v = scene
    new_C = LP.gesture_pose(v, "pan", (500.0, 400.0), (540.0, 400.0))
    assert LP.held_gesture(p, cam, 8, None, new_C, v) is None


def test_held_gesture_through_free_channels(scene):
    from rexjaw.core.commands import SetLocked

    p, cam, v = scene
    g = next(g for g in p.groups if g.kind == "camera")
    pt = g.points[0]
    pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
    want = _track_uv(p, cam, g, pt)
    SetLocked(cam.id, ["ty"], True).do(p)
    ty0 = cam.value("ty", 8.0, 0.0)
    at = np.array([v.width * 0.3, v.height * 0.6])
    new_C = LP.gesture_pose(v, "pan", at, at + (50.0, 20.0), depth=LP.scene_depth(p, v, 8))
    pose, rms, _n = LP.held_gesture(p, cam, 8, None, new_C, v, LP.scene_depth(p, v, 8), locks=True)
    assert rms < 0.05 and abs(pose[1, 3] - ty0) < 1e-6
    assert np.allclose(_ideal(_view_with(v, pose), pt.pos)[0], want, atol=0.05)


def test_shift_drags_respect_survey_in_the_viewport():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        vp, p = w.viewport, w.session.project
        cam = p.cameras[0]
        f = int(w.playback.frame)
        g = next(g for g in p.groups if g.kind == "camera")
        pt = next(x for x in g.points if x.tracks.get(cam.id) is not None and x.tracks[cam.id].at(f) is not None)
        pt.survey, pt.survey_pos = "exact", tuple(pt.pos)
        want = _track_uv(p, cam, g, pt, f)
        before = T.camera_to_world(cam, f)
        assert w.reg["lineup.respect_survey"].isChecked()

        def ev(kind, x, y, button):
            buttons = Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else button
            return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, Qt.ShiftModifier)

        cx, cy = vp.width() / 2, vp.height() / 2
        for button in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            vp.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, cx, cy, button))
            vp.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, cx + 40, cy - 15, button))
            vp.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, cx + 40, cy - 15, button))
            now = xform.camera_view(p, cam, f)
            assert np.allclose(_ideal(now, pt.pos)[0], want, atol=0.05), button
        assert not np.allclose(T.camera_to_world(cam, f), before, atol=1e-6)
        # off: the gesture is free again and the point leaves its track
        w.reg["lineup.respect_survey"].trigger()
        vp.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, cx, cy, Qt.RightButton))
        vp.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, cx + 40, cy - 15, Qt.RightButton))
        vp.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, cx + 40, cy - 15, Qt.RightButton))
        assert not np.allclose(_ideal(xform.camera_view(p, cam, f), pt.pos)[0], want, atol=0.5)
    finally:
        w.session.undo_stack.set_clean()
        w.close()
