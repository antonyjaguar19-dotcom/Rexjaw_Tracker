"""Fixes from the first manual end-to-end test, checked against 3DE's behaviour:

* a track the run lost can be picked up again: on the frames past its end the
  selected point's boxes wait at its last position (to enlarge the search area
  or move them), and a plain click on the plate puts the selected point there
* the mouse wheel zooms in when turned away from the artist
* a lit Extract Vertex button turns its mode off again
* plate wireframes honour the model's Hidden Lines
* Undistort switches the 3D points between Without and With Distortion
"""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core import image_io  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.scene import Mesh, Track2D  # noqa: E402
from rexjaw.core.track import data as D  # noqa: E402
from rexjaw.core.track.synthetic import make_shot  # noqa: E402
from rexjaw.ui.extensions.track_overlay import held_at  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

FIRST = 1001


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    folder = tmp_path_factory.mktemp("e2e_plate")
    shot = make_shot(320, 240, 12, 4, first=FIRST, seed=5, border=60)
    for f, img in shot.frames.items():
        image_io.write(str(folder / f"syn.{f:04d}.exr"), img, half=False)
    return folder / f"syn.{FIRST:04d}.exr", shot


def _window(plate_path):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.footage._set_footage(str(plate_path))
    win.playback.seek(FIRST)
    return win, win.track


def _mouse(kind, wx, wy, mods=Qt.NoModifier):
    t = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    btns = Qt.NoButton if kind == "release" else Qt.LeftButton
    return QMouseEvent(t, QPointF(wx, wy), QPointF(wx, wy), Qt.LeftButton, btns, mods)


def _press_release(tool, vp, a, b=None, mods=Qt.NoModifier):
    b = a if b is None else b
    (wx0, wy0), (wx1, wy1) = [vp.xf.image_to_widget(*vp.plate_to_view(np.array([p]))[0]) for p in (a, b)]
    hit = tool.press(_mouse("press", wx0, wy0, mods), *vp.xf.widget_to_image(wx0, wy0))
    if b is not a:
        tool.move(_mouse("move", wx1, wy1, mods), *vp.xf.widget_to_image(wx1, wy1))
    tool.release(_mouse("release", wx1, wy1, mods), *vp.xf.widget_to_image(wx1, wy1))
    return hit


def test_held_at_waits_at_the_last_valid_position():
    t = Track2D(np.array([1, 2, 3, 4]), np.array([[10., 10.], [11., 10.], [12., 10.], [99., 99.]]),
                np.array([True, True, True, False]), np.array([True, False, False, False]))
    assert held_at(t, 9) == (12.0, 10.0)          # past the end: where the run lost it
    assert held_at(t, 4) == (12.0, 10.0)          # an invalid frame counts as lost
    assert held_at(t, 0) == (10.0, 10.0)          # before the start: its first position
    assert held_at(Track2D(np.array([1]), np.zeros((1, 2)), np.array([False]), np.array([False])), 3) is None


def test_lost_track_can_be_enlarged_and_put_down_again(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    try:
        win.reg["env.tracking"].trigger()
        app.processEvents()
        vp, tool = win.viewport, ctl.point_tool
        x0, y0 = shot.truth[0, 0]
        p = ctl.place(x0, y0, new_point=True)
        cam = win.camera_id
        # a run that "lost" the point after 3 frames
        frames = np.arange(FIRST, FIRST + 4)
        win.session.batch("fake run", D.track_edit_cmds(
            win.session.project, p, cam,
            Track2D(frames, shot.truth[0, :4], np.ones(4, bool), np.array([True, False, False, False])),
            None, "Track"))
        ctl.select([p.id])
        win.playback.seek(FIRST + 6)                    # past the end of its curve
        app.processEvents()
        h = tool.handles(p)
        assert h and np.allclose(h["centre"], shot.truth[0, 3])     # the boxes wait there
        # enlarge the search area at the held position
        s0 = D.settings_for(win.session.project, p.id)
        corner = np.array(h["search2"])
        _press_release(tool, vp, tuple(corner), tuple(corner + [15.0, 15.0]))
        s1 = D.settings_for(win.session.project, p.id)
        assert s1.search_w > s0.search_w and s1.search_h > s0.search_h
        # a plain click on the plate puts the selected point there, keyed (3DE)
        target = (float(shot.truth[0, 6, 0]) + 25.0, float(shot.truth[0, 6, 1]) + 4.0)   # off the handles
        assert _press_release(tool, vp, target)
        t = win.session.project.find(p.id).tracks[cam]
        i = int(np.searchsorted(t.frames, FIRST + 6))
        assert t.frames[i] == FIRST + 6 and t.keyed[i] and t.valid[i]
        assert np.allclose(t.xy[i], target, atol=1e-6)
        assert tool.band is None                         # not a rubber band
        # Key- / Key+ reach the new key and the start key
        win.reg["track.prev_key"].trigger()
        assert int(win.playback.frame) == FIRST
        win.reg["track.next_key"].trigger()
        assert int(win.playback.frame) == FIRST + 6
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_wheel_away_zooms_in(app, plate):
    path, _shot = plate
    win, _ctl = _window(path)
    try:
        vp = win.viewport
        vp.resize(400, 300)
        z0 = vp.xf.zoom
        ev = QWheelEvent(QPointF(200, 150), QPointF(200, 150), QPoint(0, 0), QPoint(0, 120),
                         Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        vp.wheelEvent(ev)
        assert vp.xf.zoom > z0
        vp.wheel_invert = True                           # Preferences: Invert Mousewheel
        z1 = vp.xf.zoom
        vp.wheelEvent(ev)
        assert vp.xf.zoom < z1
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_extract_vertex_button_turns_itself_off():
    from tests.tde_fake import shot

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        models = w.view3d.models
        btn = w.reg["lu.mode.vertex"]
        btn.trigger()
        assert models.kind == "vertex" and btn.isChecked()
        btn.trigger()                                    # the lit button again: back to Regular
        assert models.kind == "" and not btn.isChecked() and w.reg["lu.mode.regular"].isChecked()
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_undistort_switches_the_3d_points():
    from tests.tde_fake import shot

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        lu = w.manual_tracking.active
        und = w.reg["view.lens_undistort"]
        assert und.isChecked() and lu.o.points3d == "undistorted"
        und.trigger()                                    # plate as shot: points with distortion
        assert lu.o.points3d == "distorted" and w.reg["lu.p3d.distorted"].isChecked()
        w.reg["lu.p3d.undistorted"].trigger()            # the artist picks the other one: it stays
        assert lu.o.points3d == "undistorted"
        und.trigger()
        assert lu.o.points3d == "undistorted"
        und.trigger()
        assert lu.o.points3d == "distorted"
        w.reg["lu.p3d.none"].trigger()                   # No 3D Points stays off
        und.trigger()
        assert lu.o.points3d == "none"
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_hidden_lines_hold_out_the_far_side():
    """The plate wireframe of a model with Hidden Lines gets a depth per segment
    and its faces as occluders; without it, plain 2D segments."""
    from tests.tde_fake import shot

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        assert Mesh().hidden_lines                       # new models: on
        ctx = w.view3d
        lu = ctx.plate_overlay
        m = next(mm for mm in w.session.project.meshes)
        view = ctx.camera_view()
        xf = w.viewport.xf
        occ = []
        m.hidden_lines = True
        if lu._holdout(view, xf, m, occ):
            seg = lu.wire_segments(view, xf, m, True)
            assert seg.shape[1:] == (2, 3) and occ and len(occ[0][2])
        m.hidden_lines = False
        assert not lu._holdout(view, xf, m, [])
        assert lu.wire_segments(view, xf, m).shape[1:] == (2, 2)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_range_flags_on_the_time_deck(app, plate):
    """3DE: the deck spans the whole shot; dragging its left / right flag sets
    the playback range, which can be handed to the camera's Frame Range
    Calculation."""
    path, _shot = plate
    win, _ctl = _window(path)
    try:
        deck, pb = win.playback_bar.strip, win.playback
        deck.resize(600, 64)
        win._refresh_cache_views() if win.isVisible() else deck.set_state(pb.first, pb.last, set())
        assert (deck.first, deck.last) == (FIRST, FIRST + 11) == (pb.first, pb.last)
        y = 30

        def drag(x0, x1):
            for kind, x in (("press", x0), ("move", x1), ("release", x1)):
                ev = _mouse(kind, x, y)
                {"press": deck.mousePressEvent, "move": deck.mouseMoveEvent,
                 "release": deck.mouseReleaseEvent}[kind](ev)

        assert deck.flag_at(deck.flag_x("left")) == "left"
        drag(deck.flag_x("left"), deck.x_of(FIRST + 3) + 1)
        assert (pb.first, pb.last) == (FIRST + 3, FIRST + 11)
        deck.set_state(pb.first, pb.last, set())
        assert (deck.first, deck.last) == (FIRST, FIRST + 11)          # still the whole shot
        drag(deck.flag_x("right"), deck.x_of(FIRST + 8) + 1)
        assert (pb.first, pb.last) == (FIRST + 3, FIRST + 7)
        assert FIRST + 3 <= pb.frame <= FIRST + 7
        win._calc_range_from_playback(pb.first, pb.last)
        cam = win.active_camera()
        assert cam.calc_range_on and tuple(cam.calc_range) == (FIRST + 3.0, FIRST + 7.0)
        win.session.undo()
        assert not cam.calc_range_on
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_end_point_remove_key_and_gauge_marker(app, plate):
    """The Manual Tracking window's bottom-left buttons, as 3DE has them."""
    path, shot = plate
    win, ctl = _window(path)
    try:
        win.reg["env.tracking"].trigger()
        app.processEvents()
        cam = win.camera_id
        p = ctl.place(*shot.truth[0, 0], new_point=True)
        ctl.select([p.id])
        ctl.track("forward")
        assert ctl.wait(120)

        def track():
            return win.session.project.find(p.id).tracks[cam]

        assert track().valid.all() and len(track().frames) == 12
        # End Point on frame 1006: keyed there, switched off after, an endframe
        win.playback.seek(FIRST + 5)
        win.reg["track.end_here"].trigger()
        t = track()
        assert D.endframes(win.session.project, p.id, cam) == [FIRST + 5]
        assert t.keyed[t.frames == FIRST + 5].all() and not t.valid[t.frames > FIRST + 5].any()
        assert D.is_switched_off(win.session.project, p.id, cam, t, FIRST + 8)
        # tracking again from the start stops on the endframe
        win.playback.seek(FIRST)
        ctl.track("forward")
        assert ctl.wait(120)
        t = track()
        assert not t.valid[t.frames > FIRST + 5].any()
        # End Point again: undone, the frames come back
        win.playback.seek(FIRST + 5)
        win.reg["track.end_here"].trigger()
        assert D.endframes(win.session.project, p.id, cam) == [] and track().valid.all()
        # Remove Key on an endframe removes the endframe and the key
        win.reg["track.end_here"].trigger()
        win.reg["track.delete_key"].trigger()
        t = track()
        assert D.endframes(win.session.project, p.id, cam) == []
        assert not t.keyed[t.frames == FIRST + 5].any() and t.valid.all()
        # Gauge Marker on a pattern point: white lines of this frame's match
        mt = win.manual_tracking
        win.playback.seek(FIRST + 4)
        mt.gauge()
        g = mt.gauge_vis
        assert g is not None and g["frame"] == FIRST + 4
        assert np.hypot(*(np.array(g["xy"]) - shot.truth[0, 4])) < 0.5
        # marker mode on a feature that is no marker: told so, nothing changed
        # (marker gauging on real markers: test_manual_tracking_window.py)
        ctl.set_settings([p], mode="marker")
        win.playback.seek(FIRST + 7)
        before = track()
        mt.gauge()
        msg = win.statusBar().currentMessage()
        assert "Gauge Marker" in msg and (track().keyed[track().frames == FIRST + 7].all() or "not found" in msg)
        assert "not found" not in msg or track() == before
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_numpad_nudges_the_selected_point(app, plate):
    """3DE's Nudge Tool on the number pad: 8 up, 2 down, 4 left, 6 right,
    7 / 9 / 1 / 3 diagonally, with Num Lock on or off."""
    from PySide6.QtGui import QKeySequence

    path, shot = plate
    win, ctl = _window(path)
    try:
        win.reg["env.tracking"].trigger()
        app.processEvents()
        x, y = shot.truth[0, 0]
        p = ctl.place(x, y, new_point=True)
        ctl.select([p.id])
        want = {"mt.nudge.north": "Num+8", "mt.nudge.south": "Num+2", "mt.nudge.west": "Num+4",
                "mt.nudge.east": "Num+6", "mt.nudge.north_west": "Num+7", "mt.nudge.north_east": "Num+9",
                "mt.nudge.south_west": "Num+1", "mt.nudge.south_east": "Num+3",
                "mt.nudge.north.2": "Num+Up", "mt.nudge.south_west.2": "Num+End"}
        for aid, key in want.items():
            assert win.reg[aid].shortcut() == QKeySequence(key), aid
        win.reg["mt.nudge.north"].trigger()
        win.reg["mt.nudge.east.2"].trigger()
        xy = win.session.project.find(p.id).tracks[win.camera_id].at(FIRST)
        assert xy == pytest.approx((x + 1.0, y - 1.0))
        assert win.reg.hotkeys.conflicts(list(win.reg.actions)) == {}
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_many_adaptive_parameters_do_not_hit_a_trial_limit():
    """3DE never refuses an adaptive adjustment: five adaptive parameters at 20
    steps each were a 3.2 million solve grid (refused over 20,000). Adaptive
    parameters now get fewer values per round, so a round stays small."""
    from rexjaw.core.adjust.search import AdjustSettings, ParamRange, plan, run_adjustment
    from tests.test_phase7_shot import DIST, TRUE_DIST, TRUE_FOCAL, make_shot

    s, _ = make_shot()
    lens = s.project.lenses[0]
    fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
    extra = [ParamRange(f"{lens.id}:center_x", 0.0, -0.01, 0.01, 20),
             ParamRange(f"{lens.id}:center_y", 0.0, -0.01, 0.01, 20)]     # 20^4 = 160,000 as one grid
    st = AdjustSettings([ParamRange(fk, 30.0, 20.0, 60.0, 20), ParamRange(dk, 0.0, -0.1, 0.1, 20)] + extra,
                        mode="adaptive", rounds=2, refine=False)
    n = plan(st)
    assert n <= 3 * 600
    res = run_adjustment(s.project, st)
    b = res.best
    assert len(res.trials) < n + 200
    assert abs(b.values[fk] - TRUE_FOCAL) < 0.5 and abs(b.values[dk] - TRUE_DIST) < 0.15 * abs(TRUE_DIST)


@pytest.mark.parametrize("n_survey", [2, 3, 5])
def test_few_exact_survey_points_place_the_free_solve(n_survey):
    """3DE: exact survey points are the ground truth, every other point is
    solved from the tracks. With fewer than six of them the solve starts from
    the tracks alone; that start must be moved onto the surveyed positions
    (it was not: two surveyed points came out at 1000 px)."""
    import numpy as np

    from rexjaw.core.solve import SolveOptions, solve
    from rexjaw.core.solve import synthetic as sy

    rng = np.random.default_rng(5)
    cam = sy.SynthCamera("Cam", np.arange(1, 21), sy.free_move(20), focal=lambda s: 35.0)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 40), name="Set")], noise=0.1, seed=5)
    p = s.project
    pts = list(p.points())
    for pt in pts[:n_survey]:
        pt.survey = "exact"
        pt.survey_pos = tuple(truth["points"][pt.id])
    res = solve(p, SolveOptions(refine=False))
    s.batch("Solve", res.commands())
    assert res.report.average_px < 0.5
    for pt in pts[:n_survey]:
        assert pt.error_px < 1.0, (pt.name, pt.error_px)
    if n_survey >= 3:        # position, scale and orientation all fixed by the survey
        solved = [pt for pt in pts[n_survey:] if pt.solved]
        assert len(solved) == sum(any(t.valid.sum() >= 2 for t in pt.tracks.values()) for pt in pts[n_survey:])
        for pt in solved:
            assert np.linalg.norm(np.array(pt.pos) - truth["points"][pt.id]) < 0.05 * sy_scale(truth)


def sy_scale(truth):
    import numpy as np

    X = np.array(list(truth["points"].values()))
    return float(np.linalg.norm(X.max(0) - X.min(0)))


def test_lineup_sliders_always_there_and_fov_text(app, plate, monkeypatch):
    """3DE's lineup view always has the Camera Roll / Focal Length / Distortion
    sliders; Show FOV writes size, [CAMERA] and focal length on the FOV lines."""
    from PySide6.QtGui import QImage, QPainter

    from rexjaw.ui.extensions.track_window import fov_label
    from rexjaw.ui.view3d.context import get_context

    path, shot = plate
    win, ctl = _window(path)
    try:
        get_context(win).settings.lineup_bar = False      # an old saved setting must not hide them
        win.reg["env.lineup"].trigger()
        app.processEvents()
        assert not win.lineup_bar.isHidden()          # (the test window is not shown on screen)
        assert win.lineup_window.o.show_fov
        cam = win.session.project.cameras[0]
        text = fov_label(win.session.project, cam, FIRST, 1920, 1080)
        assert text.startswith(f"1920 x 1080, [{cam.name.upper()}]") and text.endswith(" mm")
        # Manual Tracking: Show FOV draws the label too
        win.reg["env.tracking"].trigger()
        app.processEvents()
        mt = win.manual_tracking
        mt.o.show_fov = True
        drawn = []
        monkeypatch.setattr(QPainter, "drawText", lambda self, *a: drawn.append(a[-1]))
        img = QImage(400, 300, QImage.Format_ARGB32)
        p = QPainter(img)
        try:
            mt.draw(p, None, FIRST)
        finally:
            p.end()
        assert any(isinstance(t, str) and f"[{cam.name.upper()}]" in t and " x " in t for t in drawn), drawn
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_range_flag_shows_its_frame_while_dragged(app, plate, monkeypatch):
    """Dragging a range flag shows the frame it stands on, so the range can be
    set exactly; the label goes when the mouse leaves the flag."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QImage, QPainter

    path, _shot = plate
    win, _ctl = _window(path)
    try:
        deck, pb = win.playback_bar.strip, win.playback
        deck.resize(600, 64)
        deck.set_state(pb.first, pb.last, set())
        texts = []
        real = QPainter.drawText
        monkeypatch.setattr(QPainter, "drawText", lambda self, *a: (texts.append(a[-1]), real(self, *a))[1])

        def painted():
            texts.clear()
            deck._bg = None
            img = QImage(deck.size(), QImage.Format_ARGB32)
            deck.render(img)
            return list(texts)

        deck.mousePressEvent(_mouse("press", deck.flag_x("left"), 30))
        deck.mouseMoveEvent(_mouse("move", deck.x_of(FIRST + 4) + 1, 30))
        deck.set_state(pb.first, pb.last, set())
        assert pb.first == FIRST + 4
        assert str(FIRST + 4) in painted()                    # while dragged
        deck.mouseReleaseEvent(_mouse("release", deck.x_of(FIRST + 4) + 1, 30))
        deck.leaveEvent(QEvent(QEvent.Leave))
        assert str(FIRST + 4) not in painted() or pb.frame == FIRST + 4   # gone (the playhead may sit there)
        deck.mouseMoveEvent(_mouse("move", deck.flag_x("right"), 30))  # hover: shown too
        assert str(pb.last) in painted()
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_import_footage_opens_the_footage_panel_as_its_own_window(app, plate):
    """File > Import Footage in an environment without the Footage panel: the
    panel opens as a window, not drawn loose over the top-left panels."""
    from PySide6.QtCore import Qt

    path, _shot = plate
    win, _ctl = _window(path)
    try:
        win.reg["env.tracking"].trigger()
        app.processEvents()
        d = win.dock_footage
        assert d.isHidden()
        win.footage.browse = lambda *a, **k: None          # no file dialog in the test
        win.import_footage()
        app.processEvents()
        assert not d.isHidden()
        assert d.isFloating() or win.dockWidgetArea(d) != Qt.NoDockWidgetArea
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_tab_hides_panes_and_extract_is_one_pick(app, plate):
    """3DE: Tab = Hide Panes (a text field keeps Tab for focus); Extract modes
    switch off after one pick; the lineup changes the current frame only."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent, QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit

    path, _shot = plate
    win, _ctl = _window(path)
    try:
        assert win.reg["view.hide_panes"].shortcut() == QKeySequence("Tab")
        win.reg["view.hide_panes"].trigger()
        assert win.hide_panes.isChecked()
        win.reg["view.hide_panes"].trigger()
        assert not win.hide_panes.isChecked()
        win.show()
        win.activateWindow()                      # keys only ever go to the field with the focus
        assert QTest.qWaitForWindowActive(win, 5000)
        ed = QLineEdit(win)
        ed.show()
        ed.setFocus()
        app.processEvents()
        assert ed.hasFocus()
        ev = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Tab, Qt.NoModifier)
        app.sendEvent(ed, ev)
        assert ev.isAccepted()                    # the field keeps Tab
        assert not win.lineup_nav.whole_shot       # lineup: this frame only
        assert not win.lineup_bar.whole_shot()
        # Extract Vertex: one pick, then off (as if a pick had just been made)
        from rexjaw.ui.view3d.context import get_context

        models = get_context(win).models
        models.kind = "vertex"
        models._done()
        app.processEvents()
        assert models.kind == "" and not win.reg["lineup.extract_vertex"].isChecked()
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_gpu_wire_projection_lands_on_the_plate_pixels(app, plate):
    """The Lineup wireframe drawn on the GPU must put every vertex on the same
    widget pixel as the CPU projection it replaces (pinhole view)."""
    import numpy as np
    from rexjaw.core.geometry.xform import CameraView
    from rexjaw.ui.view_transform import ViewTransform
    from rexjaw.ui.extensions.view3d_lineup import PlateOverlay

    w2c = np.eye(4)
    w2c[:3, 3] = (0.3, -0.2, -5.0)
    view = CameraView(np.linalg.inv(w2c), 1500.0, 1500.0, 960.0, 540.0, 1920, 1080)
    w2c = view.world2cam
    xf = ViewTransform()
    xf.set_image(1920, 1080)
    xf.resize(1200, 700)
    xf.fit()
    xf.zoom_about(400, 300, 1.7)
    pts = np.array([[0.1, 0.2, 0.0], [-0.8, 0.5, 1.0], [0.6, -0.4, -1.2]])
    P = PlateOverlay._plate_projection(None, xf, view, 0.1, 100.0)
    pc = np.c_[pts, np.ones(3)] @ w2c.T
    clip = pc @ P.T
    ndc = clip[:, :3] / clip[:, 3:4]
    gx = (ndc[:, 0] + 1) / 2 * xf.ww
    gy = (1 - ndc[:, 1]) / 2 * xf.wh
    uv, _front = view.project_ideal(pts)
    cx, cy = xf.image_to_widget(uv[:, 0], uv[:, 1])
    assert np.allclose(gx, cx, atol=1e-6) and np.allclose(gy, cy, atol=1e-6)
    assert np.all((ndc[:, 2] > -1) & (ndc[:, 2] < 1))


def test_lens_grid_places_vertices_within_a_tenth_of_a_pixel():
    """Plate as shot: the GPU places wireframe vertices through a grid of the
    lens model. Where it uses the grid the result must match the exact lens;
    where the lens bends too sharply the cells go to the exact CPU projection."""
    import numpy as np
    from rexjaw.ui.extensions.view3d_lineup import PlateOverlay

    class Lens:                      # strong radial lens with a fold off the plate
        width, height, mirrored, distorting = 1920, 1080, False, True
        k = 0.25

        def distort(self, uv):
            uv = np.asarray(uv, float).reshape(-1, 2)
            c = np.array([960.0, 540.0])
            q = (uv - c) / 1101.0
            r2 = (q ** 2).sum(1, keepdims=True)
            return c + q * (1 + self.k * r2) * 1101.0

        def undistort(self, xy):
            xy = np.asarray(xy, float).reshape(-1, 2)
            u = xy.copy()
            for _ in range(60):
                u = u - (self.distort(u) - xy) * 0.5
            return u

    ov = PlateOverlay.__new__(PlateOverlay)
    view = Lens()
    _key, grid, dom, cell_cpu = ov._lens_grid(view)
    ny, nx = grid.shape[:2]
    rng = np.random.default_rng(3)
    ideal = rng.uniform([-1920, -1080], [3840, 2160], (40000, 2))
    t = (ideal - dom[:2]) / (np.array(dom[2:]) - dom[:2])
    fx, fy = t[:, 0] * (nx - 1), t[:, 1] * (ny - 1)
    i, j = np.clip(fx.astype(int), 0, nx - 2), np.clip(fy.astype(int), 0, ny - 2)
    ax, ay = (fx - i)[:, None], (fy - j)[:, None]
    g = (grid[j, i] * (1 - ax) * (1 - ay) + grid[j, i + 1] * ax * (1 - ay)
         + grid[j + 1, i] * (1 - ax) * ay + grid[j + 1, i + 1] * ax * ay)
    on_gpu = g[:, 2] > 0.999
    cpu = cell_cpu[j, i] if cell_cpu is not None else np.zeros(len(ideal), bool)
    err = np.linalg.norm(g[on_gpu, :2] - view.distort(ideal[on_gpu]), axis=1)
    on_plate = np.all((ideal >= 0) & (ideal <= [1920, 1080]), 1)
    assert (on_gpu & on_plate).sum() > 0.6 * on_plate.sum() and err.max() < 0.2
    # every vertex the exact projection would draw is drawn by one of the two
    ex = view.distort(ideal)
    size = np.array([1920.0, 1080.0])
    back = view.undistort(ex)
    valid = (np.linalg.norm(back - ideal, axis=1) < 0.5) & np.all((ex >= -0.5 * size) & (ex <= 1.5 * size), 1)
    assert not (valid & ~on_gpu & ~cpu).any()
