"""The workspaces, the Calc window and the cleaned-up plate (UI rebuild, Dec 2026)."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDoubleSpinBox  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui import theme  # noqa: E402
from rexjaw.ui.environments import ENVIRONMENTS, next_step  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from test_solve_few_points import make  # noqa: E402


@pytest.fixture
def win():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


@pytest.mark.parametrize("env", ENVIRONMENTS, ids=lambda e: e.name)
def test_environment_shows_its_panels_views_and_buttons(win, env):
    win.reg[env.aid].trigger()
    QApplication.processEvents()
    shown = {d.objectName() for d in win.docks if not d.isHidden()}
    assert shown == env.docks()
    assert win.reg[env.aid].shortcut().toString() == env.key
    assert win.view_area.layout_name == env.split
    assert len(win.control_bar.buttons) == sum(1 for b in env.buttons if b)   # no missing action
    more = [a for a in env.more if a]
    if more:                                    # the rest of its tools, in one menu
        in_menu = {a for a in win.control_bar.more.menu().actions() if not a.isSeparator()}
        assert in_menu == {win.reg[a] for a in more}
    assert len(win.control_bar.buttons) <= 12   # a short row, as in 3DE
    assert not set(a[0] for a in env.buttons if isinstance(a, tuple)) & set(more)
    assert win.env_bar.buttons[env.name].isChecked()


def test_no_hotkey_conflicts(win):
    assert not win.reg.conflicts()


def test_window_state_of_the_old_ui_is_ignored(win):
    import base64

    win.layouts.saved["old"] = base64.b64encode(bytes(win.saveState(0).data())).decode()
    assert not win.layouts.restore("old")


def _solver(win, **kw):
    s, *_ = make(**kw)
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(s.project.cameras[0].id)
    return win.extensions["solve_panel"]["panel"]


def test_calc_window_result_deviation_and_discard(win):
    panel = _solver(win, n_points=8)
    panel.start(wait=True)
    cw = win.calc_window
    assert "Average deviation" in cw.head.text() and not cw.b_use.isHidden()
    b = win.curves.deviation                     # the Deviation Browser: every point of the group
    assert len(b.view.deviation_refs) == 8 and b.view.average is not None
    assert all(p.solved for p in win.session.project.points())
    cw.discard()
    assert not any(p.solved for p in win.session.project.points())


def test_calc_window_says_why_it_failed(win):
    panel = _solver(win, n_points=4)
    panel.start(wait=True)
    assert win.calc_window.head.text() == "Not solved"
    assert "not enough points" in win.calc_window.text.toPlainText()


def test_discard_leaves_later_edits_alone(win):
    panel = _solver(win, n_points=8)
    panel.start(wait=True)
    win.session.set_attr(win.session.project.lenses[0].id, "focal_mm", 50.0)
    win.calc_window.discard()
    assert win.session.project.lenses[0].focal_mm == 50.0
    assert all(p.solved for p in win.session.project.points())


def test_next_step_follows_the_shot():
    s, cam, _ = make(7)
    assert "Add New > Sequence Camera" in next_step(s.project, None)
    cam.footage = "x.####.exr"
    assert "7 points tracked" in next_step(s.project, cam)


def test_names_only_on_selected_points(win):
    _solver(win, n_points=7)
    ov, ctl = win.track.overlay, win.track
    p = win.session.project.groups[0].points[0]
    assert ov._label(p, ctl.camera_id, 5, sel=False) == ""
    assert p.name in ov._label(p, ctl.camera_id, 5, sel=True)


def test_theme_keeps_number_boxes_readable():
    app = QApplication.instance() or QApplication([])
    old = app.styleSheet(), app.palette(), app.font()
    try:
        theme.apply(app)
        w = QDoubleSpinBox()
        w.setButtonSymbols(QDoubleSpinBox.NoButtons)
        w.resize(200, 24)
        w.show()
        app.processEvents()
        assert w.lineEdit().width() > 150     # a style sheet once squeezed it to 1 px
        w.close()
    finally:
        app.setStyleSheet(old[0])
        app.setPalette(old[1])
        app.setFont(old[2])


def test_fitted_plate_stays_fitted_when_the_view_is_split(win):
    vp = win.viewport
    vp.set_plate_size(1920, 1080)
    vp.fit()
    vp.resize(400, 300)
    vp._resized()
    x0, _ = vp.xf.image_to_widget(0, 0)
    x1, _ = vp.xf.image_to_widget(1920, 1080)
    assert x0 >= 0 and x1 <= vp.width()
    vp.xf.zoom_about(10, 10, 2.0)          # zoomed by hand: kept
    z = vp.xf.zoom
    vp.resize(500, 300)
    vp._resized()
    assert vp.xf.zoom == z


# ---------------------------------------------------------------- 3DE-style controls

def _ev(kind, x, y, mods, button=None):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    button = Qt.LeftButton if button is None else button
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, button, mods)


def _drag(vp, a, b, mods):
    from PySide6.QtCore import QEvent

    vp.mousePressEvent(_ev(QEvent.MouseButtonPress, *a, mods))
    vp.mouseMoveEvent(_ev(QEvent.MouseMove, *b, mods))
    vp.mouseReleaseEvent(_ev(QEvent.MouseButtonRelease, *b, mods))


@pytest.fixture
def shot(win):
    s, cam, _ = make(7)
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    win.playback.seek(1)
    win.viewport.set_plate_size(1920, 1080)
    win.viewport.resize(960, 540)
    win.viewport.xf.resize(960, 540)
    win.viewport.fit()
    win.browser.select([])
    return win


def _at(win, p, frame=None):
    t = p.tracks[win.camera_id]
    return win.viewport.xf.image_to_widget(*t.at(frame or win.playback.frame))


def test_ctrl_click_makes_a_point_and_a_plain_click_does_not(shot):
    from PySide6.QtCore import Qt

    n = len(list(shot.session.project.points()))
    _drag(shot.viewport, (40, 40), (40, 40), Qt.NoModifier)
    assert len(list(shot.session.project.points())) == n
    _drag(shot.viewport, (40, 40), (40, 40), Qt.ControlModifier)
    assert len(list(shot.session.project.points())) == n + 1


def test_alt_drag_selects_and_alt_click_picks_or_clears(shot):
    from PySide6.QtCore import Qt

    pts = list(shot.session.project.points())
    cx = shot.viewport.xf.cx
    _drag(shot.viewport, (0, 0), (960, 540), Qt.AltModifier)
    assert set(shot.browser.selected_ids()) == {p.id for p in pts}
    assert shot.viewport.xf.cx == cx                    # Alt+left no longer pans here
    x, y = _at(shot, pts[2])
    _drag(shot.viewport, (x, y), (x, y), Qt.AltModifier)
    assert shot.browser.selected_ids() == [pts[2].id]
    x, y = _at(shot, pts[0])
    _drag(shot.viewport, (x, y), (x, y), Qt.AltModifier | Qt.ShiftModifier)
    assert set(shot.browser.selected_ids()) == {pts[0].id, pts[2].id}
    _drag(shot.viewport, (2, 2), (2, 2), Qt.AltModifier)
    assert shot.browser.selected_ids() == []


def test_cut_before_and_after(shot):
    p = shot.session.project.groups[0].points[0]
    shot.browser.select([p.id])
    shot.playback.seek(20)
    shot.reg["track.cut_after"].trigger()
    assert p.tracks[shot.camera_id].frames.tolist() == list(range(1, 21))
    shot.playback.seek(5)
    shot.reg["track.cut_before"].trigger()
    assert p.tracks[shot.camera_id].frames.tolist() == list(range(5, 21))
    shot.session.undo()
    shot.session.undo()
    assert len(p.tracks[shot.camera_id].frames) == 60
    shot.reg["track.delete_curve"].trigger()
    assert p.tracks.get(shot.camera_id) is None or not len(p.tracks[shot.camera_id].frames)


def test_hide_from_display_area_and_back(shot):
    from rexjaw.core.track import data as D

    p = shot.session.project.groups[0].points[0]
    shot.browser.select([p.id])
    shot.reg["track.hide"].trigger()
    assert D.is_hidden(shot.session.project, p.id)
    shot.browser.select([])
    shot.reg["track.show_hidden"].trigger()
    assert not D.is_hidden(shot.session.project, p.id)


def test_direction_menus_stay_in_step_and_drive_the_track_button(shot, monkeypatch):
    shot.apply_layout("Tracking")
    ctl, seen = shot.track, []
    monkeypatch.setattr(ctl, "track", lambda d, ids=None: seen.append(d))
    ctl.set_direction("backward")
    assert not shot.control_bar.isVisible()        # F2 is 3DE's Manual Tracking window: no button row
    assert ctl.tracking_panel.direction.value() == "backward"
    shot.reg["track.run"].trigger()
    assert seen == ["backward"]


def test_next_and_previous_key_frame(shot):
    from rexjaw.core.track import data as D

    p = shot.session.project.groups[0].points[0]
    for f in (10, 30):
        shot.session.batch("k", D.set_key_cmds(shot.session.project, p, shot.camera_id, f, (100.0, 100.0)))
    shot.browser.select([p.id])
    shot.playback.seek(1)
    shot.reg["track.next_key"].trigger()
    assert shot.playback.frame == 10
    shot.reg["track.next_key"].trigger()
    assert shot.playback.frame == 30
    shot.reg["track.prev_key"].trigger()
    assert shot.playback.frame == 10


def test_new_camera_gets_a_lens_and_a_browse_button(win, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    win.reg["create.camera"].trigger()
    cam = win.session.project.cameras[0]
    assert cam.lens_id and win.camera_id == cam.id
    asked = []
    monkeypatch.setattr(win.footage, "browse", lambda: asked.append(win.camera_id))
    b = [x for x in win.attrs.body.findChildren(QPushButton) if x.text() == "Browse..." and x.isEnabled()]
    b[0].click()
    assert asked == [cam.id]
    win.reg["create.reference"].trigger()
    assert win.session.project.cameras[1].kind == "reference"


def test_view_all_deviation_curves_shows_the_average(shot):
    panel = shot.extensions["solve_panel"]["panel"]
    panel.start(wait=True)
    shot.browser.select([shot.session.project.groups[0].points[0].id])
    shot.reg["curves.deviation"].trigger()
    frames, mean = shot.curves.deviation.view.average
    assert len(shot.curves.deviation.view.deviation_refs) == 7 and len(frames) == 60
    assert mean.mean() == pytest.approx(panel.last_result.report.average_px, rel=0.02)


def test_parameter_adjustment_buttons(shot, monkeypatch):
    shot.reg["adjust.open"].trigger()
    w = shot.extensions["adjust_window"]["window"]
    runs = []
    monkeypatch.setattr(w, "start", lambda *a, **k: runs.append((w.mode.currentData(), [r.key for r in w.ranges()])))
    assert w.table.rowCount() == 0         # only parameters set to Adjust appear
    key = f"{shot.session.project.lenses[0].id}:focal_mm"
    w.set_param(key, True)
    w.brute_force_all()
    assert runs == [] and w.ranges()[0].method == "brute"
    w.adaptive_all()
    assert runs == [] and w.ranges()[0].method == "adaptive"
    w.b_start.click()
    assert runs and runs[0][1] == [key]
    w.tabs.setCurrentIndex(2)
    assert w.table.isRowHidden(w.row_of(key))
    w.close()


def test_calc_result_waits_for_use_result(win):
    """Alt+C: the finished solve is held; the project changes only on Use Result
    (one undo step); Discard or closing the Calc window leaves it unchanged."""
    panel = _solver(win, n_points=8)
    p = win.session.project
    depth = win.session.undo_stack.depth
    panel.start(wait=True, use=False)
    cw = win.calc_window
    assert panel.pending is not None and "Average deviation" in cw.head.text()
    assert not any(pt.solved for pt in p.points()) and win.session.undo_stack.depth == depth
    cw.use()
    assert all(pt.solved for pt in p.points()) and win.session.undo_stack.depth == depth + 1
    assert win.session.undo_stack.undo_label == "Solve" and panel.pending is None
    win.session.undo()
    panel.start(wait=True, use=False)
    cw.discard()
    assert panel.pending is None and not any(pt.solved for pt in p.points())
    assert win.session.undo_stack.depth == depth
    panel.start(wait=True, use=False)
    cw.reject()                                        # closing the window
    assert panel.pending is None and not any(pt.solved for pt in p.points())
    panel.start(wait=True, use=False)
    panel.use_result()                                 # Use Result on the Calc Settings panel
    assert all(pt.solved for pt in p.points())
    win.session.undo()
    panel.auto_use.setChecked(True)                    # "Use the result at once"
    panel.start(wait=True, use=False)
    assert all(pt.solved for pt in p.points()) and panel.pending is None
    panel.auto_use.setChecked(False)
    win.session.undo()


def test_adjust_starts_from_the_project_not_the_unused_search(shot, monkeypatch):
    shot.reg["adjust.open"].trigger()
    w = shot.extensions["adjust_window"]["window"]
    key = f"{shot.session.project.lenses[0].id}:focal_mm"
    cur = shot.session.project.lenses[0].focal_mm

    class _Best:
        shown_values = {key: cur + 7.0}
    w.result = type("R", (), {"best": _Best()})()
    starts = []
    monkeypatch.setattr(w, "start", lambda *a, **k: starts.append(w.ranges()[0].start))
    w.set_param(key, True)
    w.reload()
    w.b_start.click()
    assert starts == [pytest.approx(cur)]
    w.result = None
    w.close()


def test_panels_have_their_own_menus(win):
    """3DE style: Edit / View / ... menus along the top of the panels, holding
    the application's own actions (same shortcut, same on/off state)."""
    from rexjaw.ui.pane_menus import PANE_MENUS

    docks = {d.objectName(): d for d in win.docks}
    for name in ("dock.browser", "dock.track_points", "dock.track_settings", "dock.graph_editor",
                 "dock.solve", "dock.view3d_geometry", "dock.footage"):
        bar = docks[name].pane_menu
        titles = [m.text() for m in bar.actions()]
        spec = [t.lstrip("*") for t, _ in PANE_MENUS[name] if t != "@"]     # "@": the panel name's own menu
        assert titles == spec[:len(titles)] and titles, name
        for m in bar.actions():
            if m.text() == "Config":
                continue        # Config actions bind to their own pane/dock target
            for a in m.menu().actions():
                if not a.isSeparator() and a.menu() is None:
                    assert a in win.reg.actions.values(), (name, a.text())
    geo = docks["dock.view3d_geometry"].pane_menu
    lineup = next(m.menu() for m in geo.actions() if m.text() == "Lineup")
    assert win.reg["lineup.extract_vertex"] in lineup.actions()


def test_attribute_editor_tabs_follow_the_selection(win):
    """3DE: Project / Camera / Point Group / Point / Lens / 3D Model tabs at the
    bottom of the Attribute Editor."""
    from rexjaw.ui.attribute_editor import TABS

    s, ed = win.session, win.attrs
    assert [ed.tabs.tabText(i) for i in range(ed.tabs.count())] == [t for _, t in TABS]
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id)
    win.browser.selection_changed.emit([cam.id])
    assert ed.tabs.tabData(ed.tabs.currentIndex()) == "camera" and ed.ids == [cam.id]
    # a tab shows a node of its kind without changing the selection
    ed._tab_clicked([k for k, _ in TABS].index("lens"))
    assert ed.ids == [lens.id] and "lens_id" not in ed.fields
    ed._tab_clicked([k for k, _ in TABS].index("camera"))
    assert ed.ids == [cam.id]                         # remembered
    ed._tab_clicked(0)
    assert ed.ids == [s.project.id] and "units" in ed.fields
