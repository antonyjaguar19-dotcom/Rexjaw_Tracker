"""Phase 3 UI: actions, tools, panels, overlay, zoom window and frame strip.

Gate 2: a scripted run tracks 40 points over 200 frames through the same
code paths the UI uses (point tool placement, Track menu action, worker
thread, PlateManager decoding), without errors, and one undo reverts it.
"""
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core import image_io  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.track import data as D  # noqa: E402
from rexjaw.core.track import masks as Mk  # noqa: E402
from rexjaw.core.track.synthetic import make_shot  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

FIRST = 1001


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    folder = tmp_path_factory.mktemp("track_plate")
    shot = make_shot(560, 400, 200, 40, first=FIRST, seed=11, border=100)
    for f, img in shot.frames.items():
        image_io.write(str(folder / f"syn.{f:04d}.exr"), img, half=False)
    return folder / f"syn.{FIRST:04d}.exr", shot


def _window(plate_path):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.footage._set_footage(str(plate_path))
    win.playback.seek(FIRST)
    return win, win.track


def _mouse(kind, wx, wy, mods=Qt.NoModifier, button=Qt.LeftButton):
    t = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    btns = Qt.NoButton if kind == "release" else button
    return QMouseEvent(t, QPointF(wx, wy), QPointF(wx, wy), button, btns, mods)


def _click(tool, vp, x, y, mods=Qt.NoModifier):
    """Click at plate (x, y) through the tool as the viewport would."""
    wx, wy = vp.xf.image_to_widget(*vp.plate_to_view(np.array([[x, y]]))[0])
    ix, iy = vp.xf.widget_to_image(wx, wy)
    tool.press(_mouse("press", wx, wy, mods), ix, iy)
    tool.release(_mouse("release", wx, wy, mods), ix, iy)


def _drag(tool, vp, a, b, mods=Qt.NoModifier):
    pts = [vp.xf.image_to_widget(*vp.plate_to_view(np.array([p]))[0]) for p in (a, b)]
    (wx0, wy0), (wx1, wy1) = pts
    assert tool.press(_mouse("press", wx0, wy0, mods), *vp.xf.widget_to_image(wx0, wy0))
    for k in range(1, 6):
        wx, wy = wx0 + (wx1 - wx0) * k / 5, wy0 + (wy1 - wy0) * k / 5
        tool.move(_mouse("move", wx, wy, mods), *vp.xf.widget_to_image(wx, wy))
    tool.release(_mouse("release", wx1, wy1, mods), *vp.xf.widget_to_image(wx1, wy1))


def test_hotkeys_from_the_pool_without_conflicts(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    reg = win.reg
    mine = {a: reg.hotkeys.get(a) for a in reg.actions if a.startswith("track.") and reg.hotkeys.get(a)}
    pool = {"PgUp", "PgDown", "Ctrl+E", "Ctrl+B", ",", ".", "T", "Shift+T", "Ctrl+T", "Ctrl+.", "K", "Shift+K", "E", "Shift+E", "M", "Ctrl+M", "Ctrl+D", "Up", "Down",  # M12: Stop moved from Alt+T (menu mnemonic)
            "Ctrl+Shift+T", "Q", "W", "R", "D", "Y", "A", "S"}
    assert set(mine.values()) <= pool and len(mine) == len(set(mine.values()))
    assert reg.hotkeys.conflicts(list(reg.actions)) == {}
    win.close()


def test_gate2_forty_points_two_hundred_frames_one_undo(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    s = win.session
    cam = win.active_camera()
    assert (cam.first_frame, cam.last_frame) == (FIRST, FIRST + 199)
    vp = win.viewport
    # place 40 points with the point tool, as an artist clicking on the plate
    for xy in shot.truth[:, 0]:
        _click(ctl.point_tool, vp, *xy, Qt.ControlModifier)
    pts = list(s.project.points())
    assert len(pts) == 40 and all(p.tracks[cam.id].keyed.all() for p in pts)
    depth = s.undo_stack.depth
    ctl.select([p.id for p in pts])
    t0 = time.perf_counter()
    win.reg["track.forward"].trigger()
    assert ctl.busy or ctl.run is not None
    assert ctl.wait(600)
    dt = time.perf_counter() - t0
    assert s.undo_stack.depth == depth + 1
    assert s.undo_stack.undo_label == "Track 40 points forwards"
    worst = 0.0
    for i, p in enumerate(pts):
        t = p.tracks[cam.id]
        assert len(t.frames) == 200 and t.valid.all(), (p.name, len(t.frames), ctl.last_summary)
        worst = max(worst, float(np.hypot(*(t.xy - shot.truth[i, t.frames - FIRST]).T).max()))
    print(f"gate 2: 40 points x 200 frames in {dt:.1f} s, max error {worst:.4f} px")
    assert worst < 0.1
    s.undo()
    assert all(len(p.tracks[cam.id].frames) == 1 for p in pts)
    assert all(D.quality_channel(cam.id) not in p.curves or len(p.curves[D.quality_channel(cam.id)]) <= 1
               for p in pts)
    s.redo()
    assert all(len(p.tracks[cam.id].frames) == 200 for p in pts)
    s.undo_stack.set_clean()
    win.close()


@pytest.mark.parametrize("new", [False, True])
def test_stop_commits_partial_run(app, plate, new):
    path, shot = plate
    win, ctl = _window(path)
    for xy in shot.truth[:3, 0]:
        ctl.place(*xy, new_point=True)
    ctl.select([p.id for p in win.session.project.points()])
    ctl.new_tracker = new
    seen = []
    # the new tracker measures the picture's motion first: there is nothing to keep before it tracks

    def stop_soon(info):
        if info.get("what", "Tracking") == "Tracking" and info.get("points"):
            seen.append(info.get("frame"))
            if len(seen) == 5:
                ctl.stop()

    ctl.progress.connect(stop_soon)
    ctl.track("forward")
    assert ctl.wait(120)
    t = next(win.session.project.points()).tracks[win.camera_id]
    # the new tracker may have reached the end and be checking its way back by now; where it
    # is cut off is tested in test_team_solve.py
    assert 2 < len(t.frames) and (new or len(t.frames) < 200)
    assert "stopped by the artist" in ctl.last_summary
    win.session.undo_stack.set_clean()
    win.close()


def test_point_tool_handles_and_manual_keys(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    vp, tool, s = win.viewport, ctl.point_tool, win.session
    x, y = shot.truth[0, 0]
    _click(tool, vp, x, y, Qt.ControlModifier)
    p = ctl.current_point()
    assert p is not None and p.tracks[ctl.camera_id].at(FIRST) == pytest.approx((x, y))
    # resize the pattern box by dragging its corner
    st = D.settings_for(s.project, p.id)
    corner = (x + st.pattern_w / 2, y + st.pattern_h / 2)
    _drag(tool, vp, corner, (x + 15, y + 12))
    st = D.settings_for(s.project, p.id)
    assert (st.pattern_w, st.pattern_h) == pytest.approx((30, 24), abs=0.6)
    # rotate with the knob above the box
    knob = tool.handles(p)["rotate"]
    _drag(tool, vp, knob, (x + 40, y))
    assert D.settings_for(s.project, p.id).angle == pytest.approx(90, abs=1)
    # drag the centre: moves the key on this frame
    _drag(tool, vp, (x, y), (x + 2.5, y - 1.5))
    assert p.tracks[ctl.camera_id].at(FIRST) == pytest.approx((x + 2.5, y - 1.5), abs=0.05)
    # manual mode: a click keys the selected point and steps a frame
    ctl.actions["manual"].trigger()
    assert ctl.manual_mode
    for k in range(3):
        _click(tool, vp, x + 4 * k, y)
    assert win.playback.frame == FIRST + 3
    win.playback.seek(FIRST + 6)
    _click(tool, vp, x + 24, y)
    t = p.tracks[ctl.camera_id]
    assert t.frames.tolist() == list(range(FIRST, FIRST + 7)) and t.keyed.sum() == 4
    assert not t.keyed[4] and x + 8 < t.xy[4, 0] < x + 24   # interpolated between the keys
    ctl.actions["manual"].trigger()
    # hotkey actions: toggle valid, key, end track, delete frame
    win.playback.seek(FIRST + 4)
    win.reg["track.toggle_valid"].trigger()
    assert not p.tracks[ctl.camera_id].valid[4]
    win.reg["track.toggle_key"].trigger()
    assert p.tracks[ctl.camera_id].keyed[4] and p.tracks[ctl.camera_id].valid[4]
    win.reg["track.end_here"].trigger()        # 3DE endframe: off up to the next key (a startframe)
    t = p.tracks[ctl.camera_id]
    assert not t.valid[5] and t.valid[6] and t.keyed[6]
    assert D.endframes(s.project, p.id, ctl.camera_id) == [FIRST + 4]
    win.reg["track.delete_frame"].trigger()
    assert FIRST + 4 not in p.tracks[ctl.camera_id].frames
    # a plain click on the plate adds no point (it puts the selected one there); Ctrl+click adds one; [ and ] step through them
    _click(tool, vp, x + 100, y + 50)
    assert len(list(s.project.points())) == 1
    _click(tool, vp, x + 100, y + 50, Qt.ControlModifier)
    assert len(list(s.project.points())) == 2
    win.reg["track.prev_point"].trigger()
    assert ctl.current_point().id == p.id
    s.undo_stack.set_clean()
    win.close()


def test_mask_tool_rect_polygon_and_vertex_key(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    vp = win.viewport
    win.reg["track.mask_tool"].trigger()
    assert vp.tool is ctl.mask_tool
    _drag(ctl.mask_tool, vp, (100, 100), (160, 140))
    masks = Mk.masks_for(win.session.project, ctl.camera_id)
    assert len(masks) == 1
    (mid, m), = masks.items()
    assert m["first"] == FIRST and m["last"] == FIRST + 199
    for xy in ((300, 100), (360, 100), (330, 160)):
        _click(ctl.mask_tool, vp, *xy)
    wx, wy = vp.xf.image_to_widget(330, 160)
    ctl.mask_tool.double_click(_mouse("press", wx, wy), *vp.xf.widget_to_image(wx, wy))
    assert len(Mk.masks_for(win.session.project, ctl.camera_id)) == 2
    win.playback.seek(FIRST + 20)
    _drag(ctl.mask_tool, vp, (160, 140), (170, 150))
    m = Mk.masks_for(win.session.project, ctl.camera_id)[mid]
    assert set(m["keys"]) == {str(FIRST), str(FIRST + 20)}
    assert Mk.mask_polygon(m, FIRST + 20)[2] == pytest.approx([170, 150], abs=0.1)
    # the masks list shows both; unticking disables a mask
    panel = ctl.tracking_panel
    panel.refresh()
    assert panel.masks.count() == 2
    win.reg["track.mask_tool"].trigger()
    assert vp.tool is ctl.point_tool
    win.session.undo_stack.set_clean()
    win.close()


def test_points_panel_filters_sets_and_batches(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    s = win.session
    for xy in shot.truth[:5, 0]:
        ctl.place(*xy, new_point=True)
    pts = list(s.project.points())
    panel = ctl.points_panel
    panel.refresh()
    assert panel.table.rowCount() == 5
    panel.f_name.setText("1")      # 3DE names new points with numbers
    assert panel.table.rowCount() == 1
    panel.f_name.setText("")
    # named sets
    ctl.select([pts[0].id, pts[1].id])
    panel.set_combo.setEditText("Ground")
    panel.set_save()
    assert D.point_sets(s.project) == {"Ground": [pts[0].id, pts[1].id]}
    panel.refresh()
    panel.f_set.setCurrentIndex(panel.f_set.findData("Ground"))
    panel.refresh()
    assert panel.table.rowCount() == 2
    panel.f_set.setCurrentIndex(0)
    ctl.select([pts[4].id])
    panel.set_combo.setEditText("Ground")
    panel.set_add()
    assert len(D.point_sets(s.project)["Ground"]) == 3
    ctl.select([])
    panel.set_select()
    assert {p.id for p in ctl.selected_points()} == {pts[0].id, pts[1].id, pts[4].id}
    # table selection drives the browser selection
    panel.refresh()
    panel.table.selectRow(2)
    assert len(ctl.selected_points()) == 1
    # batch: weight, fades, move to group, lock, hide
    ctl.select([p.id for p in pts[:2]])
    panel.weight.setValue(3.0)
    panel.set_weight()
    from rexjaw.core.track import weights as W
    assert W.static_weight(pts[0], ctl.camera_id) == 3.0 and W.static_weight(pts[1], ctl.camera_id) == 3.0
    win.playback.seek(FIRST + 1)
    for p in pts[:2]:
        ctl.place(*p.tracks[ctl.camera_id].xy[0])  # two-frame tracks on the current point
    panel.fade_in.setValue(2)
    panel.set_fades()
    assert D.settings_for(s.project, pts[0].id).fade_in == 2
    assert W.settings(pts[0], ctl.camera_id).timeline and W.settings(pts[0], ctl.camera_id).fade_in == 2
    g2 = s.add_group("object")
    panel.refresh()
    panel.move_to_group(g2.id)
    assert {p.id for p in g2.points} == {pts[0].id, pts[1].id}
    s.undo()
    assert not g2.points
    panel.refresh()
    for r in range(panel.table.rowCount()):
        if panel.table.item(r, 0).data(Qt.UserRole + 7) == pts[2].id:
            panel.table.item(r, 6).setCheckState(Qt.Checked)
            panel.table.item(r, 7).setCheckState(Qt.Checked)
    assert D.is_locked(pts[2]) and D.is_hidden(s.project, pts[2].id)
    # delete frames in a range for the selection
    ctl.select([pts[0].id])
    panel.d_first.setValue(FIRST + 1)
    panel.d_last.setValue(FIRST + 1)
    panel.d_keys.setChecked(True)
    panel.delete_range()
    assert pts[0].tracks[ctl.camera_id].frames.tolist() == [FIRST]
    # settings panel edits the selected points
    ctl.select([pts[3].id])
    tp = ctl.tracking_panel
    tp.refresh()
    tp.w["mode"].setCurrentIndex(tp.w["mode"].findData("marker"))
    tp.w["mode"].activated.emit(tp.w["mode"].currentIndex())
    assert D.settings_for(s.project, pts[3].id).mode == "marker"
    tp.w["search_w"].setValue(81)
    assert D.settings_for(s.project, pts[3].id).search_w == 81
    s.undo_stack.set_clean()
    win.close()


def test_strip_paints_valid_and_overlay_zoom_draw(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    p = ctl.place(*shot.truth[0, 0], new_point=True)
    ctl.track("forward")
    assert ctl.wait(120)
    ctl.select([p.id])
    win.playback.set_range(FIRST, FIRST + 199)
    strip = ctl.strip
    strip.resize(90 + 4 + 200 * 3, 60)
    t = p.tracks[ctl.camera_id]
    n = len(t.frames)
    assert n >= 2

    def fx(f):
        return 90 + (f - FIRST + 0.5) * 3

    f_last = int(t.frames[-1])
    strip.mousePressEvent(_mouse("press", fx(FIRST + 1), 8))
    strip.mouseMoveEvent(_mouse("move", fx(f_last), 8))
    strip.mouseReleaseEvent(_mouse("release", fx(f_last), 8))
    t = p.tracks[ctl.camera_id]
    assert t.valid[0] and not t.valid[1:].any()
    strip.mousePressEvent(_mouse("press", fx(FIRST + 50), 8, button=Qt.RightButton))
    assert win.playback.frame == FIRST + 50
    win.session.undo()
    assert p.tracks[ctl.camera_id].valid.all()
    # draw the overlay, the strip and the zoom window
    win.playback.seek(FIRST)
    img = QImage(640, 480, QImage.Format_ARGB32)
    painter = QPainter(img)
    ctl.overlay.draw(painter, win.viewport.xf, FIRST)
    painter.end()
    strip.grab()
    win.plates.frame_blocking(win.active_camera(), FIRST, 1)
    st = ctl.zoom.state()
    assert st is not None and st[0].id == p.id
    ctl.zoom.resize(200, 200)
    ctl.zoom.grab()
    win.session.undo_stack.set_clean()
    win.close()


def test_tools_and_overlay_follow_the_undistorted_view(app, plate):
    path, shot = plate
    win, ctl = _window(path)
    vp = win.viewport
    shift = np.array([12.0, -7.0])
    vp.set_warp(np.zeros((2, 2, 2), np.float32), (0, 0, 560, 400),
                lambda xy: np.asarray(xy) + shift, lambda xy: np.asarray(xy) - shift)
    x, y = shot.truth[0, 0]
    # click where the plate point is drawn in the warped view
    wx, wy = vp.xf.image_to_widget(x + shift[0], y + shift[1])
    ix, iy = vp.xf.widget_to_image(wx, wy)
    ctl.point_tool.press(_mouse("press", wx, wy, Qt.ControlModifier), ix, iy)
    ctl.point_tool.release(_mouse("release", wx, wy, Qt.ControlModifier), ix, iy)
    p = ctl.current_point()
    assert p.tracks[ctl.camera_id].at(FIRST) == pytest.approx((x, y))
    assert ctl.overlay.to_widget([(x, y)])[0] == pytest.approx([wx, wy])
    vp.set_warp(None)
    win.session.undo_stack.set_clean()
    win.close()
