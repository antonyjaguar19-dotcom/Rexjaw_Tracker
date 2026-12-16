"""Regression tests for all 3DEqualizer UI/functional audit fixes."""
from __future__ import annotations

import logging
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.export.demo import solved_shot  # noqa: E402
from rexjaw.core.lens import LensContext  # noqa: E402
from rexjaw.core.lens.calib_grid import calibrate_grid, chart_homography, detect_grid, render_chart  # noqa: E402
from rexjaw.core.track import masks as Mk  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    s = solved_shot(tmp_path / "shot", lens_model="radial_standard_deg4",
                    distortion={"Distortion - Degree 2": 0.05})
    w.session.adopt(s.project, dirty=False)
    cam = w.session.project.cameras[0]
    w.set_active_camera(cam.id)
    w.playback.seek((int(cam.first_frame) + int(cam.last_frame)) // 2)
    w.show()
    QApplication.processEvents()
    yield w
    for ename in ("solve_panel", "pivot_editor"):
        if ename in w.extensions:
            p = w.extensions[ename]["panel"]
            if p.running:
                p.cancel()
                while p.running:
                    QApplication.processEvents()
    w.session.undo_stack.set_clean()
    w.close()


def test_calib_grid_single_frontal_chart_bounds_focal_and_dg_calc(win, caplog):
    ctx = LensContext(320, 180, (36.0, 20.25), 1.0, focal_mm=35.0)
    H = chart_homography(ctx, (10, 7), fill=0.8, tilt_deg=(0, 0, 0))
    img = render_chart("radial_standard_deg4", {"Distortion - Degree 2": 0.02}, ctx, H, (10, 7), supersample=2)
    det = detect_grid(img, (9, 6), frame=1001)
    assert det is not None
    res = calibrate_grid("radial_standard_deg4", [det], ctx, solve_focal=True)
    assert 0.1 <= res.focal_mm <= 5000.0

    win.reg["env.lens"].trigger()
    QApplication.processEvents()
    with caplog.at_level(logging.ERROR):
        win.reg["dg.calc"].trigger()
        QApplication.processEvents()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    cam = win.active_camera()
    lens = win.session.project.find(cam.lens_id)
    assert 0.1 <= lens.focal_mm <= 5000.0


def test_constraints_creation_with_2_and_3_points(win, caplog):
    win.reg["env.orientation"].trigger()
    QApplication.processEvents()
    pts = [p.id for p in win.session.project.points()][:3]
    win.browser.select(pts)
    with caplog.at_level(logging.ERROR):
        c_plane = win.orientation_window.create_constraint("plane", {"name": "Pl1", "weight": 2.0})
        assert c_plane is not None and c_plane.kind == "plane" and set(c_plane.point_ids) == set(pts)
        assert win.orientation_window.create_constraint("distance") is None
        win.reg["solve.add_constraint"].trigger()
        win.browser.select(pts[:2])
        c_dist = win.orientation_window.create_constraint("distance", {"name": "D1", "value": 150.0, "weight": 1.5})
        assert c_dist is not None and c_dist.kind == "distance" and len(c_dist.point_ids) == 2
        assert c_dist.value == pytest.approx(150.0)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    win.session.undo()
    assert all(c.id != c_dist.id for c in win.session.project.constraints)


def test_orientation_persp_toggles_ortho_projection(win):
    win.reg["env.orientation"].trigger()
    QApplication.processEvents()
    ow = win.orientation_window
    v = ow._pane().content
    assert not v.vc.is_ortho and win.reg["or.view.persp"].isChecked()
    assert v.vc.proj_matrix()[3, 3] == pytest.approx(0.0)
    win.reg["or.view.persp"].trigger()
    assert v.vc.is_ortho and not win.reg["or.view.persp"].isChecked()
    assert v.vc.proj_matrix()[3, 3] == pytest.approx(1.0)
    win.reg["or.view.persp"].trigger()
    assert not v.vc.is_ortho and win.reg["or.view.persp"].isChecked()


def test_distortion_reset_matrix_creates_a_small_released_grid(win):
    win.reg["env.lens"].trigger()
    QApplication.processEvents()
    dw = win.distortion_window
    assert dw.matrix() is None
    win.reg["dg.reset_matrix"].trigger()
    m = dw.matrix()
    assert m is not None and (m["cols"], m["rows"]) == (4, 4)
    assert len(m["pts"]) == 16 and all(s == "released" for s in m["status"])
    win.session.undo()
    assert dw.matrix() is None


def test_autotracking_mask_remove_keyframe_visibility_and_sync(win):
    win.reg["env.autotracking"].trigger()
    QApplication.processEvents()
    cam = win.active_camera()
    aw = win.autotracking_window
    f0 = int(cam.first_frame)
    f1 = f0 + 4
    poly = [[10.0, 10.0], [80.0, 10.0], [80.0, 80.0], [10.0, 80.0]]
    m = Mk.new_mask(cam.id, poly, f0, f0, int(cam.last_frame), "AutoMask")
    m["auto"] = True
    m["spline"] = True
    m["linear"] = [False] * 4
    m = Mk.keyed_mask(m, f1, [[20.0, 20.0], [90.0, 20.0], [90.0, 90.0], [20.0, 90.0]])
    mid, cmd = Mk.add_mask_cmd(m)
    win.session.batch("Add auto mask", [cmd])
    aw._tool().selected = {mid}

    win.playback.seek(f0 + 2)
    win.reg["at.toggle_visibility"].trigger()
    saved = Mk.masks_for(win.session.project, cam.id, auto=True)[mid]
    assert Mk.mask_visible_at(saved, f0) is True
    assert Mk.mask_visible_at(saved, f0 + 2) is False
    assert Mk.MaskSet([saved]).covered(f0, 40.0, 40.0) is True
    assert Mk.MaskSet([saved]).covered(f0 + 2, 40.0, 40.0) is False

    win.playback.seek(f1)
    win.reg["at.remove_keyframe"].trigger()
    saved2 = Mk.masks_for(win.session.project, cam.id, auto=True)[mid]
    assert str(f1) not in saved2["keys"] and str(f0) in saved2["keys"]


def test_manual_tracking_images_dragging_and_ic_anim_dialog(win):
    win.reg["env.tracking"].trigger()
    QApplication.processEvents()
    act = win.reg["mt.images_dragging"]
    assert act.isEnabled() and act.isChecked()
    cam = win.active_camera()
    win._show_frame(win.playback.frame)
    strip = win.playback_bar.strip
    act.trigger()
    assert not act.isChecked()
    e_down = QMouseEvent(QMouseEvent.MouseButtonPress, QPointF(20.0, 20.0), QPointF(20.0, 20.0),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    strip.mousePressEvent(e_down)
    win.playback.seek(int(cam.first_frame))
    assert win.viewport._image is None
    e_up = QMouseEvent(QMouseEvent.MouseButtonRelease, QPointF(20.0, 20.0), QPointF(20.0, 20.0),
                       Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    strip.mouseReleaseEvent(e_up)
    win._show_frame(int(cam.first_frame))

    dlg = win.manual_tracking.anim_img_ctrls()
    assert dlg is not None and dlg.isVisible()
    dlg.spins["ic_exposure"].setValue(0.75)
    assert "ic_exposure" in win.active_camera().curves
    dlg.close()


def test_outliers_drawer_swing_playback_and_timedeck_markers(win):
    win.reg["solve.find_outliers"].trigger()
    QApplication.processEvents()
    dock_out = next(d for d in win.docks if d.objectName() == "dock.solve_outliers")
    assert dock_out.isVisible()

    pb = win.playback
    pb.is_ready = lambda _f: True
    pb.set_range(1, 4)
    pb.seek(3)
    win.playback_bar.a_swing.setChecked(True)
    assert pb.swing and not pb.loop
    pb.realtime = False
    pb.fps = 1000.0
    pb.play(1)
    from time import sleep
    seen = []
    for _ in range(6):
        sleep(0.005)
        pb._tick()
        seen.append(pb.frame)
    assert seen == [4, 3, 2, 1, 2, 3] and pb.direction == 1
    pb.stop()
    win.playback_bar.reset_range()
    win.playback.seek(1005)

    win.reg["frames.root_a"].trigger()
    win.reg["lineup.store_pose"].trigger()
    strip = win.playback_bar.strip
    strip.reload()
    assert strip.rootframes[0] == win.playback.frame
    assert win.playback.frame in strip.pose_frames
    assert "(ROOTFRAME A)" in win.status_line.text()
    strip.grab()


def test_status_hints_pop_up_over_the_views(win):
    """A hint like 'select a point first' is shown over the views too, not only
    in the status bar, so a command that cannot run never looks dead."""
    win.statusBar().showMessage("Remove Keyframe: no keyframe at frame 1001.", 5000)
    QApplication.processEvents()
    assert win.toast.isVisible()
    assert "no keyframe" in win.toast.text()
    win.toast.enabled = False
    win.toast.hide()
    win.statusBar().showMessage("another hint", 5000)
    QApplication.processEvents()
    assert not win.toast.isVisible()


def test_switching_windows_does_not_claim_a_reset(win):
    win.statusBar().clearMessage()
    win.reg.actions["env.lineup"].trigger()
    QApplication.processEvents()
    assert "reset to defaults" not in win.statusBar().currentMessage()


def test_deform_track_button_opens_the_tool(win):
    from rexjaw.core.track import edit_scripts as ES

    mt = win.manual_tracking
    g = next(x for x in win.session.project.groups if x.kind == "camera")
    win.browser.select([g.points[0].id])
    QApplication.processEvents()
    win.reg.actions["mt.deform_tool"].trigger()
    QApplication.processEvents()
    pan = mt._deform_panel
    assert pan.isVisible()
    assert not pan.buttons["deform"].isEnabled()        # buffer the track first
    pan.buttons["buffer"].click()
    QApplication.processEvents()
    cam = win.active_camera()
    assert ES.deform_state(win.session.project, g.points[0].id, cam.id) is not None
    assert pan.buttons["deform"].isEnabled()
    assert "buffered" in pan.info.text()
    pan.close()
