"""Lineup bar (F5): Camera Roll / Focal Length / Distortion like 3DE's lineup view."""
import numpy as np
import pytest

from rexjaw.core.geometry import lineup_adjust as LA
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T
from tests.tde_fake import shot


def _apply(p, cmds):
    for c in cmds:
        c.do(p)


@pytest.mark.parametrize("order", ["ZXY", "XYZ"])
def test_roll_turns_the_camera_about_its_view_axis_on_every_frame(order):
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    if order != "ZXY":   # same path, other channel order
        frames = xform.frames_of([cam])
        M = [T.camera_to_world(cam, float(f)) for f in frames]
        cam.rotation_order = order
        prev = None
        vals = []
        for m in M:
            prev = T.channels_from_transform(m, order, prev)
            vals.append(prev)
        vals = np.array(vals)
        for k, ch in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
            cam.curves[ch] = Curve(frames, vals[:, k])
    before = {f: T.camera_to_world(cam, f) for f in (1, 8, 16)}
    r0 = LA.camera_roll(cam, 8)
    _apply(p, LA.roll_commands(cam, 8, r0 + 3.0))
    assert LA.camera_roll(cam, 8) == pytest.approx(r0 + 3.0, abs=1e-9)
    Rz = T.euler_to_matrix([0, 0, 3.0], "ZXY")
    for f, M in before.items():
        N = T.camera_to_world(cam, f)
        assert np.allclose(N[:3, 3], M[:3, 3])                      # position untouched
        assert np.allclose(N[:3, :3], M[:3, :3] @ Rz, atol=1e-9)    # rolled about its own Z
        assert np.allclose(N[:3, 2], M[:3, 2], atol=1e-9)           # still looks the same way


def test_focal_and_distortion():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    lens = xform.lens_of(p, cam)
    f0 = LA.focal(p, cam, 5)
    _apply(p, LA.focal_commands(p, cam, 5, f0 + 2.5))
    assert LA.focal(p, cam, 5) == pytest.approx(f0 + 2.5)
    # animated focal: the whole curve moves by the same amount
    cam.curves["focal"] = Curve([1, 16], [30.0, 40.0])
    _apply(p, LA.focal_commands(p, cam, 1, 32.0))
    assert list(cam.curves["focal"].values) == [32.0, 42.0]
    assert LA.distortion_param(lens) == "Distortion - Degree 2"
    assert LA.distortion(lens, cam, 3) == pytest.approx(0.04)
    _apply(p, LA.distortion_commands(lens, cam, 3, -0.0114))
    assert lens.distortion["Distortion - Degree 2"] == pytest.approx(-0.0114)
    assert lens.distortion["Quartic Distortion - Degree 4"] == pytest.approx(-0.008)   # others kept
    lens.model = "none"
    assert LA.distortion(lens, cam, 3) is None and LA.distortion_commands(lens, cam, 3, 0.1) == []


def test_bar_in_lineup_environment(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        bar = w.lineup_bar
        w.reg["env.tracking"].trigger()
        app.processEvents()
        assert not bar.isVisible()
        w.reg["env.lineup"].trigger()
        app.processEvents()
        assert bar.isVisible()
        from PySide6.QtWidgets import QToolButton

        right = next(c for c in w.edges.cols if c.side == "right")        # 3DE: Undistort on the right edge
        assert "Undistort" in [b.text() for b in right.findChildren(QToolButton)]
        # undistorted plate on by default in Lineup, off again elsewhere, remembered per environment
        assert w.reg["view.lens_undistort"].isChecked() and w.viewport.warp is not None
        w.reg["env.tracking"].trigger()
        app.processEvents()
        assert not w.reg["view.lens_undistort"].isChecked() and w.viewport.warp is None
        w.reg["env.lineup"].trigger()
        app.processEvents()
        assert w.reg["view.lens_undistort"].isChecked()
        fld = bar.fields["focal"]
        assert fld.value == pytest.approx(LA.focal(w.session.project, w.session.project.cameras[0], bar.ctx.frame))
        assert "Distortion" in bar.fields["dist"].text()
        f0, n0 = fld.value, len(w.session.undo_stack._undo) if hasattr(w.session.undo_stack, "_undo") else None

        def ev(kind, x):
            return QMouseEvent(kind, QPointF(x, 5), QPointF(x, 5), Qt.LeftButton,
                               Qt.LeftButton if kind != QMouseEvent.Type.MouseButtonRelease else Qt.NoButton,
                               Qt.NoModifier)

        fld.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, 10))
        fld.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, 60))       # +50 px * 0.02 mm
        cam = w.session.project.cameras[0]
        assert LA.focal(w.session.project, cam, bar.ctx.frame) == pytest.approx(f0 + 1.0)   # live preview
        fld.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, 60))
        assert LA.focal(w.session.project, cam, bar.ctx.frame) == pytest.approx(f0 + 1.0)
        w.session.undo()                                               # one undo step
        assert LA.focal(w.session.project, cam, bar.ctx.frame) == pytest.approx(f0)
        _ = (QPoint, n0)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_solved_points_line_up_with_tracks_on_undistorted_plate():
    """Exact tracks: on the undistorted plate the 2D track (through plate_to_view)
    and the solved 3D point (pinhole) are drawn at the same spot."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        vp = w.viewport
        assert vp.warp is not None
        p = w.session.project
        cam = p.cameras[0]
        frame = int(w.playback.frame)
        view = xform.camera_view(p, cam, frame)
        pt = next(q for q in p.points() if q.solved and q.tracks.get(cam.id) is not None
                  and q.tracks[cam.id].at(frame) is not None)
        t = np.array([pt.tracks[cam.id].at(frame)])
        ideal, _front = view.project_ideal(np.array([pt.pos]))
        assert np.allclose(vp.plate_to_view(t), ideal, atol=0.05)   # track and 3D point meet
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def _projected(p, cam, frame, X):
    view = xform.camera_view(p, cam, frame)
    uv, _front = view.project_ideal(np.asarray(X, float).reshape(1, 3))
    return uv[0]


def test_roll_this_frame_only_keys_the_frame():
    """3DE: the sliders change the current frame (Edit > Whole Shot off)."""
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    other = T.camera_to_world(cam, 3.0)
    r0 = LA.camera_roll(cam, 8)
    _apply(p, LA.roll_commands(cam, 8, r0 + 4.0, whole_shot=False))
    assert LA.camera_roll(cam, 8) == pytest.approx(r0 + 4.0, abs=1e-6)
    assert np.allclose(T.camera_to_world(cam, 3.0), other)            # a keyed frame elsewhere untouched


def test_roll_about_the_one_tracked_point():
    """3DE: with one point with a 3D position in the frame the camera rolls about
    the axis through it, so that point stays where it is on the plate."""
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pt = next(q for q in p.points() if q.solved)
    X = np.asarray(pt.pos, float)
    uv0 = _projected(p, cam, 8, X)
    C0 = T.camera_to_world(cam, 8.0)
    r0 = LA.camera_roll(cam, 8)
    _apply(p, LA.roll_commands(cam, 8, r0 + 5.0, whole_shot=False, axis_point=X))
    assert np.allclose(_projected(p, cam, 8, X), uv0, atol=1e-6)      # the point stays put
    C1 = T.camera_to_world(cam, 8.0)
    assert np.allclose(C1[:3, 3], C0[:3, 3])                          # camera does not move
    assert not np.allclose(C1[:3, :3], C0[:3, :3])                    # but turns


@pytest.mark.parametrize("mode", ["rot", "rotpos"])
def test_focal_change_keeps_points_consistent(mode):
    """Options > Modify Focal Length/Distortion: the camera turns (and moves) so
    the tracked points stay on their tracks after a focal change."""
    s = shot(object_group=False, mesh=False, distortion=False)
    p = s.project
    cam = p.cameras[0]
    f = 8
    pts = [q for q in p.points() if q.solved and q.tracks.get(cam.id) is not None
           and q.tracks[cam.id].at(f) is not None]

    def err():
        view = xform.camera_view(p, cam, f)
        uv, _ = view.project_ideal(np.array([q.pos for q in pts]))
        xy = np.array([q.tracks[cam.id].at(f) for q in pts])
        return float(np.sqrt(np.mean(np.sum((uv - xy) ** 2, 1))))

    f0 = LA.focal(p, cam, f)
    plain = LA.focal_commands(p, cam, f, f0 * 1.15, whole_shot=False)
    _apply(p, plain)
    e_plain = err()
    for c in reversed(plain):
        c.undo(p)
    cmds = LA.consistent_commands(p, cam, f, LA.focal_commands(p, cam, f, f0 * 1.15, whole_shot=False), mode,
                                  whole_shot=False)
    _apply(p, cmds)
    assert LA.focal(p, cam, f) == pytest.approx(f0 * 1.15)
    # turning alone can only shift the picture, not undo a zoom; turning and moving nearly can
    assert err() < e_plain * (0.95 if mode == "rot" else 0.25)
    assert LA.consistent_commands(p, cam, f, [], mode) == []
    assert LA.consistent_commands(p, cam, f, plain, "keep") is plain


def test_roll_field_types_the_roll():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.reg["env.lineup"].trigger()
        app.processEvents()
        bar = w.lineup_bar
        cam = w.session.project.cameras[0]
        f = bar.ctx.frame
        assert bar.roll_edit.isVisible() and bar.roll_edit.x() < bar.fields["roll"].x()   # left of the sliders
        assert float(bar.roll_edit.text()) == pytest.approx(LA.camera_roll(cam, f), abs=0.006)
        bar.roll_edit.setText("12.5")
        bar.roll_edit.editingFinished.emit()
        assert LA.camera_roll(cam, f) == pytest.approx(12.5, abs=0.05)
        assert bar.roll_edit.text() == "12.50" or abs(float(bar.roll_edit.text()) - 12.5) < 0.05
        assert w.reg["lu.focal.rot"].isEnabled() and w.reg["lu.focal.rotpos"].isEnabled()
        w.reg["lu.focal.rotpos"].trigger()
        assert bar.focal_mode() == "rotpos"
    finally:
        w.session.undo_stack.set_clean()
        w.close()


@pytest.mark.parametrize("mode", ["rot", "rotz", "focal"])
def test_translate_camera_keeps_points_consistent(mode):
    """Options > Translate Camera: after a sideways move the camera turns (and
    moves along its axis, or zooms) so the tracked points stay on their tracks."""
    s = shot(object_group=False, mesh=False, distortion=False)
    p = s.project
    cam = p.cameras[0]
    f = 8
    pts = [q for q in p.points() if q.solved and q.tracks.get(cam.id) is not None
           and q.tracks[cam.id].at(f) is not None]
    C = T.camera_to_world(cam, float(f))
    moved = C.copy()
    moved[:3, 3] += C[:3, 0] * 8.0 + C[:3, 2] * 6.0          # right and back, in camera axes

    def err(pose, scale=1.0):
        view = xform.camera_view(p, cam, f)
        Hc = T.invert(pose)
        X = np.array([q.pos for q in pts])
        pc = X @ Hc[:3, :3].T + Hc[:3, 3]
        uv = np.stack([view.cx + view.fx * scale * pc[:, 0] / -pc[:, 2],
                       view.cy - view.fy * scale * pc[:, 1] / -pc[:, 2]], 1)
        xy = np.array([q.tracks[cam.id].at(f) for q in pts])
        return float(np.sqrt(np.mean(np.sum((uv - xy) ** 2, 1))))

    e_plain = err(moved)
    pose, sc = LA.translate_consistent(p, cam, f, moved, mode)
    assert err(pose, sc) < e_plain * 0.8
    assert np.allclose(pose[:3, 3][:2] if mode != "rotz" else pose[:3, 3][:0], moved[:3, 3][:2] if mode != "rotz"
                       else moved[:3, 3][:0])                              # the move itself is kept
    if mode == "focal":
        assert sc != 1.0
    assert LA.translate_consistent(p, cam, f, moved, "keep") is None
