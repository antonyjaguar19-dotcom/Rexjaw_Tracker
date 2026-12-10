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
