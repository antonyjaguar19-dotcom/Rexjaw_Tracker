"""Lineup with a lidar scan stays interactive.

- A lineup drag only updates the views while the mouse moves; the panels hear
  about the change once, on release (one undo step).
- While dragging, a heavy scan draws its lighter copy, as during playback.
- Extract Vertex over the plate projects a heavy scan once per camera state,
  not on every mouse move, and finds the same vertex as before.
"""
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent

from rexjaw.core.geometry import heavy
from rexjaw.core.geometry.mesh import MeshData
from tests.tde_fake import shot


def _win():
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    w.session.adopt(shot(object_group=False, mesh=False).project, None, dirty=True)
    w.reg["env.lineup"].trigger()
    app.processEvents()
    return app, w


def _ev(kind, x, y, button, mods):
    buttons = Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else button
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, mods)


def test_lineup_drag_tells_the_panels_once_on_release():
    app, w = _win()
    try:
        calls = []
        w.session.subscribe(lambda: calls.append(1))
        vp = w.viewport
        ctx = w.view3d
        cx, cy = vp.width() / 2, vp.height() / 2
        vp.mousePressEvent(_ev(QMouseEvent.Type.MouseButtonPress, cx, cy, Qt.LeftButton, Qt.ShiftModifier))
        assert ctx.interacting
        for k in range(5):
            vp.mouseMoveEvent(_ev(QMouseEvent.Type.MouseMove, cx + 8 * k, cy, Qt.LeftButton, Qt.ShiftModifier))
        assert calls == []                       # moves: only the views follow
        vp.mouseReleaseEvent(_ev(QMouseEvent.Type.MouseButtonRelease, cx + 32, cy, Qt.LeftButton,
                                 Qt.ShiftModifier))
        assert not ctx.interacting and len(calls) >= 1
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_heavy_scan_draws_lighter_while_dragging():
    from rexjaw.ui.view3d.scene_draw import PLAYBACK_DIVISOR, display_data

    n = 420
    x, z = np.meshgrid(np.linspace(0, 100, n), np.linspace(0, 100, n))
    V = np.c_[x.ravel(), np.zeros(n * n), z.ravel()]
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    md = MeshData(V, np.r_[np.c_[a, b, c], np.c_[a, c, d]], np.zeros((0, 2), np.int64), "scan")

    class Prefs:
        heavy_display_tris = 100_000

    class Ctx:
        window = type("W", (), {"prefs": Prefs(), "playback": None})()
        interacting = False

        def mesh_data(self, _m):
            return md

    ctx = Ctx()
    still = display_data(ctx, None)
    ctx.interacting = True
    moving = display_data(ctx, None)
    assert len(moving.tris) < len(still.tris)
    assert len(moving.tris) <= 1.25 * Prefs.heavy_display_tris // PLAYBACK_DIVISOR


def test_extract_vertex_pick_is_cached_and_matches():
    app, w = _win()
    try:
        ctx = w.view3d
        p = ctx.project
        n = 330
        x, z = np.meshgrid(np.linspace(-300, 300, n), np.linspace(-600, 0, n))
        V = np.c_[x.ravel(), np.full(n * n, -50.0), z.ravel()]
        m = w.session.add_mesh("primitive:cube", name="Scan")
        i = np.arange(n * n).reshape(n, n)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        md = MeshData(V, np.r_[np.c_[a, b, c], np.c_[a, c, d]], np.zeros((0, 2), np.int64), "scan")
        assert heavy.is_heavy(md)
        ctx.mesh_data = lambda mesh, _orig=ctx.mesh_data: md if mesh.id == m.id else _orig(mesh)
        models = ctx.models
        models.set_kind("vertex")
        view = ctx.camera_view()
        W = ctx.mesh_world(m)
        px, ok = view.project(V @ W[:3, :3].T + W[:3, 3])
        on = np.nonzero(ok & np.all((px > 100) & (px < np.array([view.width, view.height]) - 100), 1))[0]
        assert len(on)
        target = px[on[len(on) // 2]]
        hit = models.pick_plate(target)
        assert hit is not None and hit[0].id == m.id
        assert "_plate_px" in models.__dict__ and m.id in models._plate_px   # projected once, kept
        kept = models._plate_px[m.id][1]
        again = models.pick_plate(target + 0.3)
        assert models._plate_px[m.id][1] is kept                            # no re-projection
        # same vertex as the chunked search without the cache
        slow = models.pick_screen(view.project, view.center, target, 8.0, meshes=[m])
        assert again is not None and slow is not None and slow[1] == hit[1]
        models.set_kind("vertex")
        assert p is ctx.project
    finally:
        w.session.undo_stack.set_clean()
        w.close()
