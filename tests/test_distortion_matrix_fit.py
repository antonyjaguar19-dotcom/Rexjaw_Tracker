"""Distortion Grid (F3): a small grid is fitted onto a few squares of a chart
and grown from there (Ctrl+arrow), with the points snapping onto the corners."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

from rexjaw.core.lens import matrix as MX  # noqa: E402

W, H, SQ = 1280, 720, 60


def bend(p):
    """Barrel distortion and some perspective, ideal chart px -> image px."""
    p = np.asarray(p, float)
    q = (p - (W / 2, H / 2)) / W
    q = q / (1 + 0.12 * q[..., :1] + 0.08 * q[..., 1:])
    r2 = (q ** 2).sum(-1, keepdims=True)
    return q * (1 - 0.25 * r2) * W + (W / 2, H / 2)


def unbend(p, it=30):
    p = np.asarray(p, float)
    x = p.copy()
    for _ in range(it):
        x = x + (p - bend(x))
    return x


def chart():
    """Antialiased checkerboard seen through bend(); corners at (i, j) * SQ + (20, 0)."""
    k = 3
    xs = (np.arange(W * k) + 0.5) / k
    ys = (np.arange(H * k) + 0.5) / k
    gx, gy = np.meshgrid(xs, ys)
    u = unbend(np.stack([gx, gy], -1).reshape(-1, 2), 12)
    v = ((np.floor((u[:, 0] - 20) / SQ) + np.floor(u[:, 1] / SQ)) % 2).reshape(H * k, W * k)
    img = v.reshape(H, k, W, k).mean((1, 3)) * 0.8 + 0.1
    return np.repeat(img[..., None], 3, 2).astype(np.float32)


@pytest.fixture(scope="module")
def board():
    return chart()


def corner(i, j):
    return bend(np.array([[20 + i * SQ, j * SQ]], float))[0]


def test_small_grid_is_moved_and_pulled_onto_the_chart(board):
    m = MX.small(W, H)
    assert (m["cols"], m["rows"]) == (4, 4) and m["fit"]
    P = np.asarray(m["pts"])
    assert np.allclose(P.mean(0), (W / 2, H / 2)) and np.ptp(P[:, 0]) < 0.15 * W
    assert MX.inside(m, (W / 2, H / 2)) and not MX.inside(m, (50, 50))
    moved = MX.shift(m, 40, -30)
    assert np.allclose(np.asarray(moved["pts"]) - P, (40, -30))
    for k, (i, j) in enumerate(((8, 4), (11, 4), (11, 7), (8, 7))):
        m = MX.set_corner(m, k, corner(i, j) + (3.0, -2.0))
    m, n = MX.snap(m, board)
    assert n == 16 and set(m["status"]) == {"auto"}
    want = np.array([corner(i, j) for j in range(4, 8) for i in range(8, 12)])
    assert np.abs(np.asarray(m["pts"]) - want).max() < 0.2
    folded = MX.set_corner(m, 0, corner(13, 9))               # pulled across the opposite corner: the start
    assert np.allclose(MX.outline(folded)[0], corner(13, 9))  # grid follows, the other corners may be next
    grown = {k: v for k, v in m.items() if k != "fit"}
    assert MX.set_corner(grown, 0, corner(13, 9))["pts"] == m["pts"]


def test_growing_keeps_hitting_the_right_corners(board):
    m = MX.small(W, H)
    for k, (i, j) in enumerate(((8, 4), (11, 4), (11, 7), (8, 7))):
        m = MX.set_corner(m, k, corner(i, j))
    m, _ = MX.snap(m, board)
    i0, j0 = 8, 4
    for side, times in (("left", 7), ("right", 6), ("top", 3), ("bottom", 3)):
        for _ in range(times):
            m = MX.add_side(m, side)
            assert "fit" not in m
            m, _n = MX.snap(m, board, [k for k, s in enumerate(m["status"]) if s == "released"])
            i0 -= side == "left"
            j0 -= side == "top"
    assert (m["cols"], m["rows"]) == (17, 10)
    want = np.array([corner(i0 + i, j0 + j) for j in range(m["rows"]) for i in range(m["cols"])])
    on = np.array(m["status"]) == "auto"
    assert on.mean() > 0.95
    assert np.abs(np.asarray(m["pts"])[on] - want[on]).max() < 0.5
    for side in ("left", "right", "top", "bottom"):
        back = MX.delete_side(MX.add_side(m, side), side)
        assert back["pts"] == m["pts"] and back["status"] == m["status"]      # Alt+arrow undoes Ctrl+arrow


def test_snap_leaves_points_where_there_is_no_corner(board):
    m = MX.small(W, H)
    flat, edge = (corner(8, 4) + corner(9, 5)) / 2, (corner(8, 4) + corner(9, 4)) / 2
    for k, q in ((0, flat), (1, edge), (2, corner(9, 5) + 2.0)):
        m["pts"][k] = list(map(float, q))
    s, n = MX.snap(m, board, [0, 1, 2], 1.0)
    assert s["status"][:3] == ["released", "released", "auto"] and n == 1


def test_window_keys_toggle_and_dragging(board, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from tests.tde_fake import shot

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        w.resize(1400, 900)
        w.show()
        w.session.adopt(shot(object_group=False, mesh=False).project, None, dirty=True)
        cam = w.session.project.cameras[0]
        w.set_active_camera(cam.id)
        w.session.set_attrs([(cam.id, "width", W), (cam.id, "height", H)])
        w.reg["env.lens"].trigger()
        app.processEvents()
        dw = w.distortion_window
        monkeypatch.setattr(dw, "_image", lambda: board)
        for side, arrow in (("left", "Left"), ("right", "Right"), ("top", "Up"), ("bottom", "Down")):
            assert w.reg[f"dg.add.{side}"].shortcut().toString() == f"Ctrl+{arrow}"
            assert w.reg[f"dg.delete.{side}"].shortcut().toString() == f"Alt+{arrow}"
        auto = w.reg["dg.auto_snap"]
        assert auto.isCheckable() and auto.isChecked()
        w.reg["dg.reset_matrix"].trigger()
        tool = w.viewport.tool
        assert tool is dw.tool

        def drag(a, b, mods=Qt.NoModifier):
            def ev(kind, p):
                return QMouseEvent(kind, QPointF(*p), QPointF(*p), Qt.LeftButton, Qt.LeftButton, mods)
            tool.press(ev(QMouseEvent.Type.MouseButtonPress, a), *a)
            tool.move(ev(QMouseEvent.Type.MouseMove, b), *b)
            tool.release(ev(QMouseEvent.Type.MouseButtonRelease, b), *b)

        depth = w.session.undo_stack.depth
        auto.trigger()                                         # off: the grid goes where it is put
        assert not dw.o.snap_release and not dw.o.snap_added
        c0 = MX.outline(dw.matrix()).mean(0)
        drag(tuple(c0 + (5, 7)), tuple(c0 + (25, -3)))
        assert np.allclose(MX.outline(dw.matrix()).mean(0) - c0, (20, -10))
        assert w.session.undo_stack.depth == depth + 1         # one drag, one undo step
        for k, (i, j) in enumerate(((8, 4), (11, 4), (11, 7), (8, 7))):
            drag(tuple(MX.outline(dw.matrix())[k]), tuple(corner(i, j) + (2, 2)))
        assert set(dw.matrix()["status"]) == {"released"}
        w.reg["dg.snap"].trigger()
        assert set(dw.matrix()["status"]) == {"auto"}
        auto.trigger()
        w.reg["dg.add.right"].trigger()
        m = dw.matrix()
        assert m["cols"] == 5 and set(m["status"]) == {"auto"}
        w.reg["dg.delete.right"].trigger()
        assert dw.matrix()["cols"] == 4
        # grown: a corner is a point like any other, Ctrl pulls the whole grid
        before = np.asarray(dw.matrix()["pts"])
        auto.trigger()
        drag(tuple(before[0]), tuple(before[0] + (9, 9)))
        after = np.asarray(dw.matrix()["pts"])
        assert np.abs(after[1:] - before[1:]).max() < 1e-9 and dw.matrix()["status"][0] == "manual"
        drag(tuple(after[0]), tuple(after[0] - (9, 9)), Qt.ControlModifier)
        assert np.abs(np.asarray(dw.matrix()["pts"])[5] - after[5]).max() > 1.0
        w.reg["env.lineup"].trigger()
        app.processEvents()
        n = dw.matrix()["cols"]
        w.reg["dg.add.right"].trigger()                        # another window: the keys leave the matrix alone
        assert dw.matrix()["cols"] == n
        assert w.viewport.tool is not dw.tool
        w.reg["env.lens"].trigger()
        app.processEvents()
        assert w.viewport.tool is dw.tool                      # back: the matrix can be dragged at once
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_the_script_editor_leaves_ctrl_up_and_down_to_the_grid():
    """Its history keys were window-wide: with its panel open, Ctrl+Up and
    Ctrl+Down were ambiguous and the grid did not grow."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QShortcut
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        app.processEvents()
        mine = {w.reg[f"dg.{do}.{side}"].shortcut().toString() for do in ("add", "delete")
                for side in ("left", "right", "top", "bottom")}
        clash = [s for s in w.findChildren(QShortcut) if s.key().toString() in mine]
        assert len(clash) >= 2 and all(s.context() == Qt.WidgetShortcut for s in clash)
    finally:
        w.session.undo_stack.set_clean()
        w.close()
