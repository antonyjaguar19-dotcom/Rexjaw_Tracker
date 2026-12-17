"""The Camera Size slider, and Infinitely Distant points left out of the scene's size."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.view3d.context import Settings  # noqa: E402
from rexjaw.ui.view3d.scene_draw import build_scene, scene_extent  # noqa: E402
from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(prefs=Prefs(decode_processes=0), hotkeys=Hotkeys())
    s, _truth, cam, _pts = solved_shot()
    w.session.adopt(s.project)
    w.set_active_camera(cam.id)
    w.reg.actions["env.orientation"].trigger()
    w.resize(1500, 900)
    w.show()
    QApplication.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    w.deleteLater()


def cone(win) -> float:
    (_cid, seg), = build_scene(win.view3d).cam_segs
    return float(np.linalg.norm(np.ptp(seg, 0)))


def far(win, n=5):
    """Make the last n points infinitely distant, placed as a calculation does."""
    for p in win.session.project.groups[0].points[-n:]:
        p.infinite = True
        p.pos = tuple(np.asarray(p.pos) * 1e4)


def test_slider_scales_the_camera_and_is_kept(win):
    before, sl = cone(win), win.orient_bar.camera_size
    assert sl.isVisible() and sl.value() == 100
    y = sl.height() // 2
    QTest.mousePress(sl, Qt.LeftButton, Qt.NoModifier, QPoint(sl.width() // 2, y))
    QTest.mouseMove(sl, QPoint(int(6 + (sl.width() - 12) * 9 / 199), y))
    QTest.mouseRelease(sl, Qt.LeftButton, Qt.NoModifier, QPoint(int(6 + (sl.width() - 12) * 9 / 199), y))
    assert 5 <= sl.value() <= 15
    assert cone(win) == pytest.approx(before * sl.value() / 100, rel=1e-6)
    assert Settings.load().camera_size == pytest.approx(sl.value() / 100)
    win.view3d.set(camera_size=0.5)                   # from the View menu: the slider follows
    assert sl.value() == 50


def test_a_damaged_setting_is_brought_back_in_range(win):
    win.view3d.set(camera_size=0.0)
    assert Settings.load().camera_size == 0.01


def test_far_points_do_not_blow_up_the_camera(win):
    ext, size = scene_extent(win.view3d), cone(win)
    far(win)
    assert scene_extent(win.view3d) < 2 * ext
    assert cone(win) < 2 * size


def test_view_all_ignores_far_points(win):
    view = win.view3d.views.targets()[0]
    far(win, 8)
    view.frame_all()
    assert view.vc.distance < 20 * scene_extent(win.view3d)


def test_maya_locators_ignore_far_points():
    from types import SimpleNamespace as N

    from rexjaw.core.export.maya import _locator_scale

    X = np.array([[0, 0, 0], [100, 0, 0], [1e6, 0, 0]], float)
    pts = [N(node=N(infinite=x[0] > 1e5)) for x in X]
    assert _locator_scale(N(groups=[N(points=pts, world=lambda _i: X)])) == pytest.approx(1.0)
    assert _locator_scale(N(groups=[N(points=pts[2:], world=lambda _i: X[2:])])) == 1.0
