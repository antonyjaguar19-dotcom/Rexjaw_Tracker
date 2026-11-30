"""Phase 9 views: split layouts, every pane type, view-camera maths, scene draw lists."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import xform  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from rexjaw.ui.view3d.camera3d import ViewCamera  # noqa: E402
from rexjaw.ui.view3d.panes import LAYOUTS, PANE_TYPES, Mirror2D  # noqa: E402
from rexjaw.ui.view3d.scene_draw import build_scene, error_color  # noqa: E402
from rexjaw.ui.view3d.widget3d import View3DWidget  # noqa: E402

from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _win():
    return MainWindow(Prefs(decode_processes=-1), Hotkeys())


def test_split_layouts_and_every_pane_type(app):
    win = _win()
    area = win.view_area
    assert area.panes[0].content is win.viewport and area.layout_name == "single"
    for name in LAYOUTS:
        area.set_layout(name)
        assert len(area.visible_indices()) == {"single": 1, "side": 2, "stacked": 2, "quad": 4}[name]
    area.set_layout("quad")
    for i in range(4):
        for kind in PANE_TYPES:
            area.set_pane_type(i, kind)
            c = area.content(i)
            if kind == "2d":
                assert isinstance(c, (Mirror2D,)) or c is win.viewport
            else:
                assert isinstance(c, View3DWidget) and c.kind == kind
    # first visible 2D pane always owns the primary viewport
    for i, k in enumerate(["perspective", "2d", "2d", "top"]):
        area.set_pane_type(i, k)
    assert area.content(1) is win.viewport and isinstance(area.content(2), Mirror2D)
    area.set_pane_type(1, "front")
    assert area.content(2) is win.viewport
    for i in range(4):
        area.set_pane_type(i, "side")
    assert win.viewport.parent() is area._park          # parked, never destroyed
    area.set_pane_type(3, "2d")
    assert area.content(3) is win.viewport
    # hotkey actions
    area.set_layout("single")
    area.set_pane_type(0, "2d")
    win.reg["view3d.toggle"].trigger()
    assert area.panes[0].kind == "perspective"
    win.reg["view3d.through_camera"].trigger()
    assert area.panes[0].kind == "camera"
    win.reg["view3d.toggle"].trigger()
    assert area.panes[0].kind == "2d" and area.content(0) is win.viewport
    win.reg["view3d.cycle_split"].trigger()
    assert area.layout_name == "side"
    win.reg["view3d.maximize"].trigger()
    assert area.layout_name == "single"
    win.reg["view3d.maximize"].trigger()
    assert area.layout_name == "side"
    st = area.state()
    area.set_layout("quad")
    area.restore(st)
    assert area.layout_name == "side"
    win.reg["view3d.frame_all"].trigger()
    win.reg["view3d.frame_selected"].trigger()
    win.session.undo_stack.set_clean()
    win.close()


def test_view_camera_screen_ray_roundtrip():
    for kind in ("perspective", "top", "front", "side"):
        vc = ViewCamera(kind)
        vc.resize(640, 480)
        vc.frame_points(np.array([[-100, 0, -100], [100, 50, 100.0]]))
        X = np.array([[10.0, 20.0, -30.0]])
        s, ok = vc.to_screen(X)
        assert ok.all()
        o, d = vc.ray(*s[0])
        t = np.dot(X[0] - o, d)
        assert np.linalg.norm(o + t * d - X[0]) < 1e-6
        vc.orbit(10, 5)
        vc.pan(3, 4)
        vc.dolly(1, (320, 240))


def test_through_camera_matches_plate_projection():
    s, truth, cam, pts = solved_shot()
    view = xform.camera_view(s.project, cam, 5)
    vc = ViewCamera("camera")
    vc.resize(1000, 600)
    vc.shot = view
    scr, ok = vc.to_screen(pts)
    px, front = view.project(pts)
    x0, y0, x1, y1 = vc.plate_rect()
    expect = np.c_[x0 + px[:, 0] / view.width * (x1 - x0), y0 + px[:, 1] / view.height * (y1 - y0)]
    assert ok.all() and np.abs(scr - expect).max() < 1e-6


def test_scene_draw_lists(app):
    s, truth, cam, pts = solved_shot()
    win = _win()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    ctx = win.view3d
    m = win.session.add_mesh("primitive:cube")
    dl = build_scene(ctx)
    assert len(dl.pts) == len(pts) and len(dl.meshes) == 1
    assert len(dl.lines) > 5   # grid, axes, frustum, trail and ticks
    assert np.allclose(error_color([0.2])[0, :2], [0.05, 0.95])
    assert error_color([5.0])[0, 0] > 0.9 and error_color([5.0])[0, 1] < 0.2
    w = View3DWidget(ctx)
    w.resize(400, 300)
    w.frame_all()
    hit = w.pick(*w.vc.to_screen(dl.pts[:1])[0][0])
    assert hit is not None
    win.session.remove([m.id])
    win.session.undo_stack.set_clean()
    win.close()


def test_orientation_actions_and_manipulator(app):
    from rexjaw.core.geometry import xform
    from rexjaw.ui.view3d.manipulator import SceneManipulator

    s, truth, cam, pts = solved_shot()
    win = _win()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    p = win.session.project
    ids = [q.id for q in p.groups[0].points]
    win.browser.select(ids[:1])
    win.reg["view3d.set_origin"].trigger()
    assert np.allclose(xform.point_world(p, p.find(ids[0]), win.playback.frame), 0, atol=1e-9)
    win.browser.select(ids[:2])
    win.reg["view3d.set_axis_x"].trigger()
    d = np.subtract(*[xform.point_world(p, p.find(i), 1) for i in ids[1::-1]])
    assert np.allclose(np.abs(d / np.linalg.norm(d)), (1, 0, 0), atol=1e-9)  # along X (selection order)
    win.view3d_orient.scale(123.0)
    assert np.linalg.norm(d) != pytest.approx(123.0)
    d = np.subtract(*[xform.point_world(p, p.find(i), 1) for i in ids[1::-1]])
    assert np.linalg.norm(d) == pytest.approx(123.0)
    win.browser.select(ids[:5])
    win.reg["view3d.ground"].trigger()
    assert win.session.undo_stack.depth == 4
    # manipulator: cycle, drag in a 3D pane, one undo step
    win.reg["view3d.manipulator"].trigger()
    assert isinstance(win.view3d.tool3d, SceneManipulator) and win.view3d.tool3d.mode == "move"
    area = win.view_area
    area.set_pane_type(0, "perspective")
    v = area.content(0)
    v.resize(600, 400)
    v.sync_camera()
    tool = win.view3d.tool3d
    win.browser.select([])
    tool.pivot = np.zeros(3)
    a = v.vc.to_screen(np.array([[0, 0, 0], tool.handles(v)[0][1]]))[0]
    mid = (a[0] + a[1]) / 2
    assert tool.press(v, None, *mid)
    before = np.array([xform.camera_to_world(cam, 3)[:3, 3]])
    tool.move(v, None, mid[0] + 40, mid[1])
    assert win.view3d.preview_xform is not None
    tool.release(v, None, mid[0] + 40, mid[1])
    assert win.session.undo_stack.depth == 5 and win.view3d.preview_xform is None
    moved = xform.camera_to_world(cam, 3)[:3, 3] - before[0]
    assert abs(moved[0]) > 1e-3 and np.allclose(moved[1:], 0, atol=1e-6)
    for _ in range(3):
        win.reg["view3d.manipulator"].trigger()
    assert win.view3d.tool3d is None
    win.session.undo_stack.set_clean()
    win.close()
