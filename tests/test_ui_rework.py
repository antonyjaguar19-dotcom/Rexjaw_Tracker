"""Model manipulator with Maya keys, radial lens default, time deck, theme (UI rework, Dec 2026)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import xform  # noqa: E402
from rexjaw.core.scene import Curve  # noqa: E402
from rexjaw.core.solve.transforms import euler_to_matrix  # noqa: E402
from rexjaw.ui import icons, theme, time_deck  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator  # noqa: E402
from test_solve_few_points import make  # noqa: E402


@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


@pytest.fixture
def view(win):
    win.view_area.set_layout("single")
    win.view_area.set_pane_type(0, "perspective")
    v = win.view_area.content(0)
    v.resize(800, 600)
    win.mesh = win.session.add_mesh("primitive:cube")
    win.view3d.select_meshes([win.mesh.id])
    v.frame_all()
    v.sync_camera()
    return v


def key(v, k, mods=Qt.NoModifier):
    over = QKeyEvent(QEvent.ShortcutOverride, k, mods)
    over.ignore()
    QApplication.sendEvent(v, over)
    v.keyPressEvent(QKeyEvent(QEvent.KeyPress, k, mods))
    return over.isAccepted()


def grab(v, tool, k, dx, dy, steps=4):
    """Drag handle k (0-2 axis, 3 centre) by (dx, dy) pixels, through the widget's mouse events."""
    tool.pivot = tool._pivot()
    h = tool.handles(v)[k]
    s, _ = v.vc.to_screen(h)
    a = s.mean(0) if k == 3 else (s[0] + s[-1]) / 2 if tool.mode != "rotate" else s[8]
    def ev(kind, x, y, b=Qt.LeftButton):
        return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), b, b, Qt.NoModifier)
    v.mousePressEvent(ev(QEvent.MouseButtonPress, *a))
    for i in range(1, steps + 1):
        v.mouseMoveEvent(ev(QEvent.MouseMove, a[0] + dx * i / steps, a[1] + dy * i / steps))
    v.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, a[0] + dx, a[1] + dy))


def test_maya_keys_pick_the_tool_over_a_3d_view(win, view):
    for k, mode in ((Qt.Key_W, "move"), (Qt.Key_E, "rotate"), (Qt.Key_R, "scale")):
        assert key(view, k), "the 3D view must claim the key before a window shortcut does"
        assert isinstance(win.view3d.tool3d, MeshManipulator) and win.view3d.tool3d.mode == mode
    key(view, Qt.Key_Q)
    assert win.view3d.tool3d is None
    assert not key(view, Qt.Key_T)        # tracking keys are left alone


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_move_along_one_world_axis_is_one_undo_step(win, view, axis):
    key(view, Qt.Key_W)
    tool, m = win.view3d.tool3d, win.mesh
    tool.pivot = tool._pivot()
    s, _ = view.vc.to_screen(np.array([tool.pivot, tool.pivot + tool._size(view) * np.eye(3)[axis]]))
    d = (s[1] - s[0]) * 0.8
    depth = win.session.undo_stack.depth
    grab(view, tool, axis, *d)
    moved = np.asarray(m.translate)
    assert moved[axis] > 1 and np.allclose(np.delete(moved, axis), 0, atol=1e-6)
    assert win.session.undo_stack.depth == depth + 1 and win.session.undo_stack.undo_label == "Move model"
    win.session.undo()
    assert np.allclose(m.translate, 0)


def test_rotate_keeps_position_and_scale(win, view):
    win.session.set_attrs([(win.mesh.id, "translate", (5.0, 6.0, 7.0)), (win.mesh.id, "scale", (1.0, 2.0, 3.0))])
    view.frame_all()
    key(view, Qt.Key_E)
    grab(view, win.view3d.tool3d, 1, 40, 25)
    m = win.mesh
    assert np.allclose(m.translate, (5, 6, 7)) and np.allclose(m.scale, (1, 2, 3))
    R = euler_to_matrix(m.rotate, "ZXY")
    assert not np.allclose(R, np.eye(3), atol=1e-3) and np.allclose(R[:, 1], (0, 1, 0), atol=1e-9)   # about Y only


def test_scale_one_axis_and_all_axes(win, view):
    key(view, Qt.Key_R)
    tool = win.view3d.tool3d
    tool.pivot = tool._pivot()
    s, _ = view.vc.to_screen(np.array([tool.pivot, tool.pivot + tool._size(view) * np.eye(3)[0]]))
    grab(view, tool, 0, *((s[1] - s[0]) * 0.5))
    x, y, z = win.mesh.scale
    assert x > 1.2 and (y, z) == (1.0, 1.0)
    grab(view, tool, 3, 60, 0)
    sx, sy, sz = win.mesh.scale
    assert sy == pytest.approx(sz) and sy > 1.3 and sx / x == pytest.approx(sy)


def test_move_a_model_on_a_moving_object_group(win, view):
    g = win.session.add_group("object")
    for ch, v in (("tx", 100.0), ("ry", 90.0)):
        win.session.set_curve(g.id, ch, Curve([1], [v]))
    for ch in ("ty", "tz", "rx", "rz"):
        win.session.set_curve(g.id, ch, Curve([1], [0.0]))
    win.session.set_attr(win.mesh.id, "group_id", g.id)
    view.frame_all()
    key(view, Qt.Key_W)
    before = xform.mesh_to_world(win.session.project, win.mesh, win.playback.frame)[:3, 3]
    tool = win.view3d.tool3d
    tool.pivot = tool._pivot()
    s, _ = view.vc.to_screen(np.array([tool.pivot, tool.pivot + tool._size(view) * np.eye(3)[0]]))
    grab(view, tool, 0, *((s[1] - s[0]) * 0.8))
    d = xform.mesh_to_world(win.session.project, win.mesh, win.playback.frame)[:3, 3] - before
    assert d[0] > 1 and np.allclose(d[1:], 0, atol=1e-6)      # along world X, although the group is turned


def test_escape_drops_a_drag_and_a_click_changes_nothing(win, view):
    key(view, Qt.Key_W)
    tool = win.view3d.tool3d
    depth = win.session.undo_stack.depth
    tool.pivot = tool._pivot()
    c = view.vc.to_screen(tool.pivot[None])[0][0]
    ev = lambda kind, x, y: QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)  # noqa: E731
    view.mousePressEvent(ev(QEvent.MouseButtonPress, *c))
    view.mouseMoveEvent(ev(QEvent.MouseMove, c[0] + 50, c[1]))
    assert win.view3d.mesh_preview
    key(view, Qt.Key_Escape)
    assert not win.view3d.mesh_preview
    view.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, c[0] + 50, c[1]))
    view.mousePressEvent(ev(QEvent.MouseButtonPress, *c))
    view.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, *c))
    assert win.session.undo_stack.depth == depth and np.allclose(win.mesh.translate, 0)


def test_duplicate_hide_show_and_delete(win, view):
    key(view, Qt.Key_D, Qt.ControlModifier)
    ms = win.session.project.meshes
    assert len(ms) == 2 and ms[0].name != ms[1].name and win.view3d.mesh_selection == [ms[1].id]
    key(view, Qt.Key_H, Qt.ControlModifier)
    assert [m.visible for m in ms] == [True, False]
    key(view, Qt.Key_H, Qt.ShiftModifier)
    assert ms[1].visible and ms[1].show_polygons
    key(view, Qt.Key_4)
    assert ms[1].visible and ms[1].show_lines and not ms[1].show_polygons
    key(view, Qt.Key_Delete)
    assert len(win.session.project.meshes) == 1
    win.session.undo()
    assert len(win.session.project.meshes) == 2


def test_model_selection_is_shared_with_the_object_browser(win, view):
    other = win.session.add_mesh("primitive:plane")
    win.browser.select([other.id])
    assert win.view3d.mesh_selection == [other.id]
    win.view3d.select_meshes([win.mesh.id])
    assert win.browser.selected_ids() == [win.mesh.id] and win.attrs.title.text() == win.mesh.name


def test_new_primitive_is_ready_to_move(win):
    win.reg["view3d.add_cube"].trigger()
    assert isinstance(win.view3d.tool3d, MeshManipulator) and len(win.view3d.selected_meshes()) == 1


def test_new_lens_is_radial_and_starts_without_distortion(win):
    win.reg["create.camera"].trigger()
    win.reg["create.lens"].trigger()
    assert [l.model for l in win.session.project.lenses] == ["radial_standard_deg4"] * 2
    assert not win.session.project.lenses[0].distortion


def test_radial_default_does_not_change_a_solve():
    from rexjaw.core.solve import SolveOptions, solve

    errs = []
    for model in ("none", "radial_standard_deg4"):
        s, cam, lens = make(8, start=38.0)
        s.set_attr(lens.id, "model", model)
        errs.append(solve(s.project, SolveOptions()).report.average_px)
    assert errs[0] == pytest.approx(errs[1], abs=1e-4)


def test_time_deck_shows_weak_frames_states_and_seeks(win):
    s, cam, _ = make(7)
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    p = s.project.groups[0].points[0]
    win.browser.select([p.id])
    win.playback.seek(30)
    win.track.end_here()
    deck = win.playback_bar.strip
    deck.reload()
    assert deck.counts[10] == 7 and deck.counts[40] == 6
    assert deck.states[10] == "tracked" and deck.states[40] == "ended"
    deck.resize(900, 64)
    deck.set_state(1, 60, set())
    for f in (1, 17, 60):
        assert deck.frame_at(deck.x_of(f) + 0.5) == f
    deck.seek.emit(17)
    assert win.playback.frame == 17
    deck.grab()
    assert time_deck.tick_step(48, 1200) == 2 and time_deck.tick_step(5000, 1200) == 200


@pytest.mark.parametrize("name", list(theme.VARIANTS))
def test_theme_lettering_is_readable(name):
    def lum(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    def ratio(a, b):
        a, b = sorted((lum(a), lum(b)), reverse=True)
        return (a + 0.05) / (b + 0.05)

    t = theme.VARIANTS[name]
    for ground in ("BG", "BUTTON"):
        assert ratio(t["INK"], t[ground]) >= 4.5, (name, ground)
    assert ratio(theme.TEXT, theme.BASE) >= 7 and ratio(theme.MUTED, theme.BASE) >= 4.5


def test_every_icon_draws():
    for n in icons.ART:
        assert not icons.pixmap(n, "#000000").toImage().isNull()
    assert set(icons.FOR_ACTION.values()) <= set(icons.ART)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rotation_follows_the_mouse(win, view, k):
    """The spot that was grabbed must turn towards the cursor, not away from it."""
    key(view, Qt.Key_E)
    tool = win.view3d.tool3d
    tool.pivot = tool._pivot()
    pt = tool.handles(view)[k][8 if k < 3 else 1]
    s = view.vc.to_screen(pt[None])[0][0]
    c = view.vc.to_screen(tool.pivot[None])[0][0]
    r = s - c
    goal = s + 0.35 * np.array([-r[1], r[0]])          # a quarter-ish turn on screen
    tool.drag = {"k": k, "start": tuple(s), "param": None, "angle": tool._screen_angle(view, *s),
                 "ring": tool._ring_angle(view, k, *s)}
    D = tool._delta(view, *goal)
    new = view.vc.to_screen((D[:3, :3] @ pt + D[:3, 3])[None])[0][0]
    tool.drag = None
    turn = lambda q: np.arctan2(q[1] - c[1], q[0] - c[0])  # noqa: E731
    off = (turn(new) - turn(goal) + np.pi) % (2 * np.pi) - np.pi
    assert abs(off) < 0.02, "the grabbed spot must lie on the line from the pivot to the cursor"
