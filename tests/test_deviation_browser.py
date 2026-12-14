"""3DE's Deviation Browser: point deviation, weight and average curves of the
current point group in the current camera, its menus and options."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.curves.channels import ChannelRef, commit  # noqa: E402
from rexjaw.core.curves import keys as K  # noqa: E402
from rexjaw.core.curves import tangents as tg  # noqa: E402
from rexjaw.core.scene import Curve  # noqa: E402
from test_solve_few_points import make  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    s, cam, _ = make(7, n_frames=30)
    rng = np.random.default_rng(1)
    for i, pt in enumerate(s.project.points()):      # a deviation curve per point (as a solve writes)
        pt.errors[cam.id] = Curve(np.arange(1, 31), 0.05 + 0.01 * i + rng.uniform(0, 0.02, 30))
    w.session.adopt(s.project, dirty=False)
    w.set_active_camera(cam.id)
    w.show()
    w.reg["env.tracking"].trigger()                 # F2: the Deviation Browser under the browsers
    app.processEvents()
    w.cam = cam
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def _b(win):
    return win.curves.deviation


def test_it_is_its_own_panel_in_3de_s_environments(win):
    from rexjaw.ui.environments import BY_NAME

    b = _b(win)
    assert b.isVisible() and win.curves.dock_deviation.objectName() == "dock.deviation_browser"
    for env in ("Tracking", "Timeline", "Solving", "Motion Curves"):
        assert "dock.deviation_browser" in BY_NAME[env].docks(), env
    assert {"dock.graph_editor", "dock.deviation_browser"} <= BY_NAME["Motion Curves"].docks()
    win.dock_deviation = win.curves.dock_deviation
    win.curves.dock_deviation.hide()
    win.reg["window.deviation_browser"].trigger()
    assert win.curves.dock_deviation.isVisible()


def test_menus_as_3de(win):
    d = win.curves.dock_deviation
    assert [a.text() for a in d.pane_menu.actions()] == ["Edit", "Options", "Config", "Find"]
    title = [a.text().split("\t")[0] for a in d.title_menu.actions() if a.text()]
    assert title == ["Reset View", "Show Point Deviation Curves", "Show Point Weight Curves",
                     "Show Average Deviation Curve", "Show Deviation Value",
                     "Recalculate Point Deviation...", "Reset Deviation Curves..."]     # + 3DE's scripts
    subs = {a.text(): [x.text() for x in a.menu().actions()] for a in d.title_menu.actions() if a.menu()}
    assert subs["Show Point Deviation Curves"] == ["None", "Selected Points Only", "Active Points Only",
                                                   "Non-Hidden Points Only", "All Points"]
    assert subs["Show Point Weight Curves"] == ["None", "Selected Points Only", "All Points"]
    menus = {a.text(): a.menu() for a in d.pane_menu.actions()}
    edit = [a.text().split("\t")[0] for a in menus["Edit"].actions() if a.text()]
    assert edit == ["Delete CVs", "Set CVs to", "Flatten Tangents", "Smooth Tangents", "Edit Curve Keys..."]
    cvs = next(a.menu() for a in menus["Edit"].actions() if a.menu())
    assert [a.text() for a in cvs.actions()] == ["Smooth", "Broken", "Linear"]
    assert [a.text() for a in menus["Options"].actions() if a.text()] == ["Synchronize With Other Panes", "View All"]
    assert menus["Find"].menuAction().property("orange")
    # clicking the panel's name opens its menu
    assert d.titleBarWidget().title_menu is d.title_menu


def test_point_deviation_curve_choices(win):
    from rexjaw.core.track import data as TD

    b, reg = _b(win), win.reg
    pts = list(win.session.project.points())
    assert b.point_curves == "all" and len(b.view.deviation_refs) == 7
    win.browser.select([pts[0].id, pts[1].id])
    reg["devb.points.selected"].trigger()
    assert sorted(r.node_id for r in b.view.deviation_refs) == sorted([pts[0].id, pts[1].id])
    win.session.set_attr(pts[2].id, "passive", True)
    reg["devb.points.active"].trigger()
    assert len(b.view.deviation_refs) == 6 and pts[2].id not in {r.node_id for r in b.view.deviation_refs}
    win.session.batch("hide", TD.set_point_settings_cmds(win.session.project, [pts[3].id], hidden=True))
    reg["devb.points.non_hidden"].trigger()
    assert len(b.view.deviation_refs) == 6 and pts[3].id not in {r.node_id for r in b.view.deviation_refs}
    reg["devb.points.none"].trigger()
    assert b.view.deviation_refs == []
    assert reg["devb.points.none"].isChecked() and not reg["devb.points.all"].isChecked()


def test_average_curve_and_value_at_the_frame(win):
    b = _b(win)
    pts = list(win.session.project.points())
    f, v = b.view.average
    want = np.mean([pt.errors[win.cam.id].values for pt in pts], 0)
    assert np.allclose(f, np.arange(1, 31)) and np.allclose(v, want)
    win.playback.seek(12)
    assert b.view.frame == 12 and b.view.frame_value() == pytest.approx(want[11])
    win.reg["devb.show_average"].trigger()
    win.reg["devb.show_value"].trigger()
    assert not b.view.show_average and not b.view.show_value
    b.grab()                                       # paints without the average


def test_view_all_reset_view_and_always(win):
    b = _b(win)
    b.view.x0, b.view.x1, b.view.y0, b.view.y1 = 5, 8, 0.0, 0.01
    win.reg["devb.view_all"].trigger()
    top = max(float(pt.errors[win.cam.id].values.max()) for pt in win.session.project.points())
    assert b.view.x0 == 1 and b.view.x1 == 30 and b.view.y0 == 0 and b.view.y1 >= top
    win.reg["devb.reset_view"].trigger()
    assert (b.view.x0, b.view.x1, b.view.y0, b.view.y1) == (1, 30, 0.0, 0.10)
    win.reg["devb.auto_view_all"].trigger()                 # View All toggle: follows every change
    pt = list(win.session.project.points())[0]
    win.session.set_attr(pt.id, "passive", True)             # any change refreshes
    assert b.view.y1 >= top


def test_weight_curves_static_and_dynamic_cvs(win):
    from rexjaw.core.track import weights as W

    b, reg = _b(win), win.reg
    pts = list(win.session.project.points())
    reg["devb.weights.all"].trigger()
    assert len(b.view.refs) == 7 and all(r.channel.startswith("weight:") for r in b.view.refs)
    assert not any(b.view.editable(r) for r in b.view.refs)          # static: the resulting weight
    win.session.batch("dyn", W.settings_cmds(pts[0], [win.cam.id], curve=True))
    win.browser.select([pts[0].id])
    reg["devb.weights.selected"].trigger()
    ref = ChannelRef(pts[0].id, f"wkey:{win.cam.id}")
    assert b.view.refs == [ref] and b.view.editable(ref)
    from rexjaw.core.curves.channels import ChannelData

    d = ChannelData([1, 10, 20, 30], [1.0, 2.0, 0.5, 1.0], interp="spline")
    commit(win.session, {ref: d}, "keys")
    b.view.selected = {ref: {10, 20}}
    b.set_cvs("linear")
    assert list(pts[0].curves[ref.channel].tangents[[1, 2]]) == [tg.LINEAR, tg.LINEAR]
    b.view.selected = {ref: {10}}
    b.set_cvs("broken")
    assert pts[0].curves[ref.channel].tangents[1] == tg.BROKEN
    b.view.selected = {ref: {10}}
    b.set_cvs("smooth")
    c = pts[0].curves[ref.channel]
    assert c.tangents[1] == tg.SMOOTH and c.slopes[1, 0] == c.slopes[1, 1]
    b.view.selected = {ref: {20}}
    b.flatten_tangents()
    assert pts[0].curves[ref.channel].tangents[2] == tg.FLAT
    b.view.selected = {ref: {20}}
    b.smooth_tangents()
    c = pts[0].curves[ref.channel]
    assert c.tangents[2] == tg.SMOOTH and np.isnan(c.slopes[2]).all()
    b.view.selected = {ref: {10, 20}}
    win.reg["devb.delete_cvs"].trigger()
    assert list(pts[0].curves[ref.channel].frames) == [1, 30]
    assert W.frame_weight(pts[0], win.cam.id, 30) == pytest.approx(1.0)


def test_alt_drag_picks_points_through_their_curves(win):
    b = _b(win)
    pts = list(win.session.project.points())
    b.view_all()
    b.grab()
    v = b.view
    hi = max(pts, key=lambda pt: pt.errors[win.cam.id].values.mean())
    f = 15
    x = float(v.sx(f))
    y = float(v.sy(hi.errors[win.cam.id].values[f - 1]))
    from PySide6.QtCore import QRectF

    v._pick_points(QRectF(x - 1, y - 1, 2, 2), False)
    assert hi.id in win.browser.selected_ids()


def test_synchronize_with_other_panes(win):
    b = _b(win)
    g = win.curves.graph.view
    win.reg["devb.sync_panes"].trigger()
    b.view.x0, b.view.x1 = 3.0, 17.0
    b.view.range_changed.emit()
    assert (g.x0, g.x1) == (3.0, 17.0)
    g.x0, g.x1 = 2.0, 9.0                    # the Curve Editor moved: the browser follows
    b._sync_step()
    assert (b.view.x0, b.view.x1) == (2.0, 9.0)
    if win.curves.timeline is not None:
        assert (win.curves.timeline.x0, win.curves.timeline.x1) == (2.0, 9.0)


def test_f_over_the_browser_is_view_all(win):
    reg = win.reg
    assert not reg.conflicts()
    assert reg.pick("f", ["deviation"], []) == "devb.view_all"
    assert reg.pick("f", ["curves"], []) == "curves.frame_all"


def test_after_a_calc_all_points_are_shown_and_in_view(win):
    from rexjaw.ui.extensions.solve_window import show_deviation

    b = _b(win)
    b.view.y1 = 5.0
    show_deviation(win)
    assert len(b.view.deviation_refs) == 7 and b.view.y1 < 1.0


def test_left_click_sets_the_frame(win):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    v = _b(win).view
    v.reset_view()
    x = float(v.sx(21))
    pos = QPointF(x, v.height() / 2)
    v.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, pos, Qt.LeftButton, Qt.LeftButton,
                                  Qt.NoModifier))
    v.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos, Qt.LeftButton, Qt.NoButton,
                                    Qt.NoModifier))
    assert win.playback.frame == 21
