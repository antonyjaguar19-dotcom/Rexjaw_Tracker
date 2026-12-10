"""Phase 4 graph editor UI: tree, view, tools, filters with preview, locks."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.curves.channels import ChannelRef, track_channel  # noqa: E402
from rexjaw.core.scene import Curve, Track2D  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _win(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s = win.session
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id, first_frame=1, last_frame=100)
    g = s.add_group("camera", camera_id=cam.id)
    pt = s.add_point(g.id)
    rng = np.random.default_rng(3)
    f = np.arange(1, 101)
    s.set_curve(cam.id, "rz", Curve(f, 5 * np.sin(f / 15) + rng.normal(0, 0.4, 100), "spline"))
    s.set_curve(cam.id, "tx", Curve(f, f * 0.5 + rng.normal(0, 0.2, 100), "linear"))
    s.set_track(pt.id, cam.id, Track2D(f, np.c_[f * 2.0, 300 - f], np.ones(100, bool)))
    s.set_data(pt.id, "errors", {cam.id: Curve(f, np.where(f % 25 == 0, 3.0, 0.3))})
    win.set_active_camera(cam.id)
    win.resize(1400, 900)
    win.show()
    win.curves.show_graph()
    ge = win.curves.graph
    ge.mode.setCurrentIndex(ge.mode.findData("normal"))   # Basic opens it as the Deviation Browser (3DE)
    return win, s, cam, pt, ge


def _show(ge, refs):
    ge.tree.follow.setChecked(False)
    ge.tree.select_refs(refs)
    assert set(ge.view.refs) == set(refs)


def test_tree_lists_channels_and_lock_column(app):
    win, s, cam, pt, ge = _win(app)
    refs = ge.tree.all_refs()
    assert ChannelRef(cam.id, "rz") in refs and ChannelRef(pt.id, track_channel("x", cam.id)) in refs
    # follow selection: only the browser selection is listed
    win.browser.select([pt.id])
    assert {r.node_id for r in ge.tree.all_refs()} == {pt.id}
    ge.tree.follow.setChecked(False)
    assert cam.id in {r.node_id for r in ge.tree.all_refs()}
    # clicking the lock cell locks (one undo step), clicking again unlocks
    item = next(it for it in ge.tree._iter() if it.data(0, 0x0101) == ChannelRef(cam.id, "rz"))
    ge.tree._clicked(item, 1)
    assert "rz" in cam.locked
    s.undo()
    assert "rz" not in cam.locked
    # search and isolate
    ge.tree.search.setText("rz")
    visible = [it.data(0, 0x0101) for it in ge.tree._iter() if it.data(0, 0x0101) and not it.isHidden()]
    assert visible == [ChannelRef(cam.id, "rz")]
    ge.tree.show_all()
    ge.tree.select_refs([ChannelRef(cam.id, "tx")])
    ge.tree.toggle_isolate()
    visible = [it.data(0, 0x0101) for it in ge.tree._iter() if it.data(0, 0x0101) and not it.isHidden()]
    assert visible == [ChannelRef(cam.id, "tx")]
    ge.tree.toggle_isolate()
    s.undo_stack.set_clean()
    win.close()


def test_gates_through_panel_preview_cancel_apply_undo_lock(app):
    win, s, cam, pt, ge = _win(app)
    rz, tx = ChannelRef(cam.id, "rz"), ChannelRef(cam.id, "tx")
    _show(ge, [rz, tx])
    before_rz, before_tx = cam.curves["rz"].copy(), cam.curves["tx"].copy()
    depth = s.undo_stack.depth
    # gate 1: preview then cancel
    for name in ("gaussian", "fourier", "median", "reduce", "bake"):
        ge.select_filter(name, preview=True)
        assert ge.view.preview is not None
        ge.cancel_preview()
        assert ge.view.preview is None
    assert cam.curves["rz"] == before_rz and cam.curves["tx"] == before_tx and s.undo_stack.depth == depth
    # gate 2: apply then undo, bit for bit
    ge.select_filter("gaussian", preview=True)
    res = ge.apply_filter()
    assert set(res.changed) == {rz, tx} and s.undo_stack.depth == depth + 1
    assert not np.array_equal(cam.curves["rz"].values, before_rz.values)
    s.undo()
    assert cam.curves["rz"].values.tobytes() == before_rz.values.tobytes()
    assert cam.curves["rz"] == before_rz and cam.curves["tx"] == before_tx
    # gate 3: lock rz with Ctrl+L, every tool leaves it alone
    ge.tree.select_refs([rz])
    win.reg["curves.lock"].trigger()
    assert "rz" in cam.locked
    _show(ge, [rz, tx])
    ge.view.select_all()            # locked keys cannot be selected
    assert rz not in ge.view.selection()
    ge.view.selected = {rz: {10, 11}, tx: {10, 11}}   # even if forced into the selection
    ge.offset(2.0)
    ge.scale(3.0)
    ge.set_tangent("flat")
    ge.snap_to_frame()
    ge.delete_keys()
    ge.view.selected = {}
    ge.insert_key(150)
    ge.average()
    ge.copy()
    ge.paste_at_frame()
    ge.view.selected = {}
    for name in ("gaussian", "fourier", "median", "reduce", "bake"):
        res = ge.run_filter(name)
        assert rz in res.skipped
    assert cam.curves["rz"] == before_rz
    assert cam.curves["tx"] != before_tx   # the unlocked channel did change
    assert "skipped" in ge.status_label.text()
    s.undo_stack.set_clean()
    win.close()


def test_view_drag_moves_keys_as_one_undo_step(app):
    win, s, cam, pt, ge = _win(app)
    s.set_curve(cam.id, "ry", Curve([10, 50, 90], [0.0, 10.0, 0.0], "linear"))
    ry = ChannelRef(cam.id, "ry")
    _show(ge, [ry])
    v = ge.view
    v.resize(800, 400)
    v.frame_all()
    key = QPoint(int(v.sx(50)), int(v.sy(v.to_disp(ry, 10.0))))
    depth = s.undo_stack.depth
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, key)
    assert v.selection() == {ry: {50}}
    for dx in (5, 15, 30):
        QTest.mouseMove(v, key + QPoint(dx, 40))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, key + QPoint(30, 40))
    c = cam.curves["ry"]
    assert s.undo_stack.depth == depth + 1
    assert c.frames[1] > 50 and c.values[1] < 10.0
    assert v.selection() == {ry: {int(c.frames[1])}}
    s.undo()
    assert cam.curves["ry"] == Curve([10, 50, 90], [0.0, 10.0, 0.0], "linear")
    # Ctrl+click inserts a key at the cursor
    QTest.mouseClick(v, Qt.LeftButton, Qt.ControlModifier, QPoint(int(v.sx(30)), int(v.sy(2.0))))
    assert 30 in cam.curves["ry"].frames.tolist()
    # box select, then tangent buttons
    v.selected = {}
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(2, 25))
    QTest.mouseMove(v, QPoint(v.width() - 2, v.height() - 2))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(v.width() - 2, v.height() - 2))
    assert v.selection()[ry] == set(cam.curves["ry"].frames.tolist())
    ge.set_tangent("broken")
    assert (cam.curves["ry"].tangents == 5).all()
    # handle drag on a selected key changes its slope only
    v.selected = {ry: {50}}
    v.update()
    hp = [h for h in v._handle_points() if h[2] == 1]
    assert hp
    _r, _f, _side, k, h = hp[0]
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(int(h[0]), int(h[1])))
    QTest.mouseMove(v, QPoint(int(h[0]), int(h[1]) - 60))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(int(h[0]), int(h[1]) - 60))
    c = cam.curves["ry"]
    i = list(c.frames).index(50)
    assert c.slopes[i, 1] > 0
    # view modes render
    for m in ("normalised", "stacked", "deviation", "normal"):
        ge.mode.setCurrentIndex(ge.mode.findData(m))
        v.grab()
    s.undo_stack.set_clean()
    win.close()


def test_track_channels_edit_through_set_track_and_track2d_lock(app):
    win, s, cam, pt, ge = _win(app)
    rx, ry = ChannelRef(pt.id, track_channel("x", cam.id)), ChannelRef(pt.id, track_channel("y", cam.id))
    _show(ge, [rx, ry])
    ge.view.selected = {rx: {10}}
    ge.offset(5.0)
    t = pt.tracks[cam.id]
    i = list(t.frames).index(10)
    assert t.xy[i, 0] == 25.0 and t.xy[i, 1] == 290.0
    s.set_locked(pt.id, ["track2d"])
    before = pt.tracks[cam.id].copy()
    ge.view.selected = {}
    ge.run_filter("gaussian")
    assert pt.tracks[cam.id] == before
    item = next(it for it in ge.tree._iter() if it.data(0, 0x0101) == rx)
    ge.tree._clicked(item, 1)   # unlock from the tree clears "track2d"
    assert "track2d" not in pt.locked
    s.undo_stack.set_clean()
    win.close()


def test_deviation_view_marks_frames_over_threshold(app):
    win, s, cam, pt, ge = _win(app)
    _show(ge, [ChannelRef(pt.id, track_channel("x", cam.id))])
    ge.mode.setCurrentIndex(ge.mode.findData("deviation"))
    ge.threshold.setValue(1.0)
    assert ge.over_threshold_frames() == {25, 50, 75, 100}
    ge.view.grab()
    assert ge.view.over_threshold == {25, 50, 75, 100}
    ge.threshold.setValue(5.0)
    assert ge.over_threshold_frames() == set()
    s.undo_stack.set_clean()
    win.close()


def test_hotkeys_registered_from_pool(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    pool = {"Ctrl+G", "Alt+G", "Ctrl+L", "Ctrl+Shift+L", "Ctrl+Shift+I", "Ctrl+Shift+B", "Alt+B", "Ctrl+Shift+F", "Ctrl+Shift+D", "F"}  # M12: Alt+L/R are menu mnemonics; F: View All over the Curve Editor
    keys = {a: win.reg[a].shortcut().toString() for a in win.reg.actions if a.startswith("curves.") and a != "curves.deviation"}
    assert set(keys.values()) <= pool and len(keys) == 10
    assert not win.reg.hotkeys.conflicts(list(win.reg.actions))
    win.close()
