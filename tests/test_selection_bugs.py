"""Real-mouse & area-under-mouse hotkey regression tests for Bug B (selection & deselection)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.curves.channels import ChannelRef  # noqa: E402
from rexjaw.core.track import masks as Mk  # noqa: E402
from rexjaw.core.track import weights as W  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from rexjaw.ui.object_browser import ID_ROLE  # noqa: E402
from rexjaw.ui.view3d.scene_draw import SELECT, build_scene  # noqa: E402
from test_solve_few_points import make  # noqa: E402


def _make_win(tmp_path, monkeypatch, with_mesh: bool = True, solve: bool = False):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=0), Hotkeys())
    s, cam, _ = make(7, n_frames=30)
    w.session.adopt(s.project, dirty=False)
    w.set_active_camera(cam.id)
    mesh = w.session.add_mesh("primitive:cube") if with_mesh else None
    if solve:
        w.extensions["solve_panel"]["panel"].start(wait=True)
    w.playback.seek(1)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    return app, w, cam, mesh


def _close(w):
    w.session.undo_stack.set_clean()
    w.close()


def _mouse_drag(widget, p0: QPoint, p1: QPoint, button=Qt.LeftButton, mods=Qt.NoModifier):
    QTest.mousePress(widget, button, mods, p0)
    mid = QPoint((p0.x() + p1.x()) // 2, (p0.y() + p1.y()) // 2)
    QTest.mouseMove(widget, mid)
    QTest.mouseMove(widget, p1)
    QTest.mouseRelease(widget, button, mods, p1)
    QApplication.processEvents()


def _menu_entry(bar, menu_title: str, item_text: str):
    m = next(a.menu() for a in bar.actions() if a.text().replace("&", "") == menu_title)
    return next(a for a in m.actions() if a.text().split("\t")[0].replace("&", "") == item_text)


# ------------------------------------------------------------------ 1. Object & Point Browser

def test_object_browser_and_point_browser_selection(tmp_path, monkeypatch):
    app, win, _cam, mesh = _make_win(tmp_path, monkeypatch, with_mesh=True)
    ob = win.browser
    tree = ob.tree
    ob.setMinimumHeight(420)
    win.resize(1400, 1000)
    tree.expandAll()
    app.processEvents()

    pts = list(win.session.project.points())

    def ob_pos(nid: str) -> QPoint:
        it = next(i for i in ob._iter_items() if i.data(0, ID_ROLE) == nid)
        tree.scrollToItem(it)
        app.processEvents()
        r = tree.visualItemRect(it)
        return QPoint(max(6, min(r.left() + 30, tree.viewport().width() - 8)), r.center().y())

    # Single click
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, ob_pos(pts[0].id))
    assert ob.selected_ids() == [pts[0].id]

    # Ctrl+click add, then Ctrl+click remove (and verify dock doesn't collapse sibling width)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ControlModifier, ob_pos(pts[1].id))
    app.processEvents()
    assert set(ob.selected_ids()) == {pts[0].id, pts[1].id}
    assert tree.viewport().width() >= 100
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ControlModifier, ob_pos(pts[0].id))
    assert ob.selected_ids() == [pts[1].id]

    # Shift+click range
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, ob_pos(pts[0].id))
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ShiftModifier, ob_pos(pts[2].id))
    assert set(ob.selected_ids()) == {pts[0].id, pts[1].id, pts[2].id}

    # Rubber band in Object Browser
    ob.select([])
    p0, p2 = ob_pos(pts[0].id), ob_pos(pts[2].id)
    _mouse_drag(tree.viewport(), QPoint(tree.viewport().width() - 6, min(p0.y(), p2.y()) - 2),
                QPoint(max(6, p0.x() - 10), max(p0.y(), p2.y()) + 2))
    assert {pts[0].id, pts[1].id, pts[2].id} <= set(ob.selected_ids())

    # Click section header clears selection
    hdr = next(i for i in ob._iter_items() if i.data(0, ID_ROLE) is None and "Point Groups" in i.text(0))
    hr = tree.visualItemRect(hdr)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier,
                     QPoint(min(hr.left() + 20, tree.viewport().width() - 6), hr.center().y()))
    assert ob.selected_ids() == []

    # Click empty space clears selection AND clears 3D mesh_selection (root cause #1)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, ob_pos(mesh.id))
    assert ob.selected_ids() == [mesh.id] and win.view3d.mesh_selection == [mesh.id]
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, ob_pos(pts[0].id))
    assert ob.selected_ids() == [pts[0].id] and win.view3d.mesh_selection == []
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, ob_pos(mesh.id))
    empty = QPoint(tree.viewport().width() - 6, tree.viewport().height() - 4)
    assert tree.itemAt(empty) is None
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, empty)
    assert ob.selected_ids() == [] and win.view3d.mesh_selection == []

    # Object Browser Edit menu entries
    dock_ob = win.dock_browser
    _menu_entry(dock_ob.pane_menu, "Edit", "Select All").trigger()
    assert len(ob.selected_ids()) >= len(pts) + 1
    _menu_entry(dock_ob.pane_menu, "Edit", "Deselect All").trigger()
    assert ob.selected_ids() == []
    ob.select([pts[0].id])
    _menu_entry(dock_ob.pane_menu, "Edit", "Invert Selection").trigger()
    assert pts[0].id not in ob.selected_ids() and pts[1].id in ob.selected_ids()

    # Point Browser
    win.apply_layout("Tracking")
    docks = {d.objectName(): d for d in win.docks}
    dock_pt = docks["dock.track_points"]
    dock_pt.show()
    dock_pt.setMinimumHeight(380)
    win.resize(1400, 1000)
    pp = win.track.points_panel
    tbl = pp.table
    app.processEvents()

    def tbl_pos(row: int) -> QPoint:
        return QPoint(tbl.columnViewportPosition(0) + 15,
                      tbl.rowViewportPosition(row) + tbl.rowHeight(row) // 2)

    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.NoModifier, tbl_pos(0))
    id0, id1, id2 = pp._row_id(0), pp._row_id(1), pp._row_id(2)
    assert pp.selected_ids() == [id0] and ob.selected_ids() == [id0]
    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.ControlModifier, tbl_pos(1))
    assert set(pp.selected_ids()) == {id0, id1}
    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.ControlModifier, tbl_pos(0))
    assert pp.selected_ids() == [id1]
    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.NoModifier, tbl_pos(0))
    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.ShiftModifier, tbl_pos(2))
    assert set(pp.selected_ids()) == {id0, id1, id2}
    # Rubber band on table
    ob.select([])
    _mouse_drag(tbl.viewport(), QPoint(2, tbl_pos(0).y()), QPoint(40, tbl_pos(2).y()))
    assert {id0, id1, id2} <= set(pp.selected_ids())
    # Click empty space below last row
    empty_tbl = QPoint(20, tbl.viewport().height() - 4)
    assert not tbl.indexAt(empty_tbl).isValid()
    QTest.mouseClick(tbl.viewport(), Qt.LeftButton, Qt.NoModifier, empty_tbl)
    assert pp.selected_ids() == [] and ob.selected_ids() == []
    # Point Browser Edit menu
    _menu_entry(dock_pt.pane_menu, "Edit", "Select All").trigger()
    assert set(pp.selected_ids()) == {p.id for p in pts}
    _menu_entry(dock_pt.pane_menu, "Edit", "Deselect All").trigger()
    assert pp.selected_ids() == []
    pp.ctl.select([id0])
    _menu_entry(dock_pt.pane_menu, "Edit", "Invert Selection").trigger()
    assert id0 not in pp.selected_ids() and id1 in pp.selected_ids()
    _close(win)


# ------------------------------------------------------------------ 2. Plate (Manual Tracking & MaskTool)

def test_plate_manual_tracking_and_mask_selection(tmp_path, monkeypatch):
    app, win, cam, _mesh = _make_win(tmp_path, monkeypatch, with_mesh=False)
    win.apply_layout("Tracking")
    vp = win.viewport
    vp.set_plate_size(1920, 1080)
    vp.resize(960, 540)
    vp.xf.resize(960, 540)
    vp.fit()
    app.processEvents()

    pts = list(win.session.project.points())

    def wpt(p):
        xy = p.tracks[cam.id].at(1)
        wx, wy = vp.xf.image_to_widget(float(xy[0]), float(xy[1]))
        return QPoint(int(round(wx)), int(round(wy)))

    wp = [wpt(p) for p in pts[:3]]
    empty = QPoint(12, 12)

    # Click point selects. A click on empty plate with one point selected puts
    # that point there (3DE's manual tracking, the e2e round 1 decision); it
    # stays selected. Deselect All clears.
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, wp[0])
    assert win.browser.selected_ids() == [pts[0].id]
    before = pts[0].tracks[cam.id].at(1)
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, empty)
    assert win.browser.selected_ids() == [pts[0].id]
    ex, ey = vp.xf.widget_to_image(float(empty.x()), float(empty.y()))
    assert pts[0].tracks[cam.id].at(1) == pytest.approx((ex, ey), abs=2.5)
    win.session.undo()
    assert pts[0].tracks[cam.id].at(1) == pytest.approx(before)
    win.reg["edit.deselect_all"].trigger()
    assert win.browser.selected_ids() == []

    # Shift+click adds & removes
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, wp[0])
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier, wp[1])
    assert set(win.browser.selected_ids()) == {pts[0].id, pts[1].id}
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier, wp[0])
    assert win.browser.selected_ids() == [pts[1].id]

    # Plain LMB rubber band on empty plate selects points inside box
    win.browser.select([])
    tl = QPoint(min(wp[0].x(), wp[1].x()) - 8, min(wp[0].y(), wp[1].y()) - 8)
    br = QPoint(max(wp[0].x(), wp[1].x()) + 8, max(wp[0].y(), wp[1].y()) + 8)
    _mouse_drag(vp, tl, br, mods=Qt.NoModifier)
    assert {pts[0].id, pts[1].id} <= set(win.browser.selected_ids())

    # Alt+Shift / Alt+Ctrl click toggles existing point off; Alt+drag rubber band adds
    _mouse_drag(vp, tl, br, mods=Qt.AltModifier)
    assert {pts[0].id, pts[1].id} <= set(win.browser.selected_ids())
    QTest.mouseClick(vp, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, wp[0])
    assert pts[0].id not in win.browser.selected_ids() and pts[1].id in win.browser.selected_ids()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.AltModifier | Qt.ControlModifier, wp[1])
    assert pts[1].id not in win.browser.selected_ids()

    # Ctrl+click on empty plate still creates a new point
    n_before = len(list(win.session.project.points()))
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ControlModifier, QPoint(35, 35))
    assert len(list(win.session.project.points())) == n_before + 1

    # MaskTool selection, Shift toggle, and empty click clear
    win.reg["track.mask_tool"].trigger()
    assert vp.tool is win.track.mask_tool
    mt = win.track.mask_tool
    _mouse_drag(vp, QPoint(80, 80), QPoint(140, 130))
    _mouse_drag(vp, QPoint(180, 80), QPoint(240, 130))
    mids = list(Mk.masks_for(win.session.project, cam.id))
    assert len(mids) == 2
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(110, 105))
    assert mt.selected == {mids[0]}
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier, QPoint(210, 105))
    assert mt.selected == set(mids)
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier, QPoint(110, 105))
    assert mt.selected == {mids[1]}
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(20, 400))
    assert mt.selected == set() and mt.cv_sel == set()
    mt.cancel()
    win.reg["track.mask_tool"].trigger()

    # Manual Tracking Edit menu entries
    pane = win.view_area.panes[0]
    _menu_entry(pane.menus, "Edit", "Select All").trigger()
    assert len(win.browser.selected_ids()) == n_before + 1
    _menu_entry(pane.menus, "Edit", "Deselect All").trigger()
    assert win.browser.selected_ids() == []
    win.browser.select([pts[0].id])
    _menu_entry(pane.menus, "Edit", "Invert Selection").trigger()
    assert pts[0].id not in win.browser.selected_ids() and pts[1].id in win.browser.selected_ids()
    _close(win)


# ------------------------------------------------------------------ 3. Lineup (F5) & 3D Orientation (F6)

def test_lineup_and_3d_orientation_selection(tmp_path, monkeypatch):
    app, win, cam, mesh = _make_win(tmp_path, monkeypatch, with_mesh=True, solve=True)

    # ---- Lineup (F5) plate & through-camera pane
    win.apply_layout("Lineup")
    app.processEvents()
    vp = win.viewport
    vp.set_plate_size(1920, 1080)
    vp.resize(960, 540)
    vp.xf.resize(960, 540)
    vp.fit()
    app.processEvents()
    pts = list(win.session.project.points())
    xy0 = pts[0].tracks[cam.id].at(1)
    wx, wy = vp.xf.image_to_widget(float(xy0[0]), float(xy0[1]))
    wp0 = QPoint(int(round(wx)), int(round(wy)))

    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, wp0)
    assert win.browser.selected_ids() == [pts[0].id]
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(12, 12))
    assert win.browser.selected_ids() == []
    QTest.mouseClick(vp, Qt.LeftButton, Qt.AltModifier, wp0)
    assert win.browser.selected_ids() == [pts[0].id]
    QTest.mouseClick(vp, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, wp0)
    assert win.browser.selected_ids() == []

    # Lineup Edit menu
    pane0 = win.view_area.panes[0]
    _menu_entry(pane0.menus, "Edit", "Select All").trigger()
    assert len(win.browser.selected_ids()) == len(pts)
    _menu_entry(pane0.menus, "Edit", "Deselect All").trigger()
    assert win.browser.selected_ids() == []

    # ---- 3D Orientation (F6)
    win.apply_layout("Orientation")
    win.view_area.set_layout("single")
    win.view_area.set_pane_type(0, "perspective")
    v3 = win.view_area.content(0)
    app.processEvents()
    v3.frame_all()
    v3.sync_camera()
    app.processEvents()

    dl = build_scene(win.view3d, v3.vc)
    pt_scr, _ = v3.vc.to_screen(dl.pts)
    pt_hits = []
    for pid, xy in zip(dl.pt_ids, pt_scr):
        h = v3.pick(xy[0], xy[1])
        if h and h[0] == "point":
            pt_hits.append((h[1], QPoint(int(round(xy[0])), int(round(xy[1])))))
    assert len(pt_hits) >= 2
    p0_id, p0_q = pt_hits[0]
    p1_id, p1_q = pt_hits[1]

    m_scr, _ = v3.vc.to_screen(dl.meshes[0].verts)
    m_q = next(QPoint(int(round(xy[0])), int(round(xy[1]))) for xy in m_scr
               if (h := v3.pick(xy[0], xy[1])) and h[0] == "mesh")
    c_scr, _ = v3.vc.to_screen(dl.cam_segs[0][1])
    cam_q = next(QPoint(int(round(xy[0])), int(round(xy[1]))) for xy in c_scr
                 if (h := v3.pick(xy[0], xy[1])) and h[0] == "camera")
    empty_q = QPoint(4, 4)
    assert v3.pick(empty_q.x(), empty_q.y()) is None

    # Alt+click, Alt+Shift add/remove, Alt+Ctrl toggle on 3D points
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier, p0_q)
    assert win.browser.selected_ids() == [p0_id]
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, p1_q)
    assert set(win.browser.selected_ids()) == {p0_id, p1_id}
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, p0_q)
    assert win.browser.selected_ids() == [p1_id]
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier | Qt.ControlModifier, p1_q)
    assert win.browser.selected_ids() == []

    # Alt+click 3D model + Shift-add point + click empty deselects both
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier, m_q)
    assert win.view3d.mesh_selection == [mesh.id] and win.browser.selected_ids() == [mesh.id]
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, p0_q)
    assert set(win.browser.selected_ids()) == {mesh.id, p0_id} and win.view3d.mesh_selection == [mesh.id]
    QTest.mouseClick(v3, Qt.LeftButton, Qt.NoModifier, empty_q)   # plain LMB click on empty 3D space deselects
    assert win.browser.selected_ids() == [] and win.view3d.mesh_selection == []

    # Plain LMB drag still orbits without selecting
    yaw0 = v3.vc.yaw
    _mouse_drag(v3, QPoint(50, 50), QPoint(120, 60), mods=Qt.NoModifier)
    assert v3.vc.yaw != yaw0 and win.browser.selected_ids() == []

    # Re-frame and pick camera frustum
    v3.frame_all()
    v3.sync_camera()
    dl2 = build_scene(win.view3d, v3.vc)
    c_scr2, _ = v3.vc.to_screen(dl2.cam_segs[0][1])
    cam_q2 = next(QPoint(int(round(xy[0])), int(round(xy[1]))) for xy in c_scr2
                  if (h := v3.pick(xy[0], xy[1])) and h[0] == "camera")
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier, cam_q2)
    assert win.browser.selected_ids() == [cam.id]
    dl_sel = build_scene(win.view3d, v3.vc)
    assert any(ln.rgba == SELECT for ln in dl_sel.lines)
    QTest.mouseClick(v3, Qt.LeftButton, Qt.AltModifier, empty_q)
    assert win.browser.selected_ids() == []

    # Rubber-band box in 3D view
    _mouse_drag(v3, QPoint(4, 4), QPoint(v3.width() - 4, v3.height() - 4), mods=Qt.AltModifier)
    assert mesh.id in win.view3d.mesh_selection and len(win.view3d.selected_point_ids()) >= 1

    # 3D Orientation Edit menu
    _menu_entry(win.view_area.panes[0].menus, "Edit", "Deselect All").trigger()
    assert win.browser.selected_ids() == [] and win.view3d.mesh_selection == []
    _menu_entry(win.view_area.panes[0].menus, "Edit", "Select All").trigger()
    assert mesh.id in win.view3d.mesh_selection and len(win.view3d.selected_point_ids()) == len(pts)
    _menu_entry(win.view_area.panes[0].menus, "Edit", "Invert Selection").trigger()
    assert win.browser.selected_ids() == [] and win.view3d.mesh_selection == []
    _close(win)


# ------------------------------------------------------------------ 4. Curve Editor, Deviation Browser, Timeline

def test_curves_deviation_timeline_selection(tmp_path, monkeypatch):
    app, win, cam, _mesh = _make_win(tmp_path, monkeypatch, with_mesh=False, solve=True)
    pts = list(win.session.project.points())

    # ---- Curve Editor
    win.curves.show_graph()
    ge = win.curves.graph
    cv = ge.view
    tx = ChannelRef(cam.id, "tx")
    ge.tree.select_refs([tx])
    cv.resize(700, 350)
    app.processEvents()
    d = cv.shown(tx)
    f0, f1, f2 = int(d.frames[0]), int(d.frames[1]), int(d.frames[2])

    def kpos(idx):
        return QPoint(int(round(cv.sx(d.frames[idx]))), int(round(cv.sy(cv.to_disp(tx, d.values[idx])))))

    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, kpos(0))
    assert cv.selection() == {tx: {f0}}
    QTest.mouseClick(cv, Qt.LeftButton, Qt.ShiftModifier, kpos(1))
    assert cv.selection() == {tx: {f0, f1}}
    QTest.mouseClick(cv, Qt.LeftButton, Qt.ShiftModifier, kpos(0))
    assert cv.selection() == {tx: {f1}}
    QTest.mouseClick(cv, Qt.LeftButton, Qt.ControlModifier, kpos(2))
    assert cv.selection() == {tx: {f1, f2}}
    QTest.mouseClick(cv, Qt.LeftButton, Qt.ControlModifier, kpos(1))
    assert cv.selection() == {tx: {f2}}
    # Click empty space clears
    QTest.mouseClick(cv, Qt.LeftButton, Qt.NoModifier, QPoint(6, 30))
    assert cv.selection() == {}
    # Box drag selects frame numbers
    _mouse_drag(cv, QPoint(min(kpos(0).x(), kpos(1).x()) - 10, min(kpos(0).y(), kpos(1).y()) - 10),
                QPoint(max(kpos(0).x(), kpos(1).x()) + 10, max(kpos(0).y(), kpos(1).y()) + 10))
    assert {f0, f1} <= cv.selection().get(tx, set())
    # Curve Editor Edit menu (Select All CVs must use real frame numbers, not 0..N-1 indices!)
    dock_ge = win.curves.dock_graph
    _menu_entry(dock_ge.pane_menu, "Edit", "Select All CVs").trigger()
    assert cv.selection()[tx] == set(int(f) for f in d.frames)
    assert 0 not in cv.selection()[tx]
    _menu_entry(dock_ge.pane_menu, "Edit", "Deselect All CVs").trigger()
    assert cv.selection() == {}
    cv.selected = {tx: {f0}}
    _menu_entry(dock_ge.pane_menu, "Edit", "Invert CV Selection").trigger()
    assert f0 not in cv.selection()[tx] and f1 in cv.selection()[tx]

    # ---- Deviation Browser
    win.curves.show_deviation()
    db = win.curves.deviation
    dv = db.view
    dv.resize(700, 300)
    win.session.batch("dynw", W.settings_cmds(pts[0], [cam.id], curve=True))
    win.reg["devb.weights.all"].trigger()
    dv.frame_all()
    app.processEvents()
    r0 = dv.deviation_refs[0]
    dd = dv.shown(r0)
    mid = len(dd.frames) // 2
    dc = QPoint(int(round(dv.sx(dd.frames[mid]))), int(round(dv.sy(dv.to_disp(r0, dd.values[mid])))))
    win.browser.select([])
    _mouse_drag(dv, dc - QPoint(4, 4), dc + QPoint(4, 4), mods=Qt.AltModifier)
    assert r0.node_id in win.browser.selected_ids()
    # Alt+Shift single click toggles already selected point off
    QTest.mouseClick(dv, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, dc)
    # Wait: single click picks nearest curve; verify whichever single selected curve was picked is toggled!
    win.browser.select([r0.node_id])
    # Re-create click directly on whichever curve is nearest dc after selecting only it
    from PySide6.QtCore import QRectF
    nearest = dv._points_in_rect(QRectF(dc, dc))
    assert len(nearest) == 1
    win.browser.select(list(nearest))
    QTest.mouseClick(dv, Qt.LeftButton, Qt.AltModifier | Qt.ShiftModifier, dc)
    assert nearest[0] not in win.browser.selected_ids()
    # Alt+click empty clears points
    win.browser.select([r0.node_id])
    QTest.mouseClick(dv, Qt.LeftButton, Qt.AltModifier, QPoint(5, 5))
    assert win.browser.selected_ids() == []
    # Dynamic weight CV click + empty scrub clear
    from rexjaw.core.curves.channels import ChannelData, commit

    wr = ChannelRef(pts[0].id, f"wkey:{cam.id}")
    commit(win.session, {wr: ChannelData([1, 10, 20], [0.05, 0.08, 0.04], interp="spline")}, "wkeys")
    win.browser.select([pts[0].id])
    win.reg["devb.weights.selected"].trigger()
    dv.frame_all()
    app.processEvents()
    wd = dv.shown(wr)
    wk = QPoint(int(round(dv.sx(wd.frames[0]))), int(round(dv.sy(dv.to_disp(wr, wd.values[0])))))
    QTest.mouseClick(dv, Qt.LeftButton, Qt.NoModifier, wk)
    assert wr in dv.selection()
    QTest.mouseClick(dv, Qt.LeftButton, Qt.NoModifier, QPoint(500, 280))
    assert dv.selection() == {}

    # ---- Timeline Editor
    win.curves.dock_timeline.show()
    tl = win.curves.timeline
    tlc = tl.canvas
    tlc.resize(700, 350)
    app.processEvents()
    prows = [r for r in tlc.rows() if r[0] == "point"]
    assert len(prows) >= 3
    row_pts = [r[1] for r in prows]
    row_ys = [int(r[2]) + 5 for r in prows]

    QTest.mouseClick(tlc, Qt.LeftButton, Qt.NoModifier, QPoint(10, row_ys[0]))
    assert win.browser.selected_ids() == [row_pts[0].id]
    QTest.mouseClick(tlc, Qt.LeftButton, Qt.ControlModifier, QPoint(10, row_ys[1]))
    assert set(win.browser.selected_ids()) == {row_pts[0].id, row_pts[1].id}
    QTest.mouseClick(tlc, Qt.LeftButton, Qt.ControlModifier, QPoint(10, row_ys[0]))
    assert win.browser.selected_ids() == [row_pts[1].id]
    QTest.mouseClick(tlc, Qt.LeftButton, Qt.NoModifier, QPoint(10, row_ys[0]))
    QTest.mouseClick(tlc, Qt.LeftButton, Qt.ShiftModifier, QPoint(10, row_ys[2]))
    assert set(win.browser.selected_ids()) == {row_pts[0].id, row_pts[1].id, row_pts[2].id}

    # Click empty area below rows clears
    QTest.mouseClick(tlc, Qt.LeftButton, Qt.NoModifier, QPoint(10, tlc.height() - 4))
    assert win.browser.selected_ids() == []

    # Alt+drag rubber band across rows
    _mouse_drag(tlc, QPoint(150, row_ys[0]), QPoint(220, row_ys[2]), mods=Qt.AltModifier)
    assert {row_pts[0].id, row_pts[1].id, row_pts[2].id} <= set(win.browser.selected_ids())

    # Timeline Edit menu
    dock_tl = win.curves.dock_timeline
    _menu_entry(dock_tl.pane_menu, "Edit", "Deselect All Points").trigger()
    assert win.browser.selected_ids() == []
    _menu_entry(dock_tl.pane_menu, "Edit", "Select All Points").trigger()
    assert len(win.browser.selected_ids()) == len(pts)
    _close(win)


# ------------------------------------------------------------------ 5. Area-under-mouse hotkeys

def test_selection_hotkeys_follow_area_under_mouse(tmp_path, monkeypatch):
    app, win, cam, _mesh = _make_win(tmp_path, monkeypatch, with_mesh=False, solve=True)
    pts = list(win.session.project.points())
    win.apply_layout("Solving")
    win.curves.show_graph()
    ge = win.curves.graph
    tx = ChannelRef(cam.id, "tx")
    ge.tree.select_refs([tx])
    ge.view.resize(400, 250)
    win.curves.dock_timeline.show()
    app.processEvents()

    def hover_and_key(w, key, mods):
        QCursor.setPos(w.mapToGlobal(w.rect().center()))
        w.setFocus()
        app.processEvents()
        QTest.keyClick(w, key, mods)
        app.processEvents()

    # Over Curve Editor: Ctrl+A selects Curve Editor CVs, leaves Object Browser alone
    win.browser.select([])
    ge.view.clear_selection()
    hover_and_key(ge.view, Qt.Key_A, Qt.ControlModifier)
    assert tx in ge.view.selection() and win.browser.selected_ids() == []
    hover_and_key(ge.view, Qt.Key_I, Qt.ControlModifier)
    assert ge.view.selection() == {}
    ge.view.selected = {tx: {int(ge.view.data[tx].frames[0])}}
    hover_and_key(ge.view, Qt.Key_A, Qt.ControlModifier | Qt.ShiftModifier)
    assert ge.view.selection() == {}

    # Over 2D plate (Tracking): Ctrl+A / Ctrl+I / Ctrl+Shift+A operates on points
    win.apply_layout("Tracking")
    win.viewport.set_plate_size(1920, 1080)
    win.viewport.fit()
    app.processEvents()
    hover_and_key(win.viewport, Qt.Key_A, Qt.ControlModifier)
    assert set(win.browser.selected_ids()) == {p.id for p in pts}
    hover_and_key(win.viewport, Qt.Key_A, Qt.ControlModifier | Qt.ShiftModifier)
    assert win.browser.selected_ids() == []
    win.browser.select([pts[0].id])
    hover_and_key(win.viewport, Qt.Key_I, Qt.ControlModifier)
    assert pts[0].id not in win.browser.selected_ids() and pts[1].id in win.browser.selected_ids()

    # Over Object Browser: Ctrl+A selects browser items (including non-points)
    hover_and_key(win.browser.tree.viewport(), Qt.Key_A, Qt.ControlModifier)
    assert cam.id in win.browser.selected_ids()
    hover_and_key(win.browser.tree.viewport(), Qt.Key_A, Qt.ControlModifier | Qt.ShiftModifier)
    assert win.browser.selected_ids() == []

    # Over 3D Orientation view: Ctrl+A selects 3D scene items
    win.apply_layout("Orientation")
    win.view_area.set_layout("single")
    win.view_area.set_pane_type(0, "perspective")
    v3 = win.view_area.content(0)
    app.processEvents()
    hover_and_key(v3, Qt.Key_A, Qt.ControlModifier)
    assert set(pts[i].id for i in range(len(pts))) <= set(win.browser.selected_ids())
    hover_and_key(v3, Qt.Key_A, Qt.ControlModifier | Qt.ShiftModifier)
    assert win.browser.selected_ids() == []

    # QLineEdit typing keeps Ctrl+A for selecting text
    pp = win.track.points_panel
    pp.b_filter.setChecked(True)
    app.processEvents()
    pp.f_name.setText("hello")
    pp.f_name.setFocus()
    QCursor.setPos(pp.f_name.mapToGlobal(pp.f_name.rect().center()))
    app.processEvents()
    QTest.keyClick(pp.f_name, Qt.Key_A, Qt.ControlModifier)
    assert pp.f_name.selectedText() == "hello" and win.browser.selected_ids() == []
    _close(win)
