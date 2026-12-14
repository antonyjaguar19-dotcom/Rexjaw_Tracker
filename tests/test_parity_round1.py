"""Tests for 3DE parity round 1 (docs/AGY_PARITY_ROUND1.md)."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    from rexjaw.ui import theme

    theme.apply(app, "studio")
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    theme.apply(app, "plain")


def _label(a) -> str:
    return a.text().split("\t", 1)[0].replace("&&", "&")


def _find(menu, label: str):
    return next(a for a in menu.actions() if _label(a) == label)


def _menu_rows(menu) -> list[str]:
    out = []
    for a in menu.actions():
        if a.isSeparator():
            out.append("---")
        else:
            out.append(_label(a))
    return out


def _config_menu(bar):
    return next(a.menu() for a in bar.actions() if a.text().replace("&", "") == "Config")


# ----------------------------------------------------------------------- CFG-1

def test_cfg1_panel_and_view_config_menus_and_actions(win):
    docks = {d.objectName(): d for d in win.docks}
    expected_panel = [
        "Push Pane Up/Left",
        "Push Pane Down/Right",
        "---",
        "Move to Separate Window",
        "---",
        "Add Horizontal Pane",
        "Add Vertical Pane",
    ]
    for name in ("dock.browser", "dock.track_points", "dock.deviation_browser",
                 "dock.graph_editor", "dock.timeline", "dock.attributes"):
        cfg = _config_menu(docks[name].pane_menu)
        assert _menu_rows(cfg) == expected_panel, name

    # View pane Config menu omits Move to Separate Window
    win.reg["env.orientation"].trigger()
    QApplication.processEvents()
    pane = win.view_area.panes[0]
    v_cfg = _config_menu(pane.menus)
    assert _menu_rows(v_cfg) == [
        "Push Pane Up/Left",
        "Push Pane Down/Right",
        "---",
        "Add Horizontal Pane",
        "Add Vertical Pane",
    ]

    # Push Pane Down/Right and Up/Left swap stacked docks in Basic (F2)
    win.reg["env.tracking"].trigger()
    QApplication.processEvents()
    ob, pb = docks["dock.browser"], docks["dock.track_points"]
    y_ob_0, y_pb_0 = ob.y(), pb.y()
    assert y_ob_0 < y_pb_0
    next(a for a in _config_menu(ob.pane_menu).actions() if a.text() == "Push Pane Down/Right").trigger()
    QApplication.processEvents()
    assert pb.y() < ob.y()
    next(a for a in _config_menu(ob.pane_menu).actions() if a.text() == "Push Pane Up/Left").trigger()
    QApplication.processEvents()
    assert ob.y() < pb.y()

    # Move to Separate Window floats the dock
    assert not ob.isFloating()
    next(a for a in _config_menu(ob.pane_menu).actions() if a.text() == "Move to Separate Window").trigger()
    QApplication.processEvents()
    assert ob.isFloating()

    # Push Pane on multi-pane ViewArea swaps view panes
    va = win.view_area
    va.set_layout("side")
    va.set_pane_type(0, "2d")
    va.set_pane_type(1, "perspective")
    QApplication.processEvents()
    next(a for a in _config_menu(va.panes[0].menus).actions() if a.text() == "Push Pane Down/Right").trigger()
    QApplication.processEvents()
    assert va.panes[0].kind == "perspective" and va.panes[1].kind == "2d"


# ----------------------------------------------------------------------- CFG-2

def test_cfg2_add_pane_submenus_match_3de(win):
    from rexjaw.ui.menu_look import is_orange
    from rexjaw.ui.pane_config import ADD_PANE_ITEMS

    expected_rows = [
        "Object Browser...",
        "Deviation Browser...",
        "---",
        "Timeline Editor...",
        "Curve Editor...",
        "---",
        "Attribute Editor...",
        "Parameter Adjustment...",
        "Image Controls...",
        "Python Console...",
        "---",
        "Align Point To Reference Pattern...",
        "Define Point Defaults...",
        "Display Camera Differences...",
        "Display Distortion Values...",
        "Display Marker Size...",
        "Distortion 2D Lookup Table Tool...",
        "Distortion Animation Tool...",
        "Image Controls Animation Tool...",
        "Image Warp",
        "LSF Sequence Tool...",
        "Nudge Tool Settings...",
        "Object PGroup Z Distance Tool...",
        "Push Points Tool...",
        "Python Command Help...",
        "Rotomation Editor...",
        "Transform 3D Camera/Object Move to Poses...",
        "Transform Mask Settings...",
    ]
    docks = {d.objectName(): d for d in win.docks}
    ob = docks["dock.browser"]
    ob_cfg = _config_menu(ob.pane_menu)
    for sub_title in ("Add Horizontal Pane", "Add Vertical Pane"):
        sub = next(a.menu() for a in ob_cfg.actions() if a.text() == sub_title)
        assert _menu_rows(sub) == expected_rows
        acts = [a for a in sub.actions() if not a.isSeparator()]
        spec_items = [x for x in ADD_PANE_ITEMS if x is not None]
        assert [is_orange(a) for a in acts] == [x[2] for x in spec_items]
        for a, (_, spec, _) in zip(acts, spec_items):
            if spec is None:
                assert not a.isEnabled()
                assert a.toolTip() == "Not in RexJaw yet"
            elif spec.startswith("act:"):
                assert a.isEnabled()
                assert spec.split(":", 1)[1] in win.reg.actions
            else:
                assert a.isEnabled()
                assert spec.split(":", 1)[1] in docks

    # Triggering a dock entry splits/shows that panel
    db = docks["dock.deviation_browser"]
    db.hide()
    horiz = next(a.menu() for a in ob_cfg.actions() if a.text() == "Add Horizontal Pane")
    next(a for a in horiz.actions() if a.text() == "Deviation Browser...").trigger()
    QApplication.processEvents()
    assert db.isVisible() and not db.isFloating()


# ----------------------------------------------------------------------- CFG-3

def test_cfg3_main_menubar_config_menu(win):
    assert _menu_rows(win.config_menu) == ["Add Horizontal Pane", "Add Vertical Pane"]
    ob = next(d for d in win.docks if d.objectName() == "dock.browser")
    ob_horiz = next(a.menu() for a in _config_menu(ob.pane_menu).actions() if a.text() == "Add Horizontal Pane")
    main_horiz = next(a.menu() for a in win.config_menu.actions() if a.text() == "Add Horizontal Pane")
    main_vert = next(a.menu() for a in win.config_menu.actions() if a.text() == "Add Vertical Pane")
    assert _menu_rows(main_horiz) == _menu_rows(ob_horiz)
    assert _menu_rows(main_vert) == _menu_rows(ob_horiz)

    # Triggering Parameter Adjustment... from main Config menu runs adjust.open
    called = []
    win.reg["adjust.open"].triggered.connect(lambda: called.append(True))
    next(a for a in main_horiz.actions() if a.text() == "Parameter Adjustment...").trigger()
    QApplication.processEvents()
    assert called == [True]


# --------------------------------------------------------------------- TITLE-1

def test_title1_view_pane_title_menu_available_and_switches_pane(win):
    expected = [
        "Overview Controls",
        "Manual Tracking Controls",
        "Distortion Grid Controls",
        "Autotracking Controls",
        "Lineup Controls",
        "3D Orientation Controls",
    ]
    # Available across 2D, 3D, and non-MT environments like Motion Curves
    for env_aid, kind in (("env.tracking", "2d"), ("env.orientation", "perspective"), ("env.motion_curves", "2d")):
        win.reg[env_aid].trigger()
        QApplication.processEvents()
        menu = win._view_title_menu(kind)
        assert menu is not None and _menu_rows(menu) == expected, env_aid

    # In a multi-pane split, picking from pane 1's title menu switches only that pane
    win.reg["env.tracking"].trigger()
    QApplication.processEvents()
    va = win.view_area
    va.set_layout("side")
    va.set_pane_type(0, "2d")
    va.set_pane_type(1, "perspective")
    QApplication.processEvents()
    assert va.panes[0].title.is_menu and va.panes[1].title.is_menu

    va._title_pane = 1
    try:
        win.reg["mt.controls.manual_tracking"].trigger()
    finally:
        va._title_pane = None
    QApplication.processEvents()
    assert va.layout_name == "side"
    assert va.panes[0].kind == "2d" and va.panes[1].kind == "2d"

    va._title_pane = 0
    try:
        win.reg["mt.controls.orientation"].trigger()
    finally:
        va._title_pane = None
    QApplication.processEvents()
    assert va.layout_name == "side"
    assert va.panes[0].kind == "perspective" and va.panes[1].kind == "2d"


# --------------------------------------------------------------------- TITLE-2

def test_title2_object_and_point_browser_title_menus(win):
    expected = [
        "Show All",
        "Show Points of Current Pointgroup Only",
        "Show Cameras Only",
        "Show Point Groups Only",
        "Show Lens Objects Only",
    ]
    docks = {d.objectName(): d for d in win.docks}
    ob_title = docks["dock.browser"].title_menu
    pb_title = docks["dock.track_points"].title_menu
    assert _menu_rows(ob_title) == expected
    assert _menu_rows(pb_title) == expected
    assert next(a for a in ob_title.actions() if a.text() == "Show All").isChecked()
    assert next(a for a in pb_title.actions() if a.text() == "Show Points of Current Pointgroup Only").isChecked()

    # Switching Point Browser @ menu toggles its list modes
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Camera, Lens, Point, PointGroup

    win.reg["file.new"].trigger()
    proj = win.session.project
    lens = Lens(name="L1")
    cam = Camera(name="Cam1", lens_id=lens.id)
    cam_grp = PointGroup(name="CamGrp", kind="camera", camera_id=cam.id, points=[Point(name="cam_pt")])
    win.session.run(AddNode(lens, proj.id))
    win.session.run(AddNode(cam, proj.id))
    win.session.run(AddNode(cam_grp, proj.id))
    win.set_active_camera(cam.id)
    win.session.run(AddNode(PointGroup(name="ObjGrp", kind="object",
                                       points=[Point(name="obj_pt")]), proj.id))
    pp = win.track.points_panel
    pp.refresh()
    # default: current (camera) pointgroup only
    assert [pp.table.item(r, 0).text() for r in range(pp.table.rowCount())] == ['"cam_pt":']
    win.reg["ptb.show.groups"].trigger()
    QApplication.processEvents()
    assert pp.table.rowCount() == len(win.session.project.groups)
    win.reg["ptb.show.all"].trigger()
    QApplication.processEvents()
    assert any(pp.table.item(r, 0).text() == '"obj_pt":' for r in range(pp.table.rowCount()))
    win.reg["ptb.show.cameras"].trigger()
    QApplication.processEvents()
    assert pp.table.rowCount() == len(win.session.project.cameras)
    win.reg["ptb.show.lenses"].trigger()
    QApplication.processEvents()
    assert pp.table.rowCount() == len(win.session.project.lenses)
    win.reg["ptb.show.points"].trigger()
    QApplication.processEvents()


# --------------------------------------------------------------------- TITLE-3

def test_title3_timeline_title_menu(win):
    d = next(x for x in win.docks if x.objectName() == "dock.timeline")
    assert _menu_rows(d.title_menu) == [
        "Reset View",
        "---",
        "Hide Selected Points",
        "Show Selected Points",
        "Show All Points",
        "---",
        "Show Red Frame Markings",
    ]
    red = next(a for a in d.title_menu.actions() if a.text() == "Show Red Frame Markings")
    assert red.isCheckable() and red.isChecked()
    assert win.curves.timeline.show_red_markings is True
    red.trigger()
    QApplication.processEvents()
    assert win.curves.timeline.show_red_markings is False
    red.trigger()
    QApplication.processEvents()
    assert win.curves.timeline.show_red_markings is True


# --------------------------------------------------------------------- TITLE-4

def test_title4_deviation_curve_and_attribute_title_menus(win):
    docks = {d.objectName(): d for d in win.docks}
    # Deviation Browser
    db = docks["dock.deviation_browser"]
    assert _menu_rows(db.title_menu) == [
        "Reset View",
        "---",
        "Show Point Deviation Curves",
        "Show Point Weight Curves",
        "Show Average Deviation Curve",
        "Show Deviation Value",
        "---",
        "Recalculate Point Deviation...",
        "Reset Deviation Curves...",
    ]
    # Curve Editor
    ce = docks["dock.graph_editor"]
    assert _menu_rows(ce.title_menu) == ["Reset View"]
    # Attribute Editor
    ae = docks["dock.attributes"]
    assert _menu_rows(ae.title_menu) == ["Close"]
    assert ae.isVisible()
    ae.title_menu.actions()[0].trigger()
    QApplication.processEvents()
    assert not ae.isVisible()


# ------------------------------------------------------------------------ PB-1

def test_pb1_point_browser_edit_view_config_menus(win):
    pb = next(d for d in win.docks if d.objectName() == "dock.track_points")
    assert [a.text() for a in pb.pane_menu.actions()] == ["Edit", "View", "Config"]
    menus = {a.text(): a.menu() for a in pb.pane_menu.actions()}
    assert _menu_rows(menus["Edit"]) == [
        "Add Sequence Camera...",
        "Add Reference Camera...",
        "Add Point Group...",
        "Add Lens...",
        "Delete...",       # 3DE: no separator before Delete... here
        "---",
        "Convert To Surveyed",
        "Copy Current Frame to Reference Frame",
        "Copy Mocap Animation Data...",
        "Duplicate Camera...",
        "Duplicate Lens",
        "Duplicate Point Group...",
        "Duplicate Point...",
        "Move Points To Another Point Group",
        "Rename Points...",
        "---",
        "Point",
        "Select Previous Point",
        "Select Next Point",
        "---",
        "Select All",
        "Deselect All",
        "Invert Selection",
    ]
    assert _menu_rows(menus["View"]) == [
        "Configure Point Infos",
        "---",
        "Hide Selected Points",
        "Toggle Hide Selected Points",
        "Unhide All Points",
        "Unhide Selected Points",
        "---",
        "Hide From Display Area",
        "Show All Hidden Points",
    ]


# ------------------------------------------------------------------------ RC-1

def test_rc1_camera_right_click_menu(win):
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Camera, Lens
    from rexjaw.ui.menu_look import is_orange

    win.reg["file.new"].trigger()
    proj = win.session.project
    l1, l2 = Lens(name="LensA"), Lens(name="LensB")
    c1 = Camera(name="CamA", lens_id=l1.id)
    c2 = Camera(name="CamB", lens_id=l2.id)
    for n in (l1, l2, c1, c2):
        win.session.run(AddNode(n, proj.id))
    win.set_active_camera(c1.id)
    win.browser.select([c2.id])

    m = win.browser.context_menu_builder(c2, win.browser.tree)
    assert m is not None
    assert _menu_rows(m) == [
        "Set Current Camera",
        "---",
        "Add New",
        "Delete...",
        "---",
        "Modify",
        "---",
        "Duplicate Camera...",
        "Select Lens",
        "---",
        "Close",
    ]
    add = next(a.menu() for a in m.actions() if a.text() == "Add New")
    assert _menu_rows(add) == ["Sequence Camera...", "Reference Camera...", "Autotracking Spline Mask..."]
    mod = next(a.menu() for a in m.actions() if a.text() == "Modify")
    assert _menu_rows(mod) == ["Enabled", "Proxy Footage", "Lens"]
    proxy = next(a.menu() for a in mod.actions() if a.text() == "Proxy Footage")
    assert _menu_rows(proxy) == ["Main", "Proxy 1:2", "Proxy 1:4", "Proxy 1:8"]
    lens_menu = next(a.menu() for a in mod.actions() if a.text() == "Lens")
    assert _menu_rows(lens_menu) == ["LensA", "LensB"]

    for orange_lbl in ("Duplicate Camera...", "Select Lens"):
        assert is_orange(_find(m, orange_lbl))

    # Functional actions: Set Current Camera, Modify > Enabled / Proxy / Lens, Select Lens
    _find(m, "Set Current Camera").trigger()
    assert win.camera_id == c2.id
    _find(mod, "Enabled").trigger()
    assert not c2.enabled
    _find(proxy, "Proxy 1:4").trigger()
    assert c2.proxy == "1:4"
    _find(lens_menu, "LensA").trigger()
    assert c2.lens_id == l1.id
    _find(m, "Select Lens").trigger()
    assert win.browser.selected_ids() == [l1.id]


# ------------------------------------------------------------------------ RC-2

def test_rc2_pgroup_right_click_menu(win):
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Camera, Lens, Point, PointGroup
    from rexjaw.ui.menu_look import is_orange

    win.reg["file.new"].trigger()
    proj = win.session.project
    lens = Lens(name="L1")
    cam = Camera(name="Cam1", lens_id=lens.id)
    g1 = PointGroup(name="CamGrp", kind="camera", camera_id=cam.id, points=[Point(name="p1")])
    g2 = PointGroup(name="ObjGrp", kind="object", camera_id=cam.id, points=[Point(name="p2"), Point(name="p3")])
    for n in (lens, cam, g1, g2):
        win.session.run(AddNode(n, proj.id))
    win.set_active_camera(cam.id)
    win.browser.select([g2.id])

    m = win.browser.context_menu_builder(g2, win.browser.tree)
    assert m is not None
    assert _menu_rows(m) == [
        "Set Current Point Group",
        "---",
        "Add New",
        "Delete...",
        "---",
        "Select",
        "Modify",
        "---",
        "Duplicate Point Group...",
        "Export 2D Tracks...",
        "Import 2D Tracks...",
        "---",
        "Close",
    ]
    add = next(a.menu() for a in m.actions() if a.text() == "Add New")
    assert _menu_rows(add) == [
        "Point Group...", "---", "Point Set...", "Point...", "---",
        "Import Obj File...", "Cube", "Cone", "Cylinder", "Sphere", "---",
        "Import Raw LIDAR Scan...", "Plane",
    ]
    assert is_orange(_find(add, "Import Raw LIDAR Scan..."))
    assert is_orange(_find(add, "Plane"))
    sel = next(a.menu() for a in m.actions() if a.text() == "Select")
    assert _menu_rows(sel) == ["All Points", "No Points", "Invert Points", "Filter Points..."]
    mod = next(a.menu() for a in m.actions() if a.text() == "Modify")
    assert _menu_rows(mod) == ["Enabled", "Point Group Type"]
    gt = next(a.menu() for a in mod.actions() if a.text() == "Point Group Type")
    assert _menu_rows(gt) == ["Camera", "Object", "Mocap"]

    for orange_lbl in ("Duplicate Point Group...", "Export 2D Tracks...", "Import 2D Tracks..."):
        assert is_orange(_find(m, orange_lbl))

    # Functional checks
    next(a for a in m.actions() if a.text() == "Set Current Point Group").trigger()
    assert win._current_of_kind("group") == g2.id
    pp = win.track.points_panel
    assert [pp.table.item(r, 0).text() for r in range(pp.table.rowCount())] == ['"p2":', '"p3":']
    next(a for a in mod.actions() if a.text() == "Enabled").trigger()
    assert not g2.enabled
    next(a for a in gt.actions() if a.text() == "Mocap").trigger()
    assert g2.kind == "mocap"
    next(a for a in sel.actions() if a.text() == "All Points").trigger()
    assert set(win.browser.selected_ids()) == {p.id for p in g2.points}


# ------------------------------------------------------------------------ RC-3

def test_rc3_lens_right_click_menu(win):
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Lens
    from rexjaw.ui.menu_look import is_orange

    win.reg["file.new"].trigger()
    proj = win.session.project
    lens = Lens(name="LensA")
    win.session.run(AddNode(lens, proj.id))
    win.browser.select([lens.id])

    m = win.browser.context_menu_builder(lens, win.browser.tree)
    assert m is not None
    assert _menu_rows(m) == [
        "Add New",
        "Delete...",
        "---",
        "Duplicate Lens",
        "Export Lens...",
        "Import Lens...",
        "---",
        "Close",
    ]
    add = next(a.menu() for a in m.actions() if a.text() == "Add New")
    assert _menu_rows(add) == ["Lens..."]
    for orange_lbl in ("Duplicate Lens", "Export Lens...", "Import Lens..."):
        assert is_orange(_find(m, orange_lbl))

    # Functional: Duplicate Lens works
    _find(m, "Duplicate Lens").trigger()
    assert len(proj.lenses) == 2


# ------------------------------------------------------------------------ RC-4

def test_rc4_point_right_click_in_point_and_object_browser(win):
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Camera, Lens, Point, PointGroup
    from rexjaw.core.track import data as D
    from rexjaw.ui import browser_menus
    from rexjaw.ui.menu_look import is_orange

    win.reg["file.new"].trigger()
    proj = win.session.project
    lens = Lens(name="L1")
    cam = Camera(name="Cam1", lens_id=lens.id)
    p_b = Point(name="z_pt")
    p_a = Point(name="a_pt")
    grp = PointGroup(name="CamGrp", kind="camera", camera_id=cam.id, points=[p_b, p_a])
    for n in (lens, cam, grp):
        win.session.run(AddNode(n, proj.id))
    win.set_active_camera(cam.id)
    win.browser.select([p_b.id])

    ob_m = win.browser.context_menu_builder(p_b, win.browser.tree)
    assert ob_m is not None
    expected_base = [
        "Add New",
        "Delete...",
        "---",
        "Select",
        "Sort",
        "Modify",
        "---",
        "Duplicate Point...",
        "Export 2D Tracks...",
        "Group Points...",
        "Import 2D Tracks...",
        "---",
        "Close",
    ]
    assert _menu_rows(ob_m) == expected_base

    pp = win.track.points_panel
    pb_m = browser_menus.point_menu(win, p_b, pp, points_panel=pp)
    assert _menu_rows(pb_m) == expected_base + ["---", "Columns"]

    add = next(a.menu() for a in pb_m.actions() if a.text() == "Add New")
    assert _menu_rows(add) == ["Point Set...", "Point..."]
    sel = next(a.menu() for a in pb_m.actions() if a.text() == "Select")
    assert _menu_rows(sel) == ["All Points", "No Points", "Invert Points", "Filter Points..."]
    srt = next(a.menu() for a in pb_m.actions() if a.text() == "Sort")
    assert _menu_rows(srt) == ["By Name"]
    mod = next(a.menu() for a in pb_m.actions() if a.text() == "Modify")
    assert _menu_rows(mod) == [
        "Color", "3D Point Color", "Hide From Display Area", "Lock 2D Tracking Curve",
        "---", "Trackingmode", "Direction", "---",
        "Calculation", "Survey", "Infinitely Distant",
    ]
    for lbl in ("Duplicate Point...", "Export 2D Tracks...", "Group Points...", "Import 2D Tracks..."):
        assert is_orange(_find(pb_m, lbl))

    # Functional: Sort > By Name, Modify > Color / 3D Point Color / Trackingmode / Direction / Calculation / Survey / Infinite
    next(a for a in srt.actions() if a.text() == "By Name").trigger()
    assert [pp.table.item(r, 0).text() for r in range(pp.table.rowCount())] == ['"a_pt":', '"z_pt":']

    cm = next(a.menu() for a in mod.actions() if a.text() == "Color")
    next(a for a in cm.actions() if a.text() == "Blue").trigger()
    assert p_b.color == "#3399ff"
    c3 = next(a.menu() for a in mod.actions() if a.text() == "3D Point Color")
    next(a for a in c3.actions() if a.text() == "Purple").trigger()
    assert p_b.color3d == "purple"
    tm = next(a.menu() for a in mod.actions() if a.text() == "Trackingmode")
    next(a for a in tm.actions() if a.text() == "Marker").trigger()
    assert D.settings_for(proj, p_b.id).mode == "marker"
    dm = next(a.menu() for a in mod.actions() if a.text() == "Direction")
    next(a for a in dm.actions() if a.text() == "Backward Only").trigger()
    assert D.settings_for(proj, p_b.id).direction == "backward"
    calc = next(a.menu() for a in mod.actions() if a.text() == "Calculation")
    next(a for a in calc.actions() if a.text() == "Passive").trigger()
    assert p_b.passive is True
    sm = next(a.menu() for a in mod.actions() if a.text() == "Survey")
    next(a for a in sm.actions() if a.text() == "Exactly Surveyed").trigger()
    assert p_b.survey == "exact"
    next(a for a in mod.actions() if a.text() == "Infinitely Distant").trigger()
    assert p_b.infinite is True


# ------------------------------------------------------------------------ RC-5

def test_rc5_no_right_click_in_3d_channel_list_timeline_attrs(win):
    from PySide6.QtCore import Qt

    assert getattr(win.view3d, "menu_builder", None) is None
    ge = win.curves.graph
    assert ge.tree.tree.contextMenuPolicy() == Qt.NoContextMenu
    assert not hasattr(ge, "_tree_menu")
    tl = win.curves.timeline
    assert tl.contextMenuPolicy() == Qt.NoContextMenu
    assert tl.canvas.contextMenuPolicy() == Qt.NoContextMenu
    assert win.attrs.contextMenuPolicy() == Qt.NoContextMenu

    # Channel list actions live in Curve Editor header menus
    ge_dock = next(d for d in win.docks if d.objectName() == "dock.graph_editor")
    ge_menus = {a.text(): a.menu() for a in ge_dock.pane_menu.actions()}
    ge_edit_ids = {a.objectName() for a in ge_menus["Edit"].actions()}
    assert {"curves.lock", "curves.unlock", "ce.edit_dynamic", "ce.bake_dynamic"} <= ge_edit_ids
    assert "Isolate / Show All Channels" in _menu_rows(ge_menus["View"]) or any(
        a.objectName() == "curves.isolate" for a in ge_menus["View"].actions()
    )

    # 3D right-click actions are reachable from Orientation header menus too
    win.reg["env.orientation"].trigger()
    QApplication.processEvents()
    or_menus = {a.text(): a.menu() for a in win.view_area.panes[0].menus.actions()}
    edit_ids = {a.objectName() for a in or_menus["Edit"].actions()}
    view_rows = _menu_rows(or_menus["View"])
    assert {"view3d.ground", "view3d.manipulator"} <= edit_ids
    assert {"Frame selection (3D)", "Frame all (3D)", "Split and display"} <= set(view_rows)
    model_rows = _menu_rows(or_menus["3D Models"])
    assert {"Project 2D Points", "Extract", "Lineup and projection"} <= set(model_rows)


# ---------------------------------------------------------------------- MAIN-1

def test_main1_rexjaw_logo_menu_order(win):
    rows = _menu_rows(win.file_menu)
    assert rows[:12] == [
        "New Project",
        "Open Project...",
        "Open Recent",
        "Save Project...",
        "Save Project As...",
        "---",
        "3DE Ascii",
        "Export Project",
        "File",
        "---",
        "Exit",
        "---",
    ]
    assert rows[-1] == "About..."
    ascii_m = next(a.menu() for a in win.file_menu.actions() if a.text() == "3DE Ascii")
    assert _menu_rows(ascii_m) == ["Export...", "Import...", "Merge..."]
    file_m = next(a.menu() for a in win.file_menu.actions() if a.text() == "File")
    assert _menu_rows(file_m) == ["Export", "Import"]


# ---------------------------------------------------------------------- MAIN-2

def test_main2_windows_menu_and_new_window(win):
    rows = _menu_rows(win.window_menu)
    assert rows == [
        "Object Browser...",
        "Deviation Browser...",
        "Timeline Editor...",
        "Curve Editor...",
        "---",
        "Attribute Editor...",
        "Parameter Adjustment Window...",
        "Image Controls Window...",
        "Python Console Window...",
        "Online Help Window...",
        "---",
        "New RexJaw Window...",
        "---",
        "Point Browser",
        "Calc Settings",
        "Panels",
    ]
    assert win.reg["window.new_window"].shortcut().toString() == "Alt+0"
    w2 = win.open_new_window()
    try:
        assert w2.session is win.session
        assert w2.isVisible()
        cam = win.session.add_camera("SharedCam")
        QApplication.processEvents()
        assert w2.session.project.find(cam.id).name == "SharedCam"
        assert w2 in win._extra_windows
    finally:
        w2.close()
        while win.session.undo_stack.can_undo:
            win.session.undo_stack.undo()
        win.session.undo_stack.set_clean()
        QApplication.processEvents()
    assert w2 not in win._extra_windows


# ---------------------------------------------------------------------- MAIN-3

def test_main3_environments_menu_labels_and_no_shortcuts(win):
    rows = _menu_rows(win.env_menu)
    assert rows == [
        "Configure...",
        "Reset to Defaults",
        "---",
        "Default",
        "Basic",
        "Overview",
        "Tracking Only",
        "Autotracking",
        "Timeline",
        "Edit Distortion",
        "Motion Curves",
        "Orientation",
        "Lineup",
        "---",
        "Calc",
    ]
    for a in win.env_menu.actions():
        if not a.isSeparator():
            assert a.shortcut().isEmpty(), f"Unexpected shortcut on {a.text()}: {a.shortcut().toString()}"
    assert win.reg["env.tracking"].shortcut().toString() == "F2"
    assert win.reg["env.overview"].shortcut().toString() == "F1"


# ---------------------------------------------------------------------- MAIN-4

def test_main4_options_reload_default_toggles(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    rows = _menu_rows(win.options_menu)
    assert rows[:5] == [
        "&Preferences...",
        "Restore Default Shortcuts...",
        "Reload Default Toggle States...",
        "Save Current Window Layout...",
        "---",
    ]
    assert "Manage Licenses..." not in rows

    # Flip a few representative toggles (exclusive radio group + standalone)
    assert win.reg["tl.red_markings"].isChecked() is True
    assert win.reg["ptb.show.points"].isChecked() is True
    assert win.reg["view.safe_areas"].isChecked() is False

    win.reg["tl.red_markings"].trigger()
    win.reg["ptb.show.all"].trigger()
    win.reg["view.safe_areas"].trigger()
    assert win.reg["tl.red_markings"].isChecked() is False
    assert win.reg["ptb.show.all"].isChecked() is True
    assert win.reg["ptb.show.points"].isChecked() is False
    assert win.reg["view.safe_areas"].isChecked() is True

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win.reg["options.reload_toggles"].trigger()

    assert win.reg["tl.red_markings"].isChecked() is True
    assert win.reg["ptb.show.points"].isChecked() is True
    assert win.reg["ptb.show.all"].isChecked() is False
    assert win.reg["view.safe_areas"].isChecked() is False
    for act, default in win._default_toggles:
        assert act.isChecked() is default, act.objectName() or act.text()


# ---------------------------------------------------------------------- MAIN-5

def test_main5_playback_menu_labels_and_order(win):
    rows = _menu_rows(win.playback_menu)
    assert rows[:13] == [
        "Import Buffer Compression File...",
        "Export Buffer Compression File...",
        "Clear Imagebuffers...",
        "Clear Render Cache Only...",
        "---",
        "Playback Mode",
        "Playback Speed",
        "---",
        "Adjust Playback Range...",
        "Export Fast Buffer Compression File...",
        "Import Reference Camera Footage...",
        "Reset Playback Range...",
        "---",
    ]
    assert rows[-2:] == ["---", "Playback Size"]
    assert win.reg["play.reset_range"].shortcut().toString() == "Shift+P"
    orange_texts = [_label(a) for a in win.playback_menu.actions() if a.property("orange")]
    assert orange_texts == [
        "Adjust Playback Range...",
        "Export Fast Buffer Compression File...",
        "Import Reference Camera Footage...",
        "Reset Playback Range...",
    ]
    subs = {a.text(): a.menu() for a in win.playback_menu.actions() if a.menu() is not None}
    assert _menu_rows(subs["Playback Mode"]) == ["Play Once", "Loop", "Swing"]
    assert _menu_rows(subs["Playback Speed"]) == ["12.5 %", "25 %", "50 %", "100 %", "Fullspeed"]
    assert _menu_rows(subs["Playback Size"]) == ["Full size", "Half size", "Quarter size"]
    assert win.playback_bar.a_loop.isChecked()
    assert win.playback.speed == 1.0 and win.playback.realtime

    try:
        fullspeed = next(a for a in subs["Playback Speed"].actions() if a.text() == "Fullspeed")
        half = next(a for a in subs["Playback Speed"].actions() if a.text() == "50 %")
        fullspeed.trigger()
        assert win.playback.speed == 0.0 and not win.playback.realtime
        half.trigger()
        assert win.playback.speed == 0.5 and win.playback.realtime
        win.playback_bar.a_once.trigger()
        assert not win.playback.loop and not win.playback.swing
    finally:
        next(a for a in subs["Playback Speed"].actions() if a.text() == "100 %").trigger()
        win.playback_bar.a_loop.trigger()


# ---------------------------------------------------------------------- MAIN-6

def test_main6_python_menu_order_and_camera_actions(win):
    rows = _menu_rows(win.tools_menu)
    assert rows == [
        "Run Python Script...",
        "Rescan Python Directories",
        "---",
        "Open Python Console...",
        "---",
        "Display Camera Differences...",
        "Python Command Help...",
        "Python GUI Editor...",
        "Python Script Editor...",
        "Script DB Installer...",
        "Select Next Point",
        "Select Previous Point",
        "Set Next Camera",
        "Set Next Enabled Camera",
        "Set Next Sequence Camera",
        "---",
        "Custom &Tools",
        "Installed Scripts",
    ]
    assert win.reg["track.next_point"].shortcut().toString() == "Down"
    assert win.reg["track.prev_point"].shortcut().toString() == "Up"
    assert win.reg["camera.next"].shortcut().toString() == "="
    assert win.reg["camera.next_sequence"].shortcut().toString() == "Return"
    assert win.reg["python.rescan"].shortcut().toString() == "Shift+S"
    assert not win.reg["python.camera_diff"].isEnabled()
    assert not win.reg["python.gui_editor"].isEnabled()
    assert win.reg.conflicts() == {}

    # Functional test for Set Next Enabled Camera & Set Next Sequence Camera
    s = win.session
    c_seq1 = s.add_camera("Seq1", kind="sequence", enabled=True)
    c_ref = s.add_camera("Ref1", kind="reference", enabled=False)
    c_seq2 = s.add_camera("Seq2", kind="sequence", enabled=True)
    try:
        win.set_active_camera(c_seq1.id)
        win.reg["camera.next_enabled"].trigger()
        assert win.camera_id == c_seq2.id
        win.reg["camera.next_enabled"].trigger()
        assert win.camera_id == c_seq1.id

        win.set_active_camera(c_ref.id)
        win.reg["camera.next_sequence"].trigger()
        assert win.camera_id == c_seq1.id
        win.reg["camera.next_sequence"].trigger()
        assert win.camera_id == c_seq2.id
    finally:
        for _ in range(3):
            if s.undo_stack.can_undo:
                s.undo_stack.undo()
        s.undo_stack.set_clean()
        QApplication.processEvents()


# ---------------------------------------------------------------------- MAIN-7

def test_main7_adjustment_menu_no_duplicates(win):
    rows = _menu_rows(win.adjust_menu)
    assert rows == [
        "Adjust 2DLUT Samples...",
        "Adjust Camera Path...",
        "Adjust Curve Vertices...",
        "Adjust Distance Constraint...",
        "Adjust Focus Curve Scale & Offset...",
        "Adjust I/O Curve Scale & Offset...",
        "Adjust Multiple Survey Points...",
        "Adjust Near Nodal Camera Move...",
        "Adjust Piggyback Cameras Constraint...",
        "Adjust Plane Constraint...",
        "Adjust Secondary Stereo Zoom Offset...",
        "Adjust Zoom Curve Scale & Offset...",
        "---",
        "Parameter &adjustment...",
    ]
    assert "&&" in win.adjust_menu.actions()[4].text()


# ---------------------------------------------------------------------- MAIN-8

def test_main8_maya_bridge_menu_push_scene(win, tmp_path):
    bars = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert bars[-2:] == ["Adjustment", "Maya Bridge"]
    assert win.maya_bridge_menu.menuAction().property("orange") is True
    assert _menu_rows(win.maya_bridge_menu) == ["Push Scene to Maya Now"]
    act = win.reg["maya.push_scene"]
    assert act.property("orange") is True

    proj_file = tmp_path / "shot.rjt"
    old_path = win.session.path
    cam = win.session.add_camera("MayaCam")
    win.session.path = proj_file
    try:
        win.reg["maya.push_scene"].trigger()
        ma_file = tmp_path / "shot.ma"
        assert ma_file.is_file()
        assert "MayaCam" in ma_file.read_text(encoding="utf-8")
        assert str(ma_file) in win.statusBar().currentMessage()
    finally:
        win.session.path = old_path
        while win.session.undo_stack.can_undo:
            win.session.undo_stack.undo()
        win.session.undo_stack.set_clean()
        QApplication.processEvents()


# ----------------------------------------------------------------------- VER-1

def test_ver1_orange_entries_show_versions_and_keep_shortcuts(win):
    from rexjaw.ui.menu_look import shortcut_text

    # 3DE version right-aligned via \t on orange entries matching script_versions.json
    ed_act = win.reg["pipeline.script_editor"]
    assert ed_act.text() == "Python Script Editor...\tv1.4"
    assert ed_act.shortcut().toString() == "F9"
    assert shortcut_text(ed_act) == "v1.4  (F9)"

    adj_act = _find(win.adjust_menu, "Adjust Curve Vertices...")
    assert adj_act.text() == "Adjust Curve Vertices...\tv1.4"
    assert shortcut_text(adj_act) == "v1.4"

    # Unmatched orange entry keeps plain text with no version
    maya_act = win.reg["maya.push_scene"]
    assert maya_act.text() == "Push Scene to Maya Now"
    assert "\t" not in maya_act.text()

    # Right-click browser menu + proxy refresh keep versions
    cam = win.session.add_camera("VerCam")
    try:
        m = win.browser.context_menu_builder(cam, win.browser.tree)
        dup = _find(m, "Duplicate Camera...")
        assert dup.text() == "Duplicate Camera...\tv1.9"
        assert shortcut_text(dup) == "v1.9"
        win.adjust_menu.show()
        win.adjust_menu.repaint()
        win.adjust_menu.hide()
    finally:
        while win.session.undo_stack.can_undo:
            win.session.undo_stack.undo()
        win.session.undo_stack.set_clean()
        QApplication.processEvents()


# ------------------------------------------------------------------------ SC-1

def test_sc1_menu_shortcuts_and_no_conflicts(win):
    from rexjaw.ui.menu_look import shortcut_text

    expected = {
        "edit.delete": "Del",
        "ob.delete": "Del",
        "or.delete_models": "Del",
        "or.to_surveyed": "Alt+Q",
        "ob.to_surveyed": "Alt+Q",
        "ce.delete_cvs": "Backspace",
        "devb.delete_cvs": "Backspace",
        "ce.show_list": "L",
        "ce.sync": "S",
        "devb.sync_panes": "S",
        "play.reset_range": "Shift+P",
        "python.rescan": "Shift+S",
    }
    for aid, key in expected.items():
        assert win.reg[aid].shortcut().toString() == key, aid

    assert win.reg.conflicts() == {}
    assert win.reg.pick("s", ["curves"], []) == "ce.sync"
    assert win.reg.pick("s", ["deviation"], []) == "devb.sync_panes"
    assert win.reg.pick("s", ["image"], []) == "track.next_key.2"
    assert win.reg.pick("backspace", ["curves"], []) == "ce.delete_cvs"
    assert win.reg.pick("backspace", ["deviation"], []) == "devb.delete_cvs"
    assert win.reg.pick("alt+q", ["3d"], []) == "or.to_surveyed"
    assert win.reg.pick("alt+q", ["browser"], []) == "ob.to_surveyed"
    assert shortcut_text(win.reg["ob.to_surveyed"]) == "v1.3  (Alt+Q)"
    assert shortcut_text(win.reg["or.to_surveyed"]) == "v1.3  (Alt+Q)"


# ---------------------------------------------------------------------- ENV-2b

def test_env2b_basic_environment_layout(win):
    win.reg["env.tracking"].trigger()
    QApplication.processEvents()
    shown = {d.objectName() for d in win.docks if not d.isHidden()}
    assert shown == {"dock.browser", "dock.track_points", "dock.deviation_browser", "dock.attributes"}
    assert win.tabifiedDockWidgets(win.dock_attrs) == []
