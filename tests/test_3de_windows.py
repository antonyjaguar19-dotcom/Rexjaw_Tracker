"""3DE's other windows, entry for entry: Overview (F1), Distortion Grid (F3),
Lineup (F5), 3D Orientation (F6), Curve Editor, Timeline Editor and Object
Browser. Their header menus and edge buttons are the ones 3DEqualizer4 has,
entries RexJaw cannot do yet are greyed with "Not in RexJaw yet", and what
the entries do."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QToolButton  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import orient  # noqa: E402
from test_manual_tracking_window import entries  # noqa: E402
from test_solve_few_points import make  # noqa: E402

NOT_YET = "Not in RexJaw yet"


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    from rexjaw.ui import theme
    from rexjaw.ui.main_window import MainWindow

    theme.apply(app, "studio")
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1500, 950)
    s, cam, _ = make(8, n_frames=30)
    w.session.adopt(s.project, dirty=False)
    w.set_active_camera(cam.id)
    w.show()
    app.processEvents()
    w.cam = cam
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    theme.apply(app, "plain")


def env(w, name):
    w.reg[f"env.{name}"].trigger()
    QApplication.processEvents()
    return w.view_area.panes[0]


def menu_of(pane, title):
    return next(a.menu() for a in pane.menus.actions() if a.text() == title)


def cols(w):
    return {c.side: [b.text() for b in c.findChildren(QToolButton) if b.isVisibleTo(c)] for c in w.edges.cols}


def greyed_say_so(win_obj, reg):
    for aid in win_obj.pending:
        assert not reg[aid].isEnabled() and reg[aid].toolTip() == NOT_YET, aid


# ----------------------------------------------------------------- F1 Overview

def test_overview_is_a_plate_window(win):
    pane = env(win, "overview")
    assert pane.title.text() == "Overview"
    assert [a.text() for a in pane.menus.actions()] == ["View", "Options", "Config", "Render"]
    assert not win.control_bar.isVisible()
    render = entries(menu_of(pane, "Render"))
    assert "Save out Rendered Frames..." in render or any("Rendered Frames" in e for e in render)
    greyed_say_so(win.manual_tracking.windows["Overview"], win.reg)


# ------------------------------------------------------------ F3 Distortion Grid

DG_EDIT = ["Reset Distortion Grid", "Add Points > Lefthand Column", "Add Points > Righthand Column",
           "Add Points > Top Row", "Add Points > Bottom Row", "Delete Points > Lefthand Column",
           "Set Matrix Point Status to > Released", "Set Matrix Point Status to > Manually Snapped",
           "Set Matrix Point Status to > Automatically Snapped", "Enable Matrix Points", "Disable Matrix Points",
           "Reset Matrix", "Convert stMap Image File to Matrix...", "Display Distortion Values...",
           "Distortion 2D Lookup Table Tool...", "Smart Reset Matrix...", "Transform Matrix Points..."]


def test_distortion_grid_window(win):
    pane = env(win, "lens")
    assert pane.title.text() == "Distortion Grid"
    assert [a.text() for a in pane.menus.actions()] == ["Edit", "View", "Options", "Calc", "Config"]
    have = entries(menu_of(pane, "Edit"))
    assert not [x for x in DG_EDIT if x not in have]
    assert entries(menu_of(pane, "View"))[:6] == ["Show FOV", "Show Distortion Grid", "Show Matrix",
                                                  "Show Disabled Matrix Points", "Undistort Footage",
                                                  "Remove Rolling Shutter"]
    assert entries(menu_of(pane, "Options")) == ["Auto Snap", "Automatically Snap on Release",
                                                 "Automatically Snap Added Points", "Enable Image Controls"]
    assert entries(menu_of(pane, "Calc"))[:2] == ["Calc Distortion/Camera Geometry...",
                                                  "Calc Lens Distortion Overscan Bounding Box"]
    c = cols(win)
    assert c["left"] == ["Smart Reset", "Image Warp", "Animate Distortion", "2D Lookup Table", "Enable Points",
                         "Disable Points"]
    assert c["right"] == ["Undistort", "Full Frame"] and c["bottom-center"] == ["Reset Matrix", "Snap", "Auto Snap"]
    dw = win.distortion_window
    greyed_say_so(dw, win.reg)
    assert win.reg["dg.calc"].isEnabled() and win.reg["dg.snap"].isEnabled()
    win.reg["dg.show_matrix"].trigger()
    assert dw.panel.show_matrix is False


def test_distortion_snap_and_reset_matrix(win, monkeypatch):
    dw = win.distortion_window
    called = []
    monkeypatch.setattr(dw.panel, "find_chart", lambda: called.append(1) or 1)
    assert dw.snap() == 1 and called                     # no grid yet: it looks for the chart
    dw.reset_matrix()
    assert dw.panel.frames() == [int(win.playback.frame)] and not dw.panel.detections    # a grid, nothing placed


# ---------------------------------------------------------------------- F5 Lineup

LU_LEFT = ["Trans Poses", "Toggle Survey", "Push Points", "ObjectPG Z", "Edit Tracks", "Point Defaults",
           "Store Pose", "Recall Pose", "Remove Pose", "Center Models", "Match Frame", "Extract Vertex",
           "Extract Line", "Extract Polygon"]
LU_RIGHT = ["Don't Center", "Center 2D", "Center 3D", "No 3D Points", "3D Points", "3D Distortion", "3D Models",
            "Geo", "Motion Blur", "Undistort", "Full Frame"]


def test_lineup_window(win):
    pane = env(win, "lineup")
    assert pane.title.text() == "Lineup"
    assert [a.text() for a in pane.menus.actions()] == ["Edit", "View", "Options", "Config", "Calc"]
    edit = entries(menu_of(pane, "Edit"))
    for x in ("Reset Camera", "Center Camera On 3D Models", "Match Current Frame", "Remove All Stored 3D Poses"):
        assert x in edit, x
    c = cols(win)
    assert c["left"] == LU_LEFT and c["right"] == LU_RIGHT
    assert not win.control_bar.isVisible()
    greyed_say_so(win.lineup_window, win.reg)


def test_lineup_reset_camera_keys_identity(win):
    env(win, "lineup")
    f = int(win.playback.frame)
    win.reg["lu.reset_camera"].trigger()
    from rexjaw.core.solve import transforms as T

    M = T.camera_to_world(win.session.project.find(win.cam.id), f)
    assert np.allclose(M, np.eye(4), atol=1e-6)


def test_lineup_center_models_frames_them(win):
    env(win, "lineup")
    lw = win.lineup_window
    if "view3d.add_cube" not in win.reg.actions or lw.ctx is None:
        pytest.skip("no 3D geometry tools")
    win.reg["view3d.add_cube"].trigger()
    QApplication.processEvents()
    if not win.session.project.meshes:
        pytest.skip("cube was not added")
    f = int(win.playback.frame)
    from rexjaw.core.solve import transforms as T

    before = T.camera_to_world(win.session.project.find(win.cam.id), f)
    lw.center_models()
    after = T.camera_to_world(win.session.project.find(win.cam.id), f)
    assert np.allclose(before[:3, :3], after[:3, :3], atol=1e-6)      # direction kept
    assert not np.allclose(before[:3, 3], after[:3, 3])                # moved to frame the models


# ------------------------------------------------------------- F6 3D Orientation

def test_orientation_window(win):
    pane = env(win, "orientation")
    assert pane.title.text() == "3D Orientation"
    assert [a.text() for a in pane.menus.actions()] == ["Edit", "3D Models", "Geo", "Constraints", "View",
                                                        "Options", "Config"]
    c = cols(win)
    assert c["left"] == ["Toggle Survey", "Subdivide", "Push Points", "ObjectPG Z", "Remove Poly",
                         "Extract Vertex", "Extract Line", "Extract Polygon", "Translate", "Rotate", "Scale",
                         "Local"]
    assert c["right"] == ["Origin", "Center", "Front", "Side", "Top", "Persp", "Projections"]
    greyed_say_so(win.orientation_window, win.reg)


def test_orientation_manipulator_toggles_and_size(win):
    env(win, "orientation")
    ow = win.orientation_window
    ow.set_manip("translate")
    assert ow.o.manip == "translate"
    ow.set_manip("translate")                    # the button that is on: off again
    assert ow.o.manip == "none"
    ow.manip_size(2.0)
    assert ow.o.manip_size == pytest.approx(2.0)
    ow.manip_size(0.0)
    assert ow.o.manip_size == 1.0


def test_orientation_move_and_align_planes(win, monkeypatch):
    env(win, "orientation")
    ow = win.orientation_window
    done = []
    monkeypatch.setattr(ow, "_run", lambda S, label: done.append((S, label)))
    monkeypatch.setattr(ow, "_world_points", lambda n, what: np.array([[1.0, 2.0, 3.0]] * n)
                        if n == 1 else np.array([[0, 1, 0], [1, 1, 0], [0, 1, 1.0]]))
    ow.move_onto_plane("xz")
    S, label = done[-1]
    assert "XZ" in label
    assert (S @ np.array([1.0, 2.0, 3.0, 1.0]))[1] == pytest.approx(0.0)
    ow.align_plane("xz")
    assert "XZ" in done[-1][1]


def test_orient_plane_maths():
    S = orient.onto_plane((4.0, -2.0, 7.0), "xy")
    assert (S @ np.array([4.0, -2.0, 7.0, 1.0]))[2] == pytest.approx(0.0)
    pts = np.array([[0, 0, 0], [1, 0.0, 0], [0, 1.0, 0], [1, 1.0, 0]])       # lie in XY
    S = orient.align_plane(pts, "xz")
    out = (S[:3, :3] @ pts.T).T + S[:3, 3]
    assert np.allclose(out[:, 1], out[0, 1], atol=1e-6)                     # now flat in XZ


def test_orientation_convert_to_surveyed(win, monkeypatch):
    env(win, "orientation")
    ow = win.orientation_window
    p = next(q for q in win.session.project.points() if q.solved) if any(
        q.solved for q in win.session.project.points()) else None
    if p is None:
        p = next(iter(win.session.project.points()))
        p.solved = True
    monkeypatch.setattr(ow, "_selected_points", lambda: [p])
    ow.convert_to_surveyed()
    q = win.session.project.find(p.id)
    assert q.survey == "exact" and np.allclose(q.survey_pos, q.pos)


# ------------------------------------------------- Curve Editor / Timeline / Browser

def pane_menus(win, dock_name):
    d = next(x for x in win.docks if x.objectName() == dock_name)
    bar = d.pane_menu
    return d, {a.text(): entries(a.menu()) for a in bar.actions()}


def test_curve_editor_menus(win):
    d, m = pane_menus(win, "dock.graph_editor")
    assert list(m) == ["Edit", "View", "Options", "Calc", "Config"]
    assert entries(d.title_menu) == ["Reset View"]
    for x in ("Undo", "Redo", "Select All CVs", "Deselect All CVs", "Delete CVs", "Set CVs to > Smooth",
              "Set CVs to > Broken", "Set CVs to > Linear", "Flatten Tangents", "Smooth Tangents",
              "Fix CVs Vertically", "Unfix CVs Vertically", "Filter Curves...", "Transform Curves..."):
        assert x in m["Edit"], x
    for x in ("Show Curve List", "3D Rot/Pos Curves > Show Raw Curves", "View All > Frame All CVs"):
        assert x in m["View"], x
    assert m["Options"] == ["Synchronize With Other Panes"]
    for x in ("3D Rot/Pos Curves > Make Rotation Curves Consistent", "Zoom Curve > Calculate Zoom Curve...",
              "Focus Curve > Calculate Custom Focus Curve...",
              "Interocular Distance Curve > Calculate Interocular Distance Curve..."):
        assert x in m["Calc"], x
    greyed_say_so(win.panel_windows, win.reg)


def test_curve_editor_studio_look_and_tool_dialogs(win):
    g = win.panel_windows.graph
    assert not g.top_bar.isVisibleTo(g) and not g.filter_bar.isVisibleTo(g)
    win.reg["ce.transform"].trigger()
    QApplication.processEvents()
    dlg = g._dialogs["maths"]
    assert dlg.isVisible() and g.maths_bar.parent() is dlg
    dlg.reject()
    QApplication.processEvents()
    assert g.maths_bar.parent() is g                     # back in the panel, hidden again
    win.reg["ce.show_list"].trigger()
    assert not g.tree.isVisibleTo(g)


def test_timeline_menus(win):
    d, m = pane_menus(win, "dock.timeline")
    assert list(m) == ["Edit", "Options", "Config"]
    assert entries(d.title_menu) == ["Reset View", "Hide Selected Points", "Show Selected Points",
                                     "Show All Points", "Show Red Frame Markings"]
    assert m["Edit"][:10] == ["Undo Curve Editing", "Redo Curve Editing", "Delete Selected Curves Entirely",
                              "Merge Curves", "Split Curves", "Spline Curve Segments", "Delete Curve Segments",
                              "Set Curve Segments To Tracked", "Remove Keyframes", "Toggle Endframes"]
    assert m["Options"] == ["Auto Center"]


def test_object_browser_menus_and_show_filters(win):
    d, m = pane_menus(win, "dock.browser")
    assert list(m) == ["Edit", "View", "Config"]
    assert entries(d.title_menu) == ["Show All", "Show Points of Current Pointgroup Only", "Show Cameras Only",
                                     "Show Point Groups Only", "Show Lens Objects Only"]
    assert m["Edit"][:5] == ["Add Sequence Camera...", "Add Reference Camera...", "Add Point Group...",
                             "Add Lens...", "Delete..."]
    assert "Configure Point Infos > Show Calculation Mode" in m["View"]
    b = win.browser
    p = win.session.project

    def shown(kind):
        out = []
        for it in b._iter_items():
            node = b._node(it)
            if node is not None and node.KIND == kind and not it.isHidden():
                out.append(node.id)
        return out

    win.reg["ob.show.cameras"].trigger()
    assert shown("camera") and not shown("lens") and not shown("group")
    win.reg["ob.show.lenses"].trigger()
    assert len(shown("lens")) == len(p.lenses) and not shown("camera")
    win.reg["ob.show.groups"].trigger()
    assert len(shown("group")) == len(p.groups) and not shown("point")
    win.reg["ob.show.all"].trigger()
    assert len(shown("camera")) == len(p.cameras) and len(shown("point")) == len(list(p.points()))


# ------------------------------------------------------------------ F4 Autotracking

def test_autotracking_window(win):
    pane = env(win, "autotracking")
    assert win.environment == "Autotracking"
    assert pane.title.text() == "Autotracking"
    assert [a.text() for a in pane.menus.actions()] == ["Edit", "View", "Options", "Config"]
    edit = entries(menu_of(pane, "Edit"))
    assert edit[:10] == ["Add New Spline Mask", "Delete Spline Masks", "Join Spline Masks", "Split Spline Masks",
                         "Remove Keyframe", "Synchronize Keyframes", "Toggle Visibility State", "Select All CVs",
                         "Delete CVs", "Toggle CV Linear/Spline State"]
    view = entries(menu_of(pane, "View"))
    for x in ("Show FOV", "Show Tracking Curves", "Show Tracking Areas > Selected", "Show Autotracking Mask",
              "Show 3D Points > With Distortion", "Show Points > Of Current Pointgroup"):
        assert x in view, x
    c = cols(win)
    assert c["left"] == ["Lock Curve", "Hide", "Duplicate Masks", "Add Mask", "Delete Masks", "Join Masks",
                         "Split Masks", "Select All CVs", "Delete CVs"]
    assert c["right"] == ["No 3D Points", "3D Points", "3D Distortion", "Full Frame"]
    assert c["bottom-center"] == ["Auto..."]
    aw = win.autotracking_window
    greyed_say_so(aw, win.reg)
    assert not aw.pending                                 # every entry works
    assert win.manual_tracking.active is aw and win.reg["mt.controls.autotracking"].isEnabled()
    win.reg["at.p3d.distorted"].trigger()
    assert aw.o.points3d == "distorted" and win.manual_tracking.opts is aw.o
    win.reg["at.areas.none"].trigger()
    assert aw.o.tracking_boxes is False


# ------------------------------------------------------------- Attribute Editor

AE_SECTIONS = {
    "project": ["Calculation Settings", "3D Rendering Settings"],
    "camera": ["Camera", "Live Action Footage", "8 Bit Color Conversion", "Long-Lat Conversion", "Lens",
               "Distortion Grid", "Camera Constraints", "Autotracking Settings", "Autotracking Masks",
               "Synchronization", "Stereoscopic", "Rolling Shutter Compensation", "Image Controls"],
    "group": ["Point Group", "Postfilter", "Invert Point Cloud", "Motion Capturing"],
    "point": ["Point", "2D Tracking", "3D Calculation"],
    "lens": ["Lens", "Focal Length", "Angle of View", "Pixel Aspect", "Custom Parameters", "Lens Distortion"],
}


def ae_rows(ed):
    from PySide6.QtWidgets import QFormLayout, QLabel, QPushButton

    out, sec = {}, None
    lay = ed.body_layout
    for i in range(lay.count()):
        wd = lay.itemAt(i).widget()
        if wd is None:
            continue
        if wd.objectName() == "sectionHead":
            sec = wd.text()
            out.setdefault(sec, [])
            continue
        fl = wd.layout()
        if isinstance(fl, QFormLayout):
            for r in range(fl.rowCount()):
                it = fl.itemAt(r, QFormLayout.LabelRole)
                lab = it.widget() if it else None
                fit = fl.itemAt(r, QFormLayout.FieldRole)
                fw = fit.widget() if fit else None
                if isinstance(lab, QLabel) and not lab.text() and isinstance(fw, QPushButton) and fw.isCheckable():
                    lab = fw                         # 3DE's toggle button row ("Camera Enabled")
                if isinstance(lab, (QLabel, QPushButton)):
                    out[sec].append((lab.text(), lab.isEnabled(), lab.toolTip()))
    return out


@pytest.mark.parametrize("kind", list(AE_SECTIONS))
def test_attribute_editor_tab_as_3de(win, kind):
    ed = win.attrs
    ed.show_kind(kind)
    rows = ae_rows(ed)
    assert list(rows)[:len(AE_SECTIONS[kind])] == AE_SECTIONS[kind]
    # every 3DE row works; pick buttons stay greyed until their switch is on, as in 3DE
    picks = ("Near Point...", "Far Point...", "Point #1...", "Point #2...", "Point #3...")
    greyed = [r for sec in AE_SECTIONS[kind] for r in rows[sec] if not r[1] and r[0] not in picks]
    assert not greyed


def test_attribute_editor_rows_edit_rexjaw_values(win):
    ed = win.attrs
    ed.show_kind("camera")
    rows = ae_rows(ed)
    cam = [lab for lab, on, _t in rows["Camera"] if on]
    assert cam[:3] == ["Camera Enabled", "Identifier", "Camera Type"]
    foot = {lab: on for lab, on, _t in rows["Live Action Footage"]}
    assert foot["Browse..."] and foot["Start"] and foot["Pattern"]      # Start / End / Step: one row
    assert "End" not in foot and "last_frame" in ed.fields and "frame_step" in ed.fields
    assert ("Timeshift", True) in [(lab, on) for lab, on, _t in rows["Synchronization"]]
    fps = ed.fields["fps"].signals[0]
    assert fps.suffix() == "" and fps.decimals() == 2                    # 3DE: "24.00", no unit
    fps.setValue(30.0)
    fps.editingFinished.emit()
    assert win.session.project.find(win.cam.id).fps == pytest.approx(30.0)
    ed.show_kind("lens")
    fb = ed.fields["~fb_w"].signals[0]
    fb.setValue(24.0)
    fb.editingFinished.emit()
    assert win.session.project.find(win.cam.id).filmback[0] == pytest.approx(24.0)


# ------------------------------------------------------------------ Preferences

def test_preferences_as_3de(monkeypatch):
    from PySide6.QtWidgets import QLabel, QPushButton

    from rexjaw.ui.dialogs import PreferencesDialog

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(Prefs, "save", lambda self: None)
    p = Prefs()
    d = PreferencesDialog(p)
    assert [s.head.text() for s in d.sections] == ["File Paths", "Look And Feel", "Defaults", "Image Cache",
                                                    "Network Calculation", "System"]

    def labels(sec):
        out = []
        for r in range(sec.form.rowCount()):
            from PySide6.QtWidgets import QFormLayout

            it = sec.form.itemAt(r, QFormLayout.LabelRole)
            w = it.widget() if it else None
            if isinstance(w, QLabel):
                out.append(w.text())
            elif w is not None:
                out += [b.text() for b in w.findChildren(QPushButton)]
        return out

    look = labels(d.sections[1])
    assert look[:11] == ["Transparency", "Brightness", "Widget Size", "Display Area Background",
                         "Always Collapse Menus", "Autom. Close Progress Window", "Autom. Save Window Layout",
                         "Show Latest Python Scripts Only", "Switch Attribute Tab Instantly",
                         "Invert Mousewheel, Zooming Only", "Use Legacy OpenGL Image Rendering"]
    assert labels(d.sections[2])[:5] == ["Default Filmback", "Default FPS", "Default Gamma", "Default Softclip",
                                         "Default First Frame"]
    assert labels(d.sections[3])[:6] == ["Image Cache Size", "Image Cache Compression",
                                         "Don't Load Compressed Data into Memory", "Compression Quality",
                                         "Store Compression File", "Browse..."]
    assert labels(d.sections[5])[:4] == ["Anaglyph Correction", "Autom. Determine # CPUs", "Autom. Determine Ram",
                                         "Save Backups of Current Project"]
    d.invert_wheel.setChecked(True)                    # applied at once, as in 3DE
    assert p.wheel_invert is True


# ------------------------------------------------------------------ main menus

def test_main_menus_as_3de(win):
    logo = [e for e in entries(win.file_menu) if not e.startswith("Open Recent >")]   # filled when shown
    assert logo[:5] == ["New Project", "Open Project...", "Open Recent", "Save Project...", "Save Project As..."]
    for x in ("Export Project > Maya...", "Export Project > Nuke...", "Export Project > USD...",
              "File > Import > Import Lens...", "File > Export > Export Lens...", "3DE Ascii > Import...",
              "About...", "Exit"):
        assert x in logo, x
    assert logo.index("Exit") < logo.index("Import Footage...")          # RexJaw's own at the bottom
    calc = entries(win.solve_menu)
    assert calc[:5] == ["Calc All From Scratch...", "Finetune All Objects...", "Filter All Curves...",
                        "Find Badly Tracked Points...", "Frame Range Calculation"]
    assert "Triangulate Points" in calc and calc.index("Triangulate Points") < calc.index("Cancel Calc")
    adj = entries(win.adjust_menu)
    assert adj[0] == "Adjust 2DLUT Samples..." and "Adjust Zoom Curve Scale & Offset..." in adj
    greyed_say_so(win.main_menus, win.reg)
    maya = next(a for a in win.file_menu.actions() if a.text() == "Export Project").menu()
    act = next(a for a in maya.actions() if a.text().startswith("Maya..."))
    assert act.isEnabled() and act.property("orange")


def test_python_console_as_3de(win):
    """3DE's Python Console: output, a ">>>" line with Clear at its right; RexJaw's
    code pane with Run / Open... / Save... below it, folded away with the 3DE look."""
    from PySide6.QtWidgets import QHBoxLayout

    ed = win.extensions["pipeline_script"]["editor"]
    row = next(l for l in ed.findChildren(QHBoxLayout) if l.indexOf(ed.prompt) >= 0)
    assert row.indexOf(ed.clear_button) > row.indexOf(ed.prompt)          # Clear right of the ">>>" line
    assert ed.split.sizes()[1] == 0                      # studio: code pane folded
    ed.prompt.setText("print(6 * 7)")
    ed.run_line()
    assert "42" in ed.output.toPlainText()
    ed.clear_button.click()
    assert ed.output.toPlainText() == ""
