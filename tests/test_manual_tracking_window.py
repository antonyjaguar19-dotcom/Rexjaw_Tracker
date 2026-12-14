"""3DE's Manual Tracking window (F2) and Deviation Browser, entry for entry:
the menus and buttons 3DEqualizer4 has (its help, its bundled scripts' menu
paths and the Basic environment), nothing from other windows, and what each
entry does."""
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.track import data as D  # noqa: E402
from test_solve_few_points import make  # noqa: E402

# 3DE's Manual Tracking window (onlinehelp4 + the menu paths of sys_data/py_scripts)
MT_TITLE = ["Overview Controls", "Manual Tracking Controls", "Distortion Grid Controls", "Autotracking Controls",
            "Lineup Controls", "3D Orientation Controls"]
MT_MENUS = ["Edit", "View", "Options", "Config", "Tracking"]
MT_ITEMS = {
    "Edit": ["Undo Point Editing", "Redo Point Editing", "Delete Curve > Entirely", "Delete Curve > Until End",
             "Delete Curve > From Beginning", "Set Curve > Obsolete", "Set Curve > Tracked", "Merge Points",
             "Swap Curves", "Remove Keyframe", "Synchronize Tracking Areas", "Set Default Tracking Area Size",
             "Reset FOV", "Apply/Remove Lens Distortion", "Define Point Defaults...",
             "Display Distortion Values...", "Edit 2D Tracks Tool...", "Image Controls Animation Tool...",
             "Lock 2D Curve > Toggle Lock Selected Points Only", "Lock 2D Curve > Unlock All Points...",
             "Deform Track > Deform Track", "Insert Track > Insert Track", "Nudge Tool > Nudge Tool Settings...",
             "Push Points Tool...", "Reel in Points...", "Reel in Points Current Frame", "Reverse Reel in Points...",
             "Reverse Tracking Curves", "Set FOV...", "Set FOV Crop Mask...", "Transform 2D Tracks..."],
    "View": ["Show FOV", "Show FOV Crop Mask", "Show Tracking Curves > None", "Show Tracking Curves > +/- 10 Frames",
             "Show Tracking Curves > All Frames", "Show Motion Vectors", "Show Rolling Shutter/Time Shift",
             "Show Invalid Points", "Show Point Infos > All", "Show Point Infos > Selected", "Show Point Infos > None",
             "Configure Point Infos > Show Tracking Deviation", "Configure Point Infos > Show Point Names",
             "Configure Point Infos > Show Keyframe Status", "Configure Point Infos > Show Survey Mode",
             "Configure Point Infos > Show Weight", "Visualize Tracking Process", "Show 3D Points > Not At All",
             "Show 3D Points > Without Distortion", "Show 3D Points > With Distortion",
             "Show 3D Points Perspectively", "Show Tracked 3D Points Only", "Show Tracking Boxes",
             "Show Points > Of All Pointgroups", "Show Points > Of Current Pointgroup",
             "Show Points > Selected Points Only", "Show Images While Dragging", "Overlay Grid > Show Grid",
             "Overlay Grid > Show Circle", "Overlay Grid > Snap Grid to Point", "Overlay Grid > Rotate Grid To Aim Point",
             "Overlay Grid > Set Aim Point", "Overlay Grid > Reset Grid", "Overlay Grid > Scale Grid Up",
             "Overlay Grid > Scale Grid Down", "Overlay Grid > Rotate Grid CW", "Overlay Grid > Rotate Grid CCW",
             "Overlay Grid > Shear Grid CW", "Overlay Grid > Shear Grid CCW", "Overlay Grid > Grid Color > Cyan",
             "Hide Selected Points", "Toggle Hide Selected Points", "Unhide All Points", "Unhide Selected Points"],
    "Options": ["Auto Center > Off", "Auto Center > 2D Tracking Point", "Auto Center > 3D Point",
                "Force Center 3D if 2D Invisible", "Gauge Markers Automatically", "Track Points > All Obsolete Ones",
                "Track Points > Only Selected Ones", "Extrapolate Tracking Position > Using Current Point Only",
                "Extrapolate Tracking Position > Using Neighboring Points", "Enable Image Controls",
                "Apply ICtrls to Tracking Boxes Only"],
    "Config": ["Add Horizontal Pane", "Add Vertical Pane"],
    "Tracking": ["Align Point To Explicit Frame...", "Align Point To Previous/Next Keyframe",
                 "Align Point To Reference Pattern...", "Display Marker Size...", "Match Point To Other Stereo Camera",
                 "Track Homologous Stereo Points..."],
}
MT_LEFT = ["Deform Track", "Lock Curve", "Hide", "Anim Img Ctrls", "Edit Tracks", "Point Defaults", "Align to Key"]
MT_RIGHT = ["Reset", "Pick +", "Pick -", "Don't Center", "Center 2D", "Center 3D", "Center Box", "No 3D Points",
            "3D Points", "3D Distortion", "Full Frame"]
MT_BOTTOM = ["End Point", "Remove Key", "Gauge Marker", "◀", "Track", "▶", "Fast"]


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    from rexjaw.ui import theme
    from rexjaw.ui.main_window import MainWindow

    theme.apply(app, "studio")
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1500, 950)
    s, cam, _ = make(8, n_frames=40)
    w.session.adopt(s.project, dirty=False)
    w.set_active_camera(cam.id)
    w.show()
    w.reg["env.tracking"].trigger()
    app.processEvents()
    w.cam = cam
    w.mt = w.manual_tracking
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    theme.apply(app, "plain")


def entries(menu, path=()):
    out = []
    for a in menu.actions():
        if a.isSeparator():
            continue
        t = re.sub(r"&(&?)", r"\1", a.text().split("\t")[0])     # "&&" is a written "&"
        if a.menu() is not None:
            out.append(" > ".join(path + (t,)))
            out += entries(a.menu(), path + (t,))
        else:
            out.append(" > ".join(path + (t,)))
    return out


def pts(win, n=None):
    p = list(win.session.project.points())
    return p if n is None else p[:n]


# ------------------------------------------------------------------ the window

def test_header_has_exactly_3de_menus(win):
    pane = win.view_area.panes[0]
    assert pane.title.text() == "Manual Tracking"
    assert [a.text() for a in pane.menus.actions()] == MT_MENUS
    assert entries(win.mt.title_menu) == MT_TITLE
    assert pane.title.is_menu                     # clicking the name opens it, as in 3DE
    for m in pane.menus.actions():
        have = entries(m.menu())
        missing = [x for x in MT_ITEMS[m.text()] if x not in have]
        assert not missing, (m.text(), missing)
    assert win.reg["mt.controls.manual_tracking"].isChecked()


def test_nothing_from_other_windows(win):
    """F2 shows tracking only: no 3D view, lineup, lens or curve editor entries."""
    foreign = ("view3d.", "lineup.", "lens.", "curves.", "model.", "solve.", "config.views_")
    for m in win.view_area.panes[0].menus.actions():
        stack = [m.menu()]
        while stack:
            for a in stack.pop().actions():
                if a.menu() is not None:
                    stack.append(a.menu())
                assert not a.objectName().startswith(foreign), a.objectName()
    texts = set(entries(win.view_area.panes[0].menus.actions()[1].menu()))
    assert not {"Viewport", "Views", "Geometry over plate", "Curves"} & {t.split(" > ")[0] for t in texts}


def test_buttons_as_3de_and_no_button_row(win):
    from PySide6.QtWidgets import QToolButton

    assert not win.control_bar.isVisible()            # 3DE has no row of buttons under the view
    cols = {c.side: [b.text() for b in c.findChildren(QToolButton)] for c in win.edges.cols}
    assert cols["left"] == MT_LEFT and cols["right"] == MT_RIGHT
    assert cols["bottom-left"] + cols["bottom-center"] == MT_BOTTOM
    left = next(c for c in win.edges.cols if c.side == "left")
    row = next(c for c in win.edges.cols if c.side == "bottom-left")
    assert left.geometry().bottom() < row.geometry().top()     # the column stands on the row
    # the greyed ones are those RexJaw cannot do yet, and they say so
    pending = set(win.mt.pending)
    assert "mt.track" not in pending and "mt.gauge" not in pending and "mt.center.box" not in pending
    assert all(not win.reg[a].isEnabled() and win.reg[a].toolTip() == "Not in RexJaw yet" for a in pending)


def test_other_environments_keep_their_own_views(win):
    win.reg["env.lineup"].trigger()
    QApplication.processEvents()
    assert win.view_area.panes[0].title.text() == "Lineup"
    assert "Calc" in [a.text() for a in win.view_area.panes[0].menus.actions()]
    assert win.reg["mt.controls.lineup"].isChecked()
    win.reg["mt.controls.manual_tracking"].trigger()        # the title menu switches back (F2)
    QApplication.processEvents()
    assert win.environment == "Tracking"


# ------------------------------------------------------------------- Edit menu

def test_set_curve_obsolete_and_tracked(win):
    from rexjaw.ui.extensions.track_window import obsolete_frames

    p = pts(win, 1)[0]
    win.browser.select([p.id])
    win.reg["mt.set_obsolete"].trigger()
    assert len(obsolete_frames(win.session.project, p.id, win.cam.id)) == 40
    win.reg["mt.set_tracked"].trigger()
    assert obsolete_frames(win.session.project, p.id, win.cam.id) == set()


def test_track_all_obsolete_ones(win, monkeypatch):
    p = pts(win, 2)
    win.browser.select([p[0].id])
    win.reg["mt.set_obsolete"].trigger()
    win.browser.select([])
    called = {}
    monkeypatch.setattr(win.track, "track", lambda d, ids=None, frames=None: called.setdefault("ids", ids))
    win.reg["mt.track_points.obsolete"].trigger()
    win.playback.seek(5)
    win.reg["mt.track"].trigger()
    assert called["ids"] == [p[0].id]


def test_merge_points(win):
    a, b = pts(win, 2)
    ta = a.tracks[win.cam.id].copy()
    tb = b.tracks[win.cam.id].copy()
    win.browser.select([a.id, b.id])
    win.reg["mt.merge_points"].trigger()
    proj = win.session.project
    assert proj.try_find(a.id) is None and proj.try_find(b.id) is None
    new = proj.try_find(win.browser.selected_ids()[0])
    assert np.allclose(new.tracks[win.cam.id].xy, (ta.xy + tb.xy) / 2)
    win.session.undo()
    assert proj.try_find(a.id) is not None


def test_swap_curves(win):
    a, b = pts(win, 2)
    ta, tb = a.tracks[win.cam.id].copy(), b.tracks[win.cam.id].copy()
    win.browser.select([a.id, b.id])
    win.reg["mt.swap_curves"].trigger()
    assert a.tracks[win.cam.id] == tb and b.tracks[win.cam.id] == ta


def test_default_area_fov_lock_nudge_hide(win):
    proj = win.session.project
    a, b = pts(win, 2)
    win.browser.select([a.id])
    win.track.set_settings([a], pattern_w=31, pattern_h=29, search_w=91, search_h=81)
    win.reg["mt.default_area"].trigger()
    d = D.default_settings(proj)
    assert (d.pattern_w, d.pattern_h, d.search_w, d.search_h) == (31, 29, 91, 81)
    win.mt.set_fov((0.1, 0.9, 0.2, 0.8))
    assert win.mt.fov() == (0.1, 0.9, 0.2, 0.8)
    win.reg["mt.reset_fov"].trigger()
    assert win.mt.fov() == (0.0, 1.0, 0.0, 1.0)
    win.reg["mt.toggle_lock"].trigger()
    assert D.is_locked(a)
    win.mt.unlock_all(ask=False)
    assert not D.is_locked(a)
    win.playback.seek(10)
    x, y = a.tracks[win.cam.id].at(10)
    win.reg["mt.nudge.north_east"].trigger()
    assert np.allclose(a.tracks[win.cam.id].at(10), (x + 1, y - 1))
    win.browser.select([a.id, b.id])
    win.mt.ctl.set_hidden(True, [a])
    win.reg["mt.toggle_hide"].trigger()
    assert not D.is_hidden(proj, a.id) and D.is_hidden(proj, b.id)
    win.reg["mt.unhide_all"].trigger()
    assert not D.is_hidden(proj, b.id)


# ------------------------------------------------------------- view options

def test_view_options_and_drawing(win):
    o = win.mt.o
    win.extensions["solve_panel"]["panel"].start(wait=True)
    if getattr(win, "calc_window", None):
        win.calc_window.close()
    win.browser.select([pts(win, 1)[0].id])
    for aid in ("mt.show_fov", "mt.show_fov_mask", "mt.grid.show", "mt.grid.circle", "mt.grid.snap",
                "mt.motion_vectors", "mt.p3d.distorted", "mt.p3d_perspective", "mt.invalid_points",
                "mt.curves.long", "mt.infos.all", "mt.info.keyframe", "mt.info.weight", "mt.grid.color.cyan"):
        win.reg[aid].trigger()
    assert o.show_fov and o.grid and o.points3d == "distorted" and o.curves == "long" and o.grid_color == "cyan"
    assert win.track.trail_frames > 1000 and win.track.show_trails
    win.reg["mt.grid.up"].trigger()
    win.reg["mt.grid.rot_cw"].trigger()
    assert o.grid_lines == 5 and o.grid_rot == 2.0
    win.reg["mt.grid.reset"].trigger()
    assert o.grid_lines == 4 and o.grid_rot == 0.0
    img = QImage(400, 300, QImage.Format_ARGB32)
    p = QPainter(img)
    win.mt.draw(p, win.viewport.xf, 10)              # FOV, mask, grid, circle, 3D crosses, vectors
    win.track.overlay.draw(p, win.viewport.xf, 10)
    p.end()
    pt = pts(win, 1)[0]
    label = win.track.overlay._label(pt, win.cam.id, 10, sel=False)
    assert pt.name in label and "tracked" in label and "w " in label
    xy = win.mt.projected_xy(pt)
    assert xy is not None and np.hypot(*(np.array(xy) - pt.tracks[win.cam.id].at(win.playback.frame))) < 3.0


def test_center_modes(win):
    win.extensions["solve_panel"]["panel"].start(wait=True)
    if getattr(win, "calc_window", None):
        win.calc_window.close()
    p = pts(win, 1)[0]
    win.browser.select([p.id])
    win.reg["mt.center.2d"].trigger()
    assert win.track.center_2d and win.reg["track.center_2d"].isChecked()
    win.reg["mt.center.3d"].trigger()
    assert not win.track.center_2d and not win.reg["track.center_2d"].isChecked()
    win.playback.seek(12)
    vp = win.viewport
    want = vp.plate_to_view(np.array([win.mt.projected_xy(p)]))[0]
    assert np.allclose((vp.xf.cx, vp.xf.cy), want)
    win.reg["track.center_2d"].trigger()               # Y: Center 2D, as before
    assert win.mt.o.auto_center == "2d"


def test_full_frame_toggle(win):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    win.reg["mt.full_frame"].trigger()
    assert win.mt.o.full_frame
    ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120), Qt.NoButton,
                     Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(win.viewport, ev)
    assert not win.mt.o.full_frame and not win.reg["mt.full_frame"].isChecked()


# ------------------------------------------------------------ Deviation Browser

def test_deviation_browser_as_3de(win):
    from rexjaw.ui.environments import BY_NAME

    d = win.curves.dock_deviation
    assert "Curves" not in BY_NAME                            # no extra Deviation Browser environment
    assert [a.text() for a in d.pane_menu.actions()] == ["Edit", "Options", "Config", "Find"]
    menus = {a.text(): entries(a.menu()) for a in d.pane_menu.actions()}
    assert menus["Options"] == ["Synchronize With Other Panes", "View All"]
    assert [m for m in menus["Config"] if " > " not in m] == [
        "Push Pane Up/Left", "Push Pane Down/Right", "Move to Separate Window",
        "Add Horizontal Pane", "Add Vertical Pane",
    ]
    assert menus["Find"] == ["Point Max Deviation"]
    assert menus["Edit"][-1] == "Edit Curve Keys..."
    title = entries(d.title_menu)
    assert title[0] == "Reset View" and title[-2:] == ["Recalculate Point Deviation...", "Reset Deviation Curves..."]


def test_recalculate_reset_and_find_deviation(win, monkeypatch):
    win.extensions["solve_panel"]["panel"].start(wait=True)
    if getattr(win, "calc_window", None):
        win.calc_window.close()
    b = win.curves.deviation
    proj = win.session.project
    assert b.reset_deviation() == 8 and all(not p.errors for p in proj.points())
    assert b.recalc_deviation() == 8
    for p in proj.points():
        e = p.errors[win.cam.id]
        assert len(e) == 40 and float(np.max(e.values)) < 1.0   # 0.1 px noise on the synthetic shot
    worst = max(proj.points(), key=lambda p: float(np.max(p.errors[win.cam.id].values)))
    hit = b.find_max()
    assert hit[0] is worst and win.browser.selected_ids() == [worst.id] and win.playback.frame == hit[1]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win.reg["devb.reset_curves"].trigger()
    assert all(not p.errors for p in proj.points())
    win.session.undo()
    assert all(p.errors for p in proj.points())


def test_transform_2d_tracks_entry():
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from tests.tde_fake import shot

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        cam = w.session.project.cameras[0]
        w.set_active_camera(cam.id)
        pt = next(q for q in w.session.project.points() if cam.id in q.tracks)
        w.browser.select([pt.id])
        assert w.reg["mt.transform_tracks"].isEnabled()
        old = pt.tracks[cam.id].xy.copy()
        assert w.manual_tracking.transform_tracks({"dx": 5.0})
        assert np.allclose(pt.tracks[cam.id].xy, old + (5.0, 0.0))
    finally:
        w.session.undo_stack.set_clean()
        w.close()
