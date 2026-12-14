"""Control modes, window shortcuts and mouse controls (3D, curves, 2D)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.track import data as D  # noqa: E402
from rexjaw.ui.dialogs import ShortcutDialog  # noqa: E402
from rexjaw.ui.main_window import WINDOWS, MainWindow  # noqa: E402
from test_solve_few_points import make  # noqa: E402


@pytest.fixture
def win():
    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    s, cam, _ = make(7)
    w.session.adopt(s.project, dirty=False)
    w.set_active_camera(cam.id)
    w.playback.seek(1)
    w.apply_layout("Tracking")
    w.viewport.set_plate_size(1920, 1080)
    w.viewport.resize(960, 540)
    w.viewport.xf.resize(960, 540)
    w.viewport.fit()
    w.browser.select([])
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def drag(v, a, b, button=Qt.LeftButton, mods=Qt.NoModifier):
    def ev(kind, p):
        return QMouseEvent(kind, QPointF(*p), QPointF(*p), button, button, mods)
    v.mousePressEvent(ev(QEvent.MouseButtonPress, a))
    v.mouseMoveEvent(ev(QEvent.MouseMove, b))
    v.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, b))


# ------------------------------------------------------------------ menus and keys

@pytest.mark.parametrize("aid,key", [
    ("play.first.2", "Z"), ("play.last.2", "X"), ("play.next.2", "V"), ("play.prev.2", "B"),
    ("track.prev_key.2", "A"), ("track.next_key.2", "S"), ("track.delete_key", "D"), ("track.one_forward", "Q"),
    ("track.one_back", "W"), ("track.end_here", "E"), ("track.flip_direction", "R"), ("track.run", "T"),
    ("track.center_2d", "Y"), ("view.fit", "H"), ("view.fit.2", "F"), ("view.fullscreen", "Ctrl+F"), ("view.image_controls", "I"), ("solve.run", "Alt+C"),
    ("window.object_browser", "Alt+1"), ("window.deviation_browser", "Alt+2"), ("window.timeline_editor", "Alt+3"),
    ("window.curve_editor", "Alt+4"), ("window.attribute_editor", "Alt+5"),
    ("window.parameter_adjustment", "Alt+6"), ("window.image_controls", "Alt+7"), ("window.python_console", "Alt+8")])
def test_shortcut(win, aid, key):
    assert win.reg[aid].shortcut() == QKeySequence(key)


def test_menu_bar_is_3de_bottom_bar(win):
    from rexjaw.ui import theme

    app = QApplication.instance()
    before = theme.variant
    theme.apply(app, "studio")          # the 3DE Classic look keeps 3DE's bottom bar
    try:
        _check_3de_bottom_bar(win)
    finally:
        theme.apply(app, before)


def _check_3de_bottom_bar(win):
    menus = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert menus == ["RexJaw", "Windows", "Environments", "Options", "Playback", "Special Frames", "Calc",
                     "Python", "Config", "Adjustment", "Maya Bridge"]
    assert win.menuBar() is win.main_menu and win.bottom_bar.isVisibleTo(win)
    file_items = [a.text().replace("&", "") for a in win.file_menu.actions()]
    assert "Render" in file_items and "Import" in file_items and "Export Project" in file_items
    # the menus of panels and views: in the headers, not on the bar
    pane = win.view_area.panes[0]
    titles = [a.text() for a in pane.menus.actions()]
    assert titles == ["Edit", "View", "Options", "Config", "Tracking"]      # 3DE's Manual Tracking window
    assert win.env_bar.isHidden()          # no environment tabs: Environments menu and F-keys
    assert not win.reg.conflicts()


def test_tab_drops_controls_before_it_is_cut_off(win):
    b = win.env_bar.buttons["Lens"]
    fm = b.fontMetrics()
    full = fm.horizontalAdvance("Edit Distortion")
    assert b.shown_text(fm, full) == "Edit Distortion"
    assert b.shown_text(fm, full - 1).endswith(chr(0x2026))


def test_every_windows_entry_opens_something(win):
    docks = {d.objectName() for d in win.docks}
    for _id, _text, _key, target in WINDOWS:
        assert target in docks or target[7:] in win.reg.actions or callable(getattr(win, target[5:], None)), target
    win.reg["window.online_help"].trigger()
    assert win._help.isVisible() and win._help.topics.topLevelItemCount() >= 4
    win._help.close()
    win.dock_browser.hide()
    win.reg["window.object_browser"].trigger()
    assert not win.dock_browser.isHidden()
    mode = win.curves.graph.mode
    win.curves.dock_deviation.hide()
    win.reg["window.deviation_browser"].trigger()          # its own panel, as in 3DE
    assert win.curves.dock_deviation.isVisible()
    win.reg["window.curve_editor"].trigger()
    assert mode.currentData() == "normal"
    win.reg["window.parameter_adjustment"].trigger()
    win.extensions["adjust_window"]["window"].close()


def test_basic_environment_puts_closed_panels_back(win):
    win.apply_layout("Solving")
    win.dock_browser.hide()
    win.reg["env.basic"].trigger()
    assert win.environment == "Solving" and not win.dock_browser.isHidden()     # 3DE: Reset to Defaults


def test_define_shortcut_refuses_a_key_in_use(win, monkeypatch):
    monkeypatch.setattr(Hotkeys, "save", lambda self: None)
    d = ShortcutDialog(win.reg, "track.run", win)
    d.edit.setKeySequence(QKeySequence("E"))
    d.accept()
    assert "End Point" in d.status.text() and win.reg["track.run"].shortcut() == QKeySequence("T")
    d.edit.setKeySequence(QKeySequence("Ctrl+Alt+9"))
    d.accept()
    assert win.reg["track.run"].shortcut() == QKeySequence("Ctrl+Alt+9")


def test_image_controls_toggle_changes_the_view_only(win):
    cam = win.active_camera()
    win.session.set_attr(cam.id, "ic_exposure", 2.0)
    assert win.viewport.controls["ic_exposure"] == 2.0
    win.reg["view.image_controls"].trigger()
    assert win.viewport.controls["ic_exposure"] == 0.0 and cam.ic_exposure == 2.0
    win.session.set_attr(cam.id, "ic_exposure", 1.0)          # an edit must not switch them on again
    assert win.viewport.controls["ic_exposure"] == 0.0
    win.reg["view.image_controls"].trigger()
    assert win.viewport.controls["ic_exposure"] == 1.0


# ------------------------------------------------------------------ tracking

def test_one_frame_tracking_and_flip(win, monkeypatch):
    runs = []
    monkeypatch.setattr(win.track, "track", lambda d, ids=None, frames=None: runs.append((d, frames)))
    win.playback.seek(10)
    win.reg["track.one_forward"].trigger()
    win.reg["track.one_back"].trigger()
    win.playback.seek(win.playback.last)
    win.reg["track.one_forward"].trigger()                    # nothing after the last frame
    assert runs == [("forward", (10, 11)), ("backward", (9, 10))]
    win.reg["track.flip_direction"].trigger()
    assert win.track.direction == "backward" == win.track.tracking_panel.direction.value()


def test_new_point_direction(win):
    ctrl = Qt.ControlModifier
    for frame, mods, want in ((win.playback.last, ctrl, "backward"), (win.playback.first, ctrl, "forward"),
                              (10, ctrl | Qt.ShiftModifier, "backward"), (10, ctrl, "backward")):
        n = len(list(win.session.project.points()))
        win.playback.seek(frame)
        drag(win.viewport, (40, 40), (40, 40), mods=mods)
        assert len(list(win.session.project.points())) == n + 1 and win.track.direction == want


def test_delete_key_keeps_the_position(win):
    p = win.session.project.groups[0].points[0]
    win.session.batch("k", D.set_key_cmds(win.session.project, p, win.camera_id, 10, (100.0, 100.0)))
    win.browser.select([p.id])
    win.playback.seek(10)
    win.reg["track.delete_key"].trigger()
    t = p.tracks[win.camera_id]
    assert not t.keyed[t.frames == 10].any() and tuple(t.at(10)) == (100.0, 100.0)
    depth = win.session.undo_stack.depth
    win.reg["track.delete_key"].trigger()                     # no key any more: no change
    assert win.session.undo_stack.depth == depth


def test_center_2d_follows_the_point(win):
    p = win.session.project.groups[0].points[0]
    win.browser.select([p.id])
    win.reg["track.center_2d"].trigger()
    for f in (1, 30):
        win.playback.seek(f)
        assert (win.viewport.xf.cx, win.viewport.xf.cy) == pytest.approx(tuple(p.tracks[win.camera_id].at(f)))
    win.reg["track.center_2d"].trigger()
    cx = win.viewport.xf.cx
    win.playback.seek(5)
    assert win.viewport.xf.cx == cx


# ------------------------------------------------------------------ mouse

def test_right_drag_zooms_the_plate(win):
    z = win.viewport.xf.zoom
    drag(win.viewport, (100, 100), (150, 100), Qt.RightButton)
    assert win.viewport.xf.zoom > z


@pytest.fixture
def view(win):
    win.extensions["solve_panel"]["panel"].start(wait=True)
    win.view_area.set_layout("single")
    win.view_area.set_pane_type(0, "perspective")
    v = win.view_area.content(0)
    v.resize(800, 600)
    v.frame_all()
    v.sync_camera()
    win.browser.select([])
    return v


def test_3d_navigation_without_alt(win, view):
    yaw = view.vc.yaw
    drag(view, (100, 100), (160, 100))
    assert view.vc.yaw != yaw and win.browser.selected_ids() == []
    target = np.array(view.vc.target)
    drag(view, (100, 100), (160, 100), Qt.MiddleButton)
    assert not np.allclose(view.vc.target, target)
    before = view.vc.mvp().copy()
    drag(view, (100, 100), (160, 100), Qt.RightButton)
    assert not np.allclose(view.vc.mvp(), before)


def test_right_click_opens_the_menu_and_right_drag_does_not(win, view, monkeypatch):
    class Menu:
        def __init__(self):
            self.ignored = False

        def ignore(self):
            self.ignored = True

        def modifiers(self):
            return Qt.NoModifier

        def globalPos(self):
            return None

    assert getattr(win.view3d, "menu_builder", None) is None
    drag(view, (100, 100), (160, 100), Qt.RightButton)
    ev1 = Menu()
    view.contextMenuEvent(ev1)
    assert ev1.ignored
    drag(view, (100, 100), (100, 100), Qt.RightButton)
    ev2 = Menu()
    view.contextMenuEvent(ev2)
    assert ev2.ignored


def test_alt_selects_in_3d_and_shift_toggles(win, view):
    from rexjaw.ui.view3d.scene_draw import build_scene

    dl = build_scene(win.view3d, view.vc)
    scr, _ok = view.vc.to_screen(dl.pts)
    alt, add = Qt.AltModifier, Qt.AltModifier | Qt.ShiftModifier
    yaw = view.vc.yaw
    drag(view, (-5000, -5000), (5000, 5000), mods=alt)
    assert set(win.browser.selected_ids()) == set(dl.pt_ids) and view.vc.yaw == yaw
    drag(view, (-5000, -5000), (-4000, -4000), mods=alt)
    assert win.browser.selected_ids() == []
    a = tuple(scr[0])
    picked = view.pick(*a)[1]
    drag(view, a, a, mods=alt)
    assert win.browser.selected_ids() == [picked]
    drag(view, a, a, mods=add)
    assert win.browser.selected_ids() == []


def test_left_drag_does_not_leave_the_solved_camera(win, view):
    view.set_kind("camera")
    view.sync_camera()
    drag(view, (100, 100), (200, 150))
    assert view.kind == "camera"


def test_deviation_browser_mouse(win, view):
    win.reg["window.deviation_browser"].trigger()
    cv = win.curves.deviation.view
    cv.resize(800, 300)
    cv.frame_all()
    asked, menus = [], []
    cv.frame_requested.connect(asked.append)
    cv.context_menu_requested.disconnect()
    cv.context_menu_requested.connect(menus.append)
    x = float(cv.sx(20))
    drag(cv, (x, 150), (x, 150), Qt.MiddleButton, Qt.ControlModifier)
    assert asked and set(asked) == {20}
    r = cv.deviation_refs[0]
    d = cv.shown(r)
    k = len(d.frames) // 2
    c = (float(cv.sx(d.frames[k])), float(cv.sy(cv.to_disp(r, d.values[k]))))
    drag(cv, (c[0] - 3, c[1] - 3), (c[0] + 4, c[1] + 4), mods=Qt.AltModifier)
    assert r.node_id in win.browser.selected_ids()
    span = cv.x1 - cv.x0
    drag(cv, (300, 150), (360, 150), Qt.RightButton)
    assert cv.x1 - cv.x0 != span and not menus
    drag(cv, (300, 150), (300, 150), Qt.RightButton)
    assert len(menus) == 1


def test_define_shortcut_can_take_keys_from_another_action(win, monkeypatch):
    monkeypatch.setattr(Hotkeys, "save", lambda self: None)
    d = ShortcutDialog(win.reg, "track.run", win)
    d.edit.setKeySequence(QKeySequence("E"))            # End Point has it
    assert d.take.isVisibleTo(d) and "End Point" in d.status.text()
    d.take_over()
    assert win.reg["track.run"].shortcut() == QKeySequence("E")
    assert win.reg["track.end_here"].shortcut().isEmpty()
    assert not win.reg.conflicts()


def test_define_shortcut_cannot_take_a_menu_letter(win, monkeypatch):
    monkeypatch.setattr(Hotkeys, "save", lambda self: None)
    key = next(iter(win.reg.reserved))                  # e.g. alt+e opens the Edit menu
    d = ShortcutDialog(win.reg, "track.run", win)
    d.edit.setKeySequence(QKeySequence(key))
    assert not d.take.isVisibleTo(d) and "menu" in d.status.text()


def test_hotkey_editor_clears_the_other_use(win, monkeypatch):
    from rexjaw.ui.dialogs import HotkeyEditor

    dlg = HotkeyEditor(win.reg, win)
    dlg.edits["track.run"].setKeySequence(QKeySequence("E"))
    assert dlg.take.isVisibleTo(dlg) and dlg._clashes()
    dlg.take_over()
    assert not dlg._clashes() and dlg.work.get("track.end_here") == "" and dlg.work.get("track.run") == "E"


def test_right_click_any_button_gives_it_a_shortcut(win, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from rexjaw.ui import button_shortcuts

    monkeypatch.setattr(Hotkeys, "save", lambda self: None)
    win.apply_layout("Tracking")
    QApplication.processEvents()
    dock = {d.objectName(): d for d in win.docks}["dock.track_settings"]
    dock.show()        # 3DE's Basic layout has no Manual Tracking Controls panel: open it
    QApplication.processEvents()
    panel = dock.panel
    btn = next(b for b in panel.findChildren(QPushButton) if b.text() == "Use as defaults for new points")
    bs = win.button_shortcuts
    aid = bs.action_for(btn)
    assert aid == "button.track_settings.use_as_defaults_for_new_points"
    assert "Manual Tracking Controls" in win.reg.label(aid)
    hits = []
    btn.clicked.connect(lambda: hits.append(1))
    d = ShortcutDialog(win.reg, aid, win)
    d.edit.setKeySequence(QKeySequence("Ctrl+Alt+8"))
    d.accept()
    assert win.reg[aid].shortcut() == QKeySequence("Ctrl+Alt+8")
    win.reg[aid].trigger()
    assert hits == [1]
    bs.clear(aid)
    assert win.reg[aid].shortcut().isEmpty()
    assert button_shortcuts.button_id(btn) == aid
    # a right click on it reaches the filter (a plain button passes it on to its panel)
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent

    seen = []
    monkeypatch.setattr(bs, "menu", lambda b, pos: seen.append(b))
    win.show()
    QApplication.processEvents()
    c = btn.rect().center()
    monkeypatch.setattr(QApplication, "widgetAt", staticmethod(lambda _p: btn))
    QApplication.sendEvent(btn, QContextMenuEvent(QContextMenuEvent.Mouse, c, btn.mapToGlobal(c)))
    assert seen == [btn]
    # a button of the view's columns keeps its own right-click menu
    seen.clear()
    from PySide6.QtWidgets import QToolButton

    from rexjaw.ui import environments

    own = []
    monkeypatch.setattr(environments, "_shortcut_menu", lambda b, pos, slot: own.append(b))
    cb = win.edges.cols[0].findChildren(QToolButton)[0]
    monkeypatch.setattr(QApplication, "widgetAt", staticmethod(lambda _p: cb))
    QApplication.sendEvent(cb, QContextMenuEvent(QContextMenuEvent.Mouse, QPoint(2, 2), cb.mapToGlobal(QPoint(2, 2))))
    assert seen == [] and own == [cb]
