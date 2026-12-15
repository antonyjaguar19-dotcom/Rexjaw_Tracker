"""RexJaw's own look (the default) and the 3DE Classic template, switched live."""
import json

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication, QTabBar  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs, config_dir  # noqa: E402
from rexjaw.ui import theme  # noqa: E402
from rexjaw.ui.environments import MODERN_TABS  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from rexjaw.ui.playback_bar import HEIGHT, MODERN_HEIGHT  # noqa: E402


@pytest.fixture
def app():
    a = QApplication.instance() or QApplication([])
    before = theme.variant
    yield a
    theme.apply(a, before)


@pytest.fixture
def win(app):
    theme.apply(app, "rexjaw")
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def _menus(w):
    return [a.text() for a in w.main_menu.actions()]


# ------------------------------------------------- the look and the Preferences

def _shown(app):
    from PySide6.QtGui import QPalette

    pal = app.palette()
    return (theme.variant, pal.color(QPalette.Window).name(), pal.color(QPalette.Text).name(),
            pal.color(QPalette.Base).name(), theme.VIEW_BG, theme.VIEW3D_BG, app.font().pointSizeF(),
            app.font().italic())


@pytest.mark.parametrize("to", ["studio", "grey", "dark", "rexjaw"])
def test_a_look_picked_in_the_preferences_gets_its_own_colours(app, to, monkeypatch):
    """The window remembered the colours of the look it was made in and put them
    back over the new one."""
    from rexjaw.ui.dialogs import PreferencesDialog

    monkeypatch.setattr(Prefs, "save", lambda self: None)
    theme.apply(app, to)
    expected = _shown(app)
    start = "studio" if to == "rexjaw" else "rexjaw"
    theme.apply(app, start)
    prefs = Prefs(decode_processes=-1, ui_theme=start)
    w = MainWindow(prefs, Hotkeys())
    try:
        w.show()
        d = PreferencesDialog(prefs, w)
        d.changed = w._apply_prefs_everywhere
        d.look.setCurrentIndex(d.look.findData(to))
        d.apply()
        w._apply_prefs_everywhere()
        assert _shown(app) == expected
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_brightness_and_size_start_from_the_look_every_time(win, app):
    plain = _shown(app)
    win.prefs.brightness, win.prefs.widget_size, win.prefs.display_bg = 20, 12, "#123456"
    win._apply_prefs()
    once = _shown(app)
    win._apply_prefs()
    assert _shown(app) == once != plain and once[6] == 12 and once[4] == "#123456"
    win.prefs.brightness, win.prefs.widget_size, win.prefs.display_bg = 0, 0, ""
    win._apply_prefs()
    assert _shown(app) == plain


def test_tool_tips_can_be_switched_off(win, app):
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QLabel

    class Asked(QLabel):
        tips = 0

        def event(self, e):
            self.tips += e.type() == QEvent.ToolTip
            return super().event(e)

    label = Asked("x", win)
    for on, seen in ((True, 1), (False, 1), (True, 2)):
        win.prefs.tooltips = on
        win._apply_prefs()
        app.sendEvent(label, QHelpEvent(QEvent.ToolTip, QPoint(1, 1), QPoint(1, 1)))
        assert label.tips == seen


def test_no_python_filter_sees_every_event(win, app):
    """A filter on the application costs a Python call for each event there is."""
    import sys

    import rexjaw.ui.main_window as M

    filters = {cls.eventFilter.__code__: cls.__name__ for cls in (M._ToolTips, M._KeysOfTextFields)}
    calls = []

    def watch(frame, what, _arg):
        if what == "call" and frame.f_code in filters:
            calls.append(filters[frame.f_code])

    old = sys.getprofile()
    sys.setprofile(watch)
    try:
        win.resize(win.width() - 10, win.height())
        app.processEvents()
        seen = len(calls)
        win.prefs.tooltips = False              # only then is one needed
        win._apply_prefs()
        win.resize(win.width() - 10, win.height())
        app.processEvents()
    finally:
        sys.setprofile(old)
        win.prefs.tooltips = True
        win._apply_prefs()
    assert seen == 0 and "_ToolTips" in calls


def test_hints_and_notes_are_not_orange_in_the_rexjaw_look(win, app):
    win.statusBar().showMessage("Select a point first")
    assert theme.ACCENT_UI in win.toast.styleSheet() and "#e8a33a" not in win.toast.styleSheet()
    assert theme.NOTICE == theme.KEY
    theme.apply(app, "studio")
    win.statusBar().showMessage("Another hint")
    assert "#e8a33a" in win.toast.styleSheet()


def test_rexjaw_is_the_default_look():
    assert Prefs().ui_theme == "rexjaw"
    assert theme.DEFAULT == "rexjaw"
    assert set(theme.LABELS) == {"rexjaw", "studio", "grey", "dark"}


def test_old_prefs_switch_to_the_rexjaw_look_once():
    path = config_dir() / "prefs.json"
    old = path.read_text(encoding="utf-8") if path.exists() else None
    try:
        path.write_text(json.dumps({"ui_theme": "studio", "ui_look_version": 2}), encoding="utf-8")
        assert Prefs.load().ui_theme == "rexjaw"
        path.write_text(json.dumps({"ui_theme": "studio", "ui_look_version": 3}), encoding="utf-8")
        assert Prefs.load().ui_theme == "studio"          # a later choice of 3DE Classic stays
    finally:
        if old is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(old, encoding="utf-8")


def test_rexjaw_look_puts_menus_and_workspaces_on_top(win):
    assert win.main_menu.parent() is win.top_bar and win.top_bar.isVisible()
    assert win.env_bar.isVisible()
    lay = win.env_bar.layout()
    order = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
    shown = [b.env.name for b in order if hasattr(b, "env") and b.isVisible()]
    assert shown == list(MODERN_TABS)
    assert win.hide_panes.parent() is win.top_bar
    assert win.playback_bar.height() == MODERN_HEIGHT
    assert win.attrs.tabs.shape() == QTabBar.RoundedNorth
    assert win.attrs.layout().indexOf(win.attrs.tabs) == 0


def test_rexjaw_look_has_no_orange_and_no_italics(win):
    for name in (theme.ORANGE, theme.CURRENT, theme.ACCENT_UI):
        c = QColor(name)
        assert c.hue() > 120 or c.saturation() < 40, name          # teal, not orange / yellow
    assert not theme.ui_font().italic()


def test_switching_looks_keeps_every_menu_and_button(win, app):
    menus = _menus(win)
    deck = [b.toolTip() for b in win.playback_bar.deck_buttons]
    win.apply_layout("Lineup")
    edges = sorted(b.text() for col in win.edges.cols for b in col.findChildren(type(win.hide_panes)))
    theme.apply(app, "studio")
    app.processEvents()
    assert win.main_menu.parent() is win._bottom_box and not win.top_bar.isVisible()
    assert win.env_bar.isHidden()
    assert win.playback_bar.height() == HEIGHT
    assert win.attrs.tabs.shape() == QTabBar.RoundedSouth
    assert _menus(win) == menus
    assert [b.toolTip() for b in win.playback_bar.deck_buttons] == deck
    assert sorted(b.text() for col in win.edges.cols for b in col.findChildren(type(win.hide_panes))) == edges
    theme.apply(app, "rexjaw")
    app.processEvents()
    assert win.main_menu.parent() is win.top_bar and win.env_bar.isVisible()
    assert _menus(win) == menus
    assert win.playback_bar.height() == MODERN_HEIGHT


def test_workspace_tab_picks_the_environment(win):
    win.env_bar.buttons["Lineup"].click()
    assert win.environment == "Lineup"
    assert win.env_bar.buttons["Lineup"].isChecked()


def test_play_button_shows_stop_while_playing(win):
    b = win.playback_bar.b_play
    win.playback_bar._on_playing(True)
    assert b.glyph == "stop" and b.text() == ""
    win.playback_bar._on_playing(False)
    assert b.glyph == "play"


def test_narrow_window_keeps_every_main_menu_visible(win, app):
    from PySide6.QtWidgets import QToolButton

    def at(width):
        win.setGeometry(0, 30, width, 900)
        for _ in range(10):
            app.processEvents()
        ext = win.main_menu.findChild(QToolButton, "qt_menubar_ext_button")
        assert win.width() == width                      # the top bar never widens the window
        assert not (ext and ext.isVisible())             # no menu folded into ">>"
        return win._top_fit

    full, compact = win.top_widths()           # font metrics differ between platforms
    narrow = win.main_menu.sizeHint().width() + win.hide_panes.sizeHint().width() + 60
    assert compact < full and narrow < compact
    assert at(full + 40) == "full"
    assert at(compact + 20) == "compact" and all(b.compact for b in win.env_bar.buttons.values())
    assert at(narrow) == "wrap" and win._top_row2.indexOf(win.env_bar) >= 0
    assert at(full + 40) == "full" and win._top_row.indexOf(win.env_bar) >= 0
    assert not any(b.compact for b in win.env_bar.buttons.values())


def test_camera_attributes_show_one_frame_range(win, app):
    from PySide6.QtWidgets import QLabel

    from rexjaw.core.scene import Camera

    cam = Camera(name="cam", first_frame=1001, last_frame=1072, width=320, height=240)
    win.session.project.cameras.append(cam)
    win.attrs.set_selection([cam.id])
    app.processEvents()
    labels = [lab.text() for lab in win.attrs.findChildren(QLabel)]
    assert labels.count("Frame Range") == 1


def test_deviation_browser_lettering_follows_the_look(win, app):
    from rexjaw.ui.curves import deviation_browser as dev

    assert not dev._italic(8).italic() and dev._cursor() == QColor(theme.ACCENT)
    browsers = win.findChildren(dev.DeviationBrowser)
    theme.apply(app, "studio")
    app.processEvents()
    assert dev._italic(8).italic() and dev._cursor() == dev.CURSOR
    assert all(b.b_view_all.font().italic() for b in browsers)
    theme.apply(app, "rexjaw")
    app.processEvents()
    assert not any(b.b_view_all.font().italic() for b in browsers)
