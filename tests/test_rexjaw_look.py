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
