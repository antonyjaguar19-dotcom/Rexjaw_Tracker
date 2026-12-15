"""The keyboard belongs to a view, or to the field somebody clicked.

When the widget that has the keyboard is hidden, Qt gives the keyboard to the next
field in the tab order. A panel behind another one of its tab group even keeps it,
out of sight. Either way the next hotkeys were typed into a field nobody chose:
letters did nothing, numbers changed a setting.
"""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTabBar,
    QTextEdit,
    QWidget,
)

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui import theme  # noqa: E402
from rexjaw.ui.layouts import BUILT_IN  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

FIELDS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)
NOT_A_3D_VIEWS_OWN = "BDHIKLMOSTVXYZ"       # A, E, F, Q, R and W are tools of the 3D view


@pytest.fixture(scope="module")
def app():
    from rexjaw.ui.viewport import set_default_gl_format

    if QApplication.instance() is None:
        set_default_gl_format()
    return QApplication.instance() or QApplication([])


def _events():
    for _ in range(3):
        QApplication.processEvents()


def _window(look="rexjaw"):
    w = MainWindow(Prefs(decode_processes=-1, auto_cpus=False, ui_theme=look), Hotkeys())
    w.show()
    w.activateWindow()
    assert QTest.qWaitForWindowActive(w, 5000)
    _events()
    return w


def _close(w):
    w.viewport.setFocus()
    _events()
    w.session.undo_stack.set_clean()
    w.close()
    w.deleteLater()
    _events()


@pytest.fixture(params=["rexjaw", "studio"])
def win(app, request):
    theme.apply(app, request.param)
    w = _window(request.param)
    yield w
    _close(w)
    theme.apply(app, theme.DEFAULT)


def _assert_a_view_has_the_keyboard(w, monkeypatch, when):
    f = QApplication.focusWidget()
    views = [w.view_area.panes[i].content for i in w.view_area.visible_indices()]
    assert f in views and f.isVisible(), f"{when}: the keyboard is with {f}"
    key = next(a.shortcut().toString() for a in w.reg.actions.values()
               if a.isEnabled() and a.shortcut().toString() in tuple(NOT_A_3D_VIEWS_OWN))
    ran = []
    with monkeypatch.context() as m:
        m.setattr(w.reg, "_run", ran.append)          # note it, do not do it
        QTest.keyClick(f, key.lower())
        _events()
    assert len(ran) == 1, f"{when}: the hotkey {key} did not run"


def _panels(w):
    return [d for d in w.docks if d.isVisible() and not d.isFloating()]


def _inside(d, kinds, on_screen=True):
    """(The test display is so small that a panel may show only the names of its fields.)"""
    return [c for k in kinds for c in d.findChildren(k)
            if c.isVisible() and c.isEnabled() and c.focusPolicy() != Qt.NoFocus
            and not (on_screen and c.visibleRegion().isEmpty())
            and not (isinstance(c, QLineEdit) and isinstance(c.parentWidget(), (QAbstractSpinBox, QComboBox)))]


def test_every_workspace_gives_the_keyboard_to_a_view(win, monkeypatch):
    for name in (*BUILT_IN, "Motion Curves", "Lineup", "Orientation", "Tracking"):
        win.apply_layout(name)
        _events()
        _assert_a_view_has_the_keyboard(win, monkeypatch, name)


@pytest.mark.parametrize("name", ["Motion Curves", "Orientation", "Tracking"])
def test_rexjaw_starts_with_the_keyboard_in_a_view(app, monkeypatch, name):
    """It opens as it was left, so the 2D view may be one that does not show."""
    theme.apply(app, theme.DEFAULT)
    w = _window()
    w.apply_layout(name)
    _close(w)
    w = _window()
    try:
        _assert_a_view_has_the_keyboard(w, monkeypatch, f"started in {name}")
    finally:
        w.apply_layout("Tracking")
        _close(w)


@pytest.mark.parametrize("name", ["Tracking", "Motion Curves", "Orientation"])
def test_a_hidden_panel_gives_the_keyboard_to_a_view(win, monkeypatch, name):
    win.apply_layout(name)
    _events()
    tried = 0
    for d in _panels(win):
        for c in _inside(d, (QAbstractItemView, *FIELDS))[:1]:
            c.setFocus(Qt.MouseFocusReason)
            _events()
            win.hide_panes.setChecked(True)
            _events()
            _assert_a_view_has_the_keyboard(win, monkeypatch, f"{d.windowTitle()}, Hide Panes")
            win.hide_panes.setChecked(False)
            _events()
            c.setFocus(Qt.MouseFocusReason)
            _events()
            d.close()
            _events()
            _assert_a_view_has_the_keyboard(win, monkeypatch, f"{d.windowTitle()} closed")
            d.show()
            _events()
            tried += 1
    assert tried


def test_every_panel_can_have_the_keyboard(win, monkeypatch):
    """Some panels keep the main window as ``self.window``, which hides Qt's window()."""
    win.apply_layout("Tracking")
    assert sum("window" in vars(d.panel) for d in win.docks if hasattr(d, "panel")) >= 3
    for d in win.docks:
        was_open = d.isVisible()
        d.setFloating(False)                 # in the main window, as the menus open it
        d.show()
        d.raise_()
        for w in (d.widget(), getattr(d, "panel", None)):
            if w is not None and w.isEnabled():        # (Image Controls is greyed without footage)
                win.viewport.setFocus()
                _events()
                w.setFocus(Qt.OtherFocusReason)
                _events()
                assert w.isAncestorOf(QApplication.focusWidget()) or w is QApplication.focusWidget()
                w.setEnabled(False)          # Qt hands the keyboard on
                _events()
                w.setEnabled(True)
        if not was_open:
            d.close()
        _events()
    win.apply_layout("Tracking")
    _events()
    _assert_a_view_has_the_keyboard(win, monkeypatch, "after all panels")


def test_a_panel_behind_another_gives_the_keyboard_up(win, monkeypatch):
    """Qt moves it out of sight and leaves the keyboard in it."""
    win.apply_layout("Solving")
    _events()
    tried = 0
    for bar in [b for b in win.findChildren(QTabBar) if b.parent() is win and b.isVisible()]:
        for i in range(bar.count()):
            QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(i).center())
            _events()
            d = next(d for d in win.docks if d.windowTitle() == bar.tabText(i))
            for c in _inside(d, FIELDS)[:1]:
                c.setFocus(Qt.MouseFocusReason)
                _events()
                assert QApplication.focusWidget() is c
                before = win.session.revision
                QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect((i + 1) % bar.count()).center())
                _events()
                _assert_a_view_has_the_keyboard(win, monkeypatch, f"{bar.tabText(i)} went behind")
                assert win.session.revision == before
                tried += 1
    assert tried >= 3


def test_a_field_that_folds_away_gives_the_keyboard_up(win, monkeypatch):
    win.apply_layout("Tracking")
    cam = win.session.add_camera("Cam")
    win.attrs.set_selection([cam.id])
    _events()
    box = _inside(win.attrs, FIELDS, on_screen=False)[0]
    box.setFocus(Qt.MouseFocusReason)
    _events()
    assert win.attrs.isAncestorOf(QApplication.focusWidget())
    box.hide()
    _events()
    _assert_a_view_has_the_keyboard(win, monkeypatch, "field hidden")
    box.show()
    box.setFocus(Qt.MouseFocusReason)
    _events()
    box.setEnabled(False)
    _events()
    _assert_a_view_has_the_keyboard(win, monkeypatch, "field switched off")


def test_the_field_somebody_chose_keeps_the_keyboard(win):
    win.apply_layout("Tracking")
    cam = win.session.add_camera("Cam")
    win.attrs.set_selection([cam.id])
    _events()
    first = _inside(win.attrs, FIELDS, on_screen=False)[0]
    first.setFocus(Qt.MouseFocusReason)
    _events()
    chosen = QApplication.focusWidget()
    next(d for d in _panels(win) if not d.isAncestorOf(first)).close()          # another panel
    _events()
    assert QApplication.focusWidget() is chosen
    other = QWidget()                                                           # another program, and back
    other.show()
    other.activateWindow()
    assert QTest.qWaitForWindowActive(other, 5000)
    win.activateWindow()
    assert QTest.qWaitForWindowActive(win, 5000)
    _events()
    assert QApplication.focusWidget() is chosen
    other.close()
    other.deleteLater()
    QTest.keyClick(chosen, Qt.Key_Tab)                                          # the next field
    _events()
    now = QApplication.focusWidget()
    assert now is not chosen and win.attrs.isAncestorOf(now)


def test_tab_goes_from_field_to_field_of_a_panel(win):
    """It used to stop at the menus and check boxes between them, and to hide all panels there."""
    win.apply_layout("Tracking")
    s = win.session
    cam = s.add_camera("Cam")
    point = s.add_point(s.add_group("camera", camera_id=cam.id).id)
    for node in (cam, point):
        win.attrs.set_selection([node.id])
        _events()
        fields = _inside(win.attrs, FIELDS, on_screen=False)
        box = first = min(fields, key=lambda b: (b.mapTo(win.attrs, b.rect().topLeft()).y(), b.x()))
        box.setFocus(Qt.MouseFocusReason)
        _events()
        seen = []
        while win.attrs.isAncestorOf(box) and box not in seen:
            assert isinstance(box, FIELDS), box
            seen.append(box)
            QTest.keyClick(box, Qt.Key_Tab)
            _events()
            assert not win.hide_panes.isChecked()
            box = QApplication.focusWidget()
        assert len(seen) >= 8 and set(seen) <= set(fields)
        seen[-1].setFocus(Qt.MouseFocusReason)
        for expected in reversed(seen[:-1]):                                     # and back
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_Backtab, Qt.ShiftModifier)
            _events()
            assert QApplication.focusWidget() is expected
        assert QApplication.focusWidget() is first


def test_a_menu_that_takes_new_names_is_a_field(win):
    """The name of a point set is typed into a menu."""
    win.apply_layout("Tracking")
    names = next(c for c in win.findChildren(QComboBox) if c.isEditable())
    part = names.parentWidget()
    part.show()                                                                  # it is folded away
    _events()
    names.setFocus(Qt.MouseFocusReason)
    _events()
    QTest.keyClicks(names, "roof")
    QTest.keyClick(names, Qt.Key_Tab)
    _events()
    assert names.currentText() == "roof" and not win.hide_panes.isChecked()
    part.hide()


def test_tab_still_hides_the_panes_after_a_click_in_a_menu(win):
    win.apply_layout("Tracking")
    cam = win.session.add_camera("Cam")
    win.attrs.set_selection([cam.id])
    _events()
    box = _inside(win.attrs, FIELDS, on_screen=False)[0]
    box.setFocus(Qt.MouseFocusReason)
    QTest.keyClick(box, Qt.Key_Tab)
    menu = _inside(win.attrs, (QComboBox,), on_screen=False)[0]
    menu.setFocus(Qt.MouseFocusReason)
    _events()
    assert QApplication.focusWidget() is menu
    QTest.keyClick(menu, Qt.Key_Tab)
    _events()
    assert win.hide_panes.isChecked()
    win.hide_panes.setChecked(False)


def test_a_field_clicked_while_a_hidden_view_has_the_keyboard_keeps_it(win):
    """Code may give the keyboard to the 2D view in a workspace that does not show it."""
    win.apply_layout("Orientation")
    _events()
    win.viewport.setFocus()
    _events()
    box = _inside(win, FIELDS, on_screen=False)[0]
    box.setFocus(Qt.MouseFocusReason)
    _events()
    assert QApplication.focusWidget() is box


def test_a_minimised_window_comes_back_to_the_field(win):
    win.apply_layout("Tracking")
    cam = win.session.add_camera("Cam")
    win.attrs.set_selection([cam.id])
    _events()
    box = _inside(win.attrs, FIELDS, on_screen=False)[0]
    box.setFocus(Qt.MouseFocusReason)
    _events()
    win.showMinimized()
    _events()
    win.showNormal()
    win.activateWindow()
    assert QTest.qWaitForWindowActive(win, 5000)
    _events()
    assert QApplication.focusWidget() is box


def test_the_window_comes_back_to_a_view_when_its_field_is_gone(win, monkeypatch):
    """The panel was closed, or the object deleted, while another window was in front."""
    win.apply_layout("Orientation")
    _events()
    d = next(d for d in _panels(win) if _inside(d, (QAbstractItemView,)))
    _inside(d, (QAbstractItemView,))[0].setFocus(Qt.MouseFocusReason)
    _events()
    other = QWidget()
    other.show()
    other.activateWindow()
    assert QTest.qWaitForWindowActive(other, 5000)
    d.close()
    win.activateWindow()
    assert QTest.qWaitForWindowActive(win, 5000)
    _events()
    _assert_a_view_has_the_keyboard(win, monkeypatch, "back in RexJaw")
    other.close()
    other.deleteLater()


def test_the_frame_box_takes_any_number_of_digits(win):
    """Qt counts in 32 bits: more digits than that were an error in the log."""
    win.session.add_camera("Cam")
    _events()
    box = win.playback_bar.frame_box
    for typed in ("99999999999999999999", "-99999999999999999999", "1" * 5000):
        box.setFocus()
        box.lineEdit().setText(typed)
        box.interpretText()
        assert box.minimum() <= box.value() <= box.maximum()
