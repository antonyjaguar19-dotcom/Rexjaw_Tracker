"""Hotkeys per place (3DE): the same keys for one action in each place, the
place under the mouse picks. F is Full Frame over the image (the plate, not
the whole UI) and View All over the Curve Editor."""
import pytest

from rexjaw.core.config import Hotkeys, hotkey_scope


def test_scope_of_actions():
    assert hotkey_scope("view.fullscreen") == ""
    assert hotkey_scope("view.fit") == "image"
    assert hotkey_scope("view.fit.2") == "image"          # a second shortcut goes where its action is
    assert hotkey_scope("curves.frame_all") == "curves"
    assert hotkey_scope("curves.show_graph") == ""        # opens the window: works anywhere
    assert hotkey_scope("view3d.frame_all") == "3d"
    assert hotkey_scope("file.save") == ""


def test_same_keys_in_different_places_are_no_conflict():
    hk = Hotkeys({"view.fullscreen": "F", "curves.frame_all": "F", "view3d.frame_all": "F"})
    assert hk.conflicts(["view.fullscreen", "curves.frame_all", "view3d.frame_all"]) == {}
    assert hk.shared(["view.fullscreen", "curves.frame_all"]) == {"f": ["view.fullscreen", "curves.frame_all"]}
    # twice in one place still clashes, and only those two are named
    hk = Hotkeys({"view.fullscreen": "F", "curves.frame_all": "F", "curves.frame": "F"})
    assert hk.conflicts(["view.fullscreen", "curves.frame_all", "curves.frame"]) == {
        "f": ["curves.frame_all", "curves.frame"]}
    # a menu's Alt+letter takes the keys everywhere
    hk = Hotkeys({"curves.frame_all": "Alt+F"})
    assert hk.conflicts(["curves.frame_all"], {"alt+f": "File"}) == {"alt+f": ["menu:File", "curves.frame_all"]}


pytest.importorskip("PySide6")


@pytest.fixture()
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from rexjaw.core.config import Prefs
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_f_follows_the_mouse(win, monkeypatch):
    from PySide6.QtCore import Qt

    from rexjaw.ui import actions

    reg = win.reg
    assert not reg.conflicts()
    assert set(reg.shared["f"]) == {"view.fit.2", "curves.frame_all", "devb.view_all"}
    assert reg["view.fit.2"].shortcut().toString() == "F"           # still shown in the menus
    assert reg["curves.frame_all"].shortcutContext() == Qt.WidgetShortcut
    assert reg["view.fit"].shortcutContext() == Qt.WindowShortcut   # H: used once, a plain shortcut
    assert reg["view.fullscreen"].shortcut().toString() == "Ctrl+F"  # F never fills the whole UI
    assert "f" in reg.dispatchers

    assert reg.pick("f", ["curves"], []) == "curves.frame_all"
    assert reg.pick("f", ["image"], []) == "view.fit.2"              # Full Frame: the plate only
    assert reg.pick("f", ["3d"], []) is None                         # nothing of its own there
    assert reg.pick("f", [], ["curves"]) == "curves.frame_all"       # else the place with focus

    # where the widgets are
    graph = win.curves.graph
    assert actions.scopes_of(graph.view) == ["curves"]
    assert actions.scopes_of(win.curves.dock_graph.titleBarWidget()) == ["curves"]   # its header
    assert actions.scopes_of(win.viewport) == ["image"]
    pane = win.view_area.panes[0]
    assert actions.scopes_of(pane.header) == ["image"]

    # the dispatcher runs the action of the place under the mouse
    hits = []
    graph.view.frame_all = lambda: hits.append("all")
    reg["curves.frame_all"].triggered.disconnect()
    reg["curves.frame_all"].triggered.connect(lambda _c=False: graph.view.frame_all())
    monkeypatch.setattr(actions, "scopes_under_mouse", lambda: ["curves"])
    reg.dispatch("f")
    assert hits == ["all"] and not win.isFullScreen()


def test_keys_become_shared_and_back(win):
    from PySide6.QtCore import Qt

    reg = win.reg
    reg.hotkeys.set("view3d.frame_all", "F")
    reg.apply_all()
    assert not reg.conflicts()
    assert "view3d.frame_all" in reg.shared["f"]
    assert reg.pick("f", ["3d"], []) == "view3d.frame_all"
    reg.hotkeys.set("curves.frame_all", "")
    reg.hotkeys.set("devb.view_all", "")
    reg.hotkeys.set("view3d.frame_all", "")
    reg.apply_all()
    assert "f" not in reg.shared and "f" not in reg.dispatchers
    assert reg["view.fit.2"].shortcutContext() == Qt.WindowShortcut


def test_hotkey_editor_shows_where(win):
    from PySide6.QtGui import QKeySequence

    from rexjaw.ui.dialogs import HotkeyEditor

    dlg = HotkeyEditor(win.reg, win)
    row = dlg.ids.index("curves.frame_all")
    assert dlg.table.item(row, 1).text() == "Curve Editor"
    assert dlg.table.cellWidget(row, 2) is dlg.edits["curves.frame_all"]
    assert not dlg._clashes()
    dlg.edits["curves.frame"].setKeySequence(QKeySequence("F"))     # F twice in the Curve Editor
    assert set(dlg._clashes()["f"]) == {"curves.frame", "curves.frame_all"}
    assert "one place" in dlg.status.text()


def test_real_key_press_runs_one_action(win, monkeypatch):
    """Pressing F goes through Qt's shortcut map: no 'ambiguous shortcut', one action runs."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui import actions

    win.show()
    win.activateWindow()
    QApplication.processEvents()
    ran = []
    for aid in ("curves.frame_all", "view.fit"):
        win.reg[aid].triggered.disconnect()
        win.reg[aid].triggered.connect(lambda _c=False, a=aid: ran.append(a))
    view = win.curves.graph.view
    win.curves.show_graph()
    view.setFocus()
    QApplication.processEvents()
    monkeypatch.setattr(actions, "scopes_under_mouse", lambda: ["curves"])
    QTest.keyClick(view, Qt.Key_F)
    monkeypatch.setattr(actions, "scopes_under_mouse", lambda: ["image"])
    QTest.keyClick(view, Qt.Key_F)
    assert ran == ["curves.frame_all", "view.fit"]          # F over the image: Full Frame
    assert not win.isFullScreen()
