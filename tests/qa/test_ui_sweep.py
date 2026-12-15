"""Data-driven UI sweep of the real MainWindow.

Every registered action, every menu entry, every hotkey and every control of
every dock is exercised. Each interaction must not raise (Qt slot exceptions,
ERROR log lines, Log panel errors), and when it changes the project it must
leave exactly one undo step that undo and redo both honour. New actions and
panels from merged teams are picked up automatically.
"""
from __future__ import annotations

import json
import os

import pytest
import shiboken6
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QLineEdit, QSpinBox, QToolBar

import qa_harness as H
from conftest import SPECIAL_ACTIONS
from rexjaw.ui.qt_safe import top_level_widgets


def _fail_text(checks) -> str:
    return "\n\n".join(f"{c.area} :: {c.control}\n{c.detail}" for c in checks if c.status == "fail")


def _run_and_sweep_new_windows(env, before: set) -> list:
    """Sweep the controls of any top-level window the last interaction opened."""
    out = []
    for w in top_level_widgets():
        # Sweeping one window can delete another (a Close button, WA_DeleteOnClose).
        if not shiboken6.isValid(w):
            continue
        if w is env.win or not w.isVisible() or id(w) in before or type(w).__name__ == "QMenu":
            continue
        n0 = len(env.driver.report.checks)
        H.sweep_widget_tree(env.driver, w, f"window {type(w).__name__}[{w.windowTitle()}]", limit=150)
        env.wait_idle()
        out += env.driver.report.checks[n0:]
        if shiboken6.isValid(w):
            w.close()
    return out


# ------------------------------------------------------------------ actions

# Controls that hang the application (they cannot be run without killing the
# sweep); each is reported as a failure that names its defect.
# B1 fixed in f65d1af (fix round 2): none left.
HANGS: dict = {}
HANG_BUTTONS: dict = {}
if os.environ.get("QA_RUN_HANGS"):      # run them anyway, to check a fix (may crash the run)
    HANGS, HANG_BUTTONS = {}, {}


def test_action(env, action_id):
    if action_id in HANGS:
        env.driver.report.add(H.Check("action", action_id, "fail", "not run, hangs the app: " + HANGS[action_id]))
        pytest.fail(HANGS[action_id])
    env.reset()
    act = env.win.reg[action_id]
    if not act.isEnabled():
        # give it something to work on: an edit for undo, an undone edit for redo
        cam = env.win.session.project.cameras[0]
        env.win.session.set_attr(cam.id, "fps", 25.0)
        if action_id == "edit.redo":
            env.win.session.undo()
        H.settle()
    if not act.isEnabled():
        env.driver.report.add(H.Check("action", action_id, "skip", "disabled in the fixture project"))
        pytest.skip("disabled in the fixture project")
    before = {id(w) for w in top_level_widgets() if w.isVisible()}
    if action_id in ("edit.undo", "edit.redo"):
        # these change the project by moving along the undo stack: check that directly
        s = env.win.session
        fp0, d0 = H.fingerprint(s.project), s.undo_stack.depth
        c = env.driver.run("action", f"{action_id} [{act.text().replace('&', '')}]", act.trigger,
                           check_undo=False)
        moved = s.undo_stack.depth - d0
        want = -1 if action_id == "edit.undo" else 1
        if c.status != "fail" and (moved != want or H.fingerprint(s.project) == fp0):
            c.status, c.detail = "fail", f"undo stack moved {moved} (want {want}) or project unchanged"
        assert c.status != "fail", _fail_text([c])
        return
    c = env.driver.run("action", f"{action_id} [{act.text().replace('&', '')}]", act.trigger)
    extra = _run_and_sweep_new_windows(env, before)
    bad = [c] + extra
    assert not any(x.status == "fail" for x in bad), _fail_text(bad)


def test_quit_asks_and_respects_cancel(env):
    from PySide6.QtWidgets import QMessageBox

    win = env.win
    env.reset()
    win.session.set_attr(win.session.project.cameras[0].id, "fps", 30.0)
    env.dialogs.title_answers = [(r"unsaved", QMessageBox.Cancel)]
    try:
        win.reg["file.quit"].trigger()
        H.settle()
        asked = [d for d in env.dialogs.take() if d["kind"] == "question"]
        assert asked, "quitting with unsaved changes did not ask"
        assert win.isVisible(), "Cancel on the unsaved-changes question still closed the window"
    finally:
        env.dialogs.title_answers = []
    assert not env.driver.errors()


def test_quit_closes_window(qapp, qa_data, tmp_path):
    """file.quit on a clean project closes the window without errors."""
    from conftest import _new_window

    trap = H.ErrorTrap(H.OFFSCREEN_IGNORE).install()
    try:
        win = _new_window()
        win.show()
        H.settle(20)
        win.reg["file.quit"].trigger()
        H.settle(50)
        assert not win.isVisible()
        assert not trap.take()
    finally:
        trap.uninstall()


# -------------------------------------------------------------------- menus


def test_every_menu_entry(env):
    """Entries that are not registered actions (panel toggles, layouts, recent files...)."""
    env.reset()
    win = env.win
    reg = set(map(id, win.reg.actions.values()))
    entries = [(p, a) for p, a in H.walk_menus(win.menuBar()) if not p.endswith("/")]
    assert entries
    failures = []
    for path, act in entries:
        try:
            name = act.objectName()
        except RuntimeError:            # a dynamic entry, rebuilt since: found again below
            name = ""
        if id(act) in reg or name in win.reg.actions:
            continue            # a registered action, or an entry with 3DE's wording for one: swept as actions
        env.reset()
        # re-find the entry (dynamic menus are rebuilt when shown)
        fresh = dict(H.walk_menus(win.menuBar())).get(path)
        if fresh is None or not shiboken6.isValid(fresh) or not fresh.isEnabled():
            env.driver.report.add(H.Check("menu", path, "skip", "disabled or gone"))
            continue
        checkable, was = fresh.isCheckable(), fresh.isChecked()
        c = env.driver.run("menu", path, fresh.trigger)
        grp = fresh.actionGroup() if checkable and shiboken6.isValid(fresh) else None
        radio_on = grp is not None and grp.isExclusive() and was     # picking the picked choice again
        if checkable and shiboken6.isValid(fresh) and not radio_on:
            if fresh.isChecked() == was:
                c.status, c.detail = "fail", (c.detail + "\ncheckable entry did not toggle").strip()
            env.driver.run("menu", path + " (toggle back)", fresh.trigger)
        if c.status == "fail":
            failures.append(c)
    assert not failures, _fail_text(failures)


def test_actions_are_reachable(env):
    """Every registered action appears in a menu, a toolbar or a context menu."""
    win = env.win
    in_menus = {id(a) for _p, a in H.walk_menus(win.menuBar())}
    for tb in win.findChildren(QToolBar):
        in_menus |= {id(a) for a in tb.actions()}
    in_menus |= {id(a) for a in (win.browser.context_actions or []) if a is not None}
    missing = sorted(aid for aid, a in win.reg.actions.items() if id(a) not in in_menus)
    status = "warn" if missing else "pass"
    env.driver.report.add(H.Check("coverage", "actions reachable from menus", status,
                                  "hotkey-only actions: " + ", ".join(missing)))
    empty = [a.text().replace("&", "") for a in win.menuBar().actions()
             if a.menu() is not None and not [x for x in a.menu().actions() if not x.isSeparator()]]
    env.driver.report.add(H.Check("coverage", "no empty top-level menu", "warn" if empty else "pass",
                                  "empty: " + ", ".join(empty)))


# ------------------------------------------------------------------ hotkeys


def test_no_duplicate_hotkeys(env):
    reg = env.win.reg
    clashes = reg.hotkeys.conflicts(list(reg.actions))
    from rexjaw.core.config import hotkey_scope

    by_window = {}
    for aid, a in reg.actions.items():
        k = a.shortcut().toString()
        if k:      # the same keys may be used once per place (the mouse picks)
            by_window.setdefault((k.lower(), hotkey_scope(aid)), []).append(aid)
    real = {k: v for k, v in by_window.items() if len(v) > 1}
    assert not clashes and not real, f"duplicate hotkeys: {clashes or real}"


def _shortcut_targets(env):
    win = env.win
    return {aid: a for aid, a in win.reg.actions.items() if not a.shortcut().isEmpty()}


def test_hotkeys_reach_their_action(env):
    env.reset()
    win = env.win
    acts = _shortcut_targets(env)
    # keys shared by actions of different places reach one dispatcher shortcut,
    # which picks the action of the place under the mouse (rexjaw.ui.actions)
    shared = {a for ids in win.reg.shared.values() for a in ids}
    acts = {k: v for k, v in acts.items() if k not in shared}
    acts.update({f"dispatch:{k}": sc for k, sc in win.reg.dispatchers.items()})
    spy = H.ShortcutSpy(acts)
    bad = []
    try:
        target = win.viewport if win.viewport.isVisible() else win
        win.activateWindow()
        QTest.qWaitForWindowActive(win, 1000)
        for aid, a in sorted(acts.items()):
            if not a.isEnabled():
                env.driver.report.add(H.Check("hotkey", aid, "skip", "action disabled in this state"))
                continue
            spy.reset()
            target.setFocus()
            H.settle()
            seq = a.key() if aid.startswith("dispatch:") else a.shortcut()
            H.send_shortcut(target, seq)
            H.settle()
            if spy.ambiguous[aid]:
                bad.append(f"{aid} ({seq.toString()}): ambiguous")
            elif spy.hits[aid] != 1:
                others = [k for k, v in spy.hits.items() if v]
                bad.append(f"{aid} ({seq.toString()}): fired {spy.hits[aid]}x, went to {others}")
    finally:
        spy.remove()
    for b in bad:
        env.driver.report.add(H.Check("hotkey", b.split(" ")[0], "fail", b))
    assert not bad, "\n".join(bad)


def test_hotkeys_do_not_fire_while_typing(env):
    """Single-key hotkeys must not steal keys from text and number fields."""
    env.reset()
    win = env.win
    def types_text(a):
        kc = a.shortcut()[0]
        if kc.keyboardModifiers() & (Qt.ControlModifier | Qt.AltModifier):
            return False
        return not (Qt.Key_F1 <= kc.key() <= Qt.Key_F35)   # function keys type nothing

    acts = {k: a for k, a in _shortcut_targets(env).items() if types_text(a)}
    spy = H.ShortcutSpy(acts)
    fields = [("Footage path", win.footage.path), ("Frame box", win.playback_bar.frame_box)]
    bad = []
    try:
        for label, field in fields:
            for aid, a in sorted(acts.items()):
                win.dock_footage.show()
                win.dock_footage.raise_()
                spy.reset()
                field.setFocus()
                H.settle()
                if not field.hasFocus():
                    continue
                H.send_shortcut(field, a.shortcut())
                H.settle()
                if spy.hits[aid] or spy.ambiguous[aid]:
                    bad.append(f"{a.shortcut().toString()} typed in {label} triggered {aid}")
    finally:
        spy.remove()
        env.reset()
    for b in bad:
        env.driver.report.add(H.Check("hotkey", "typing", "fail", b))
    assert not bad, "\n".join(bad)


# -------------------------------------------------------------------- docks


def test_dock_controls(env, dock_name):
    env.reset()
    win = env.win
    dock = next(d for d in win.docks if d.objectName() == dock_name)
    dock.setFloating(False)
    dock.show()
    dock.raise_()
    H.settle(20)
    root = getattr(dock, "panel", None) or dock.widget()
    n0 = len(env.driver.report.checks)
    hang = HANG_BUTTONS.get(dock_name, ())

    def skip(w):
        return getattr(w, "text", None) is not None and callable(w.text) and w.text() in hang

    n = H.sweep_widget_tree(env.driver, root, f"dock {dock_name}", skip=skip, limit=300)
    env.wait_idle()
    # widgets rebuilt by the first pass (tables, attribute rows) get a second pass
    if shiboken6.isValid(root):
        n += H.sweep_widget_tree(env.driver, root, f"dock {dock_name} (pass 2)", skip=skip, limit=100)
    for label in hang:
        env.driver.report.add(H.Check(f"dock {dock_name}", label, "fail", "not run, hangs the app"))
    env.wait_idle()
    if n == 0 and shiboken6.isValid(root):
        # custom-painted panels (timeline, pattern zoom, track strip): mouse gestures
        w_, h_ = max(root.width(), 40), max(root.height(), 20)
        gestures = [
            ("click centre", lambda: QTest.mouseClick(root, Qt.LeftButton, Qt.NoModifier, QPoint(w_ // 2, h_ // 2))),
            ("left drag", lambda: H.drag(root, Qt.LeftButton, QPoint(w_ // 3, h_ // 2), QPoint(2 * w_ // 3, h_ // 2))),
            ("right drag", lambda: H.drag(root, Qt.RightButton, QPoint(w_ // 3, h_ // 3), QPoint(w_ // 2, h_ // 3))),
            ("ctrl drag", lambda: H.drag(root, Qt.LeftButton, QPoint(w_ // 4, h_ // 4), QPoint(w_ // 2, h_ // 4),
                                         Qt.ControlModifier)),
            ("double click", lambda: QTest.mouseDClick(root, Qt.LeftButton, Qt.NoModifier, QPoint(w_ // 2, h_ // 3))),
            ("wheel", lambda: H.wheel(root, QPointF(w_ / 2, h_ / 2), 1)),
        ]
        for label, fn in gestures:
            env.driver.run(f"dock {dock_name}", label, fn)
            n += 1
        env.wait_idle()
    checks = env.driver.report.checks[n0:]
    assert n > 0 or dock_name in ("dock.log",), f"{dock_name}: no controls found"
    assert not any(c.status == "fail" for c in checks), _fail_text(checks)


def test_attribute_editor_every_kind(env):
    env.reset()
    win = env.win
    p = win.session.project
    nodes = [p, p.lenses[0], p.cameras[0], p.groups[0], p.groups[1], p.groups[0].points[0]]
    checks0 = len(env.driver.report.checks)
    for node in nodes:
        env.reset(select_point=False)
        node = win.session.project.try_find(node.id)
        win.dock_attrs.show()
        win.dock_attrs.raise_()
        win.browser.select([node.id])
        H.settle()
        assert win.attrs.title.text() == node.name
        H.sweep_widget_tree(env.driver, win.attrs, f"attributes {node.KIND}", limit=80)
    # multi-selection: one edit, one undo step, all nodes
    env.reset(select_point=False)
    pts = win.session.project.groups[0].points[:2]
    win.browser.select([q.id for q in pts])
    H.settle()
    fld = win.attrs.fields["weight"].widget
    c = env.driver.run("attributes", "multi-select weight",
                       lambda: (fld.setValue(3.0), fld.editingFinished.emit()), expect_change=True)
    assert all(q.weight == 3.0 for q in pts) and c.status != "fail"
    checks = env.driver.report.checks[checks0:]
    assert not any(x.status == "fail" for x in checks), _fail_text(checks)


def test_toolbar_and_playback_bar(env):
    env.reset()
    win = env.win
    n0 = len(env.driver.report.checks)
    for tb in win.findChildren(QToolBar):
        if tb.isVisible():
            H.sweep_widget_tree(env.driver, tb, f"toolbar {tb.objectName()}", limit=60)
    H.sweep_widget_tree(env.driver, win.playback_bar, "playback bar", limit=60)
    checks = env.driver.report.checks[n0:]
    assert not any(c.status == "fail" for c in checks), _fail_text(checks)


def test_layouts_switch(env):
    env.reset()
    win = env.win
    names = [win.layout_combo.itemText(i) for i in range(win.layout_combo.count())]
    assert {"Tracking", "Solving", "Lineup"} <= set(names)
    for n in names:
        c = env.driver.run("layout", n, lambda n=n: win.apply_layout(n))
        assert c.status != "fail", c.detail
        assert win.layout_combo.currentText() == n
    # the browser stays in every environment; only Solving shows the log
    win.apply_layout("Lineup")
    assert not win.dock_browser.isHidden() and win.dock_log.isHidden()
    win.apply_layout("Solving")
    assert not win.dock_log.isHidden()


# ----------------------------------------------------------------- viewport


def _wait_plate(env, timeout=60.0):
    import time

    t0 = time.perf_counter()
    while env.win.viewport._image is None and time.perf_counter() - t0 < timeout:
        H.settle(20)
    return env.win.viewport._image is not None


def test_viewport_navigation(env):
    env.reset()
    win = env.win
    m = QApplication.activeModalWidget()
    assert m is None, f"a modal window was left open: {type(m).__name__} '{m.windowTitle()}'"
    vp = win.viewport
    win.apply_layout("Tracking")
    assert vp.isVisible(), "the 2D viewport is not visible in the Tracking layout"
    assert _wait_plate(env), "plate never arrived in the viewport"
    xf = vp.xf
    c = QPointF(vp.width() / 2, vp.height() / 2)
    win.reg["view.fit"].trigger()
    H.settle(200)            # the plate may arrive and refit after the first fit
    win.reg["view.fit"].trigger()
    H.settle(50)
    z0 = xf.zoom
    H.wheel(vp, c, -1)       # out: the small fixture plate fits close to the maximum zoom
    assert xf.zoom == pytest.approx(z0 / 1.2, rel=1e-6), "wheel did not zoom by 1/1.2"
    cx0 = xf.cx
    H.drag(vp, Qt.MiddleButton, QPoint(100, 100), QPoint(140, 100))
    assert xf.cx == pytest.approx(cx0 - 40 / xf.sx, rel=1e-4), "middle-drag pan is wrong"
    cx1 = xf.cx
    H.drag(vp, Qt.LeftButton, QPoint(100, 100), QPoint(60, 100), Qt.AltModifier)
    assert xf.cx == cx1, "Alt+left selects points; it must not pan"
    z1 = xf.zoom
    H.drag(vp, Qt.RightButton, QPoint(100, 100), QPoint(150, 100), Qt.AltModifier)
    assert xf.zoom > z1, "Alt+right drag did not zoom in"
    H.drag(vp, Qt.LeftButton, QPoint(50, 50), QPoint(120, 90), Qt.ShiftModifier)
    assert vp.roi is not None and vp.roi.width() > 2, "Shift-drag did not draw a region box"
    from PySide6.QtTest import QTest

    QTest.mouseDClick(vp, Qt.MiddleButton, Qt.NoModifier, QPoint(80, 80))
    xf2 = (xf.cx, xf.cy)
    assert xf2 == pytest.approx((xf.img_w / 2, xf.img_h / 2)), "middle double-click did not fit"
    win.reg["view.one_to_one"].trigger()
    assert xf.zoom == pytest.approx(1.0)
    QTest.mouseMove(vp, QPoint(int(vp.width() / 2), int(vp.height() / 2)))
    H.settle()
    assert "x " in win.status_pixel.text(), "no pixel read-out in the status bar on hover"
    assert not env.driver.errors()


def test_viewport_tool_and_overlay_errors_are_contained(env):
    """A failing extension tool or overlay is logged, never crashes the viewport."""
    env.reset()
    vp = env.win.viewport

    class Boom:
        def press(self, *a):
            raise RuntimeError("qa tool boom")

    def bad_overlay(*a):
        raise RuntimeError("qa overlay boom")

    old_tool = vp.tool
    vp.overlays.append(bad_overlay)
    vp.set_tool(Boom())
    try:
        H.drag(vp, Qt.LeftButton, QPoint(60, 60), QPoint(61, 61))
        vp.repaint()
        H.settle()
        errs = env.driver.errors()
        assert any("qa tool boom" in e for e in errs)
    finally:
        vp.overlays.remove(bad_overlay)
        vp.set_tool(old_tool)
        env.driver.errors()


# ---------------------------------------------------------------- browser


def test_browser_rename_context_menu_and_delete_key(env):
    env.reset()
    win = env.win
    b = win.browser
    win.apply_layout("Tracking")
    win.dock_browser.show()
    win.dock_browser.raise_()
    H.settle(50)
    pt = win.session.project.groups[0].points[0]
    item = next(i for i in b._iter_items() if i.data(0, Qt.UserRole + 1) == pt.id)
    c = env.driver.run("browser", "rename point", lambda: item.setText(0, "QA renamed"), expect_change=True)
    assert c.status != "fail", c.detail
    assert win.session.find(pt.id).name == "QA renamed"
    env.dialogs.take()
    b.tree.customContextMenuRequested.emit(QPoint(5, 5))
    menus = [d for d in env.dialogs.take() if d["kind"] == "menu"]
    assert menus and "Delete Selected" in menus[0]["items"]
    env.reset()
    win.dock_browser.show()
    win.dock_browser.raise_()
    b.select([win.session.project.groups[1].points[0].id])
    b.tree.setFocus()
    from PySide6.QtTest import QTest

    n = sum(len(g.points) for g in win.session.project.groups)
    c = env.driver.run("browser", "Delete key", lambda: QTest.keyClick(b.tree, Qt.Key_Delete), expect_change=True)
    assert c.status != "fail", c.detail
    assert sum(len(g.points) for g in win.session.project.groups) == n - 1


# ------------------------------------------------------------ files & dialogs


def test_file_new_open_save_recent(env, tmp_path):
    from PySide6.QtWidgets import QMessageBox

    win = env.win
    env.reset()
    s = win.session
    s.set_attr(s.project.cameras[0].id, "fps", 30.0)
    env.dialogs.title_answers = [(r"unsaved", QMessageBox.Cancel)]
    win.reg["file.new"].trigger()
    assert s.project.cameras, "Cancel on the unsaved question still made a new project"
    env.dialogs.title_answers = []
    win.reg["file.new"].trigger()
    assert not s.project.cameras and not s.dirty
    env.reset()
    win.reg["file.save_as"].trigger()
    saved = env.dialogs.saved_files[-1]
    assert saved.exists() and "*" not in win.windowTitle()
    s.set_attr(s.project.cameras[0].id, "fps", 31.0)
    win.reg["file.save"].trigger()
    assert json.loads(saved.read_text())["project"]["cameras"][0]["fps"] == 31.0
    win._fill_recent()
    assert any(str(saved.resolve()) == a.text() for a in win.recent_menu.actions())
    assert not env.driver.errors()


@pytest.mark.parametrize("content,label", [
    ("[]", "top-level JSON list"),
    ('{"format": "rexjaw-project", "project": null}', "null project"),
    ('{"format": "rexjaw-project", "project": {"cameras": [{"fps": -5}]}}', "invalid value"),
    ('{"format": "rexjaw-project", "project": {"cameras": "abc"}}', "wrong type"),
    ("\x00\x01garbage", "binary garbage"),
    ("{}", "not a project"),
])
def test_open_malformed_project_is_reported(env, tmp_path, content, label):
    env.reset()
    path = tmp_path / "bad.rjt"
    path.write_text(content, encoding="utf-8")
    c = env.driver.run("file", f"open malformed project ({label})", lambda: env.win.file_open(str(path)),
                       check_undo=False)
    crit = [d for d in c.dialogs if d["kind"] == "critical"]
    assert c.status != "fail", c.detail
    assert crit, "no 'Could not open project' message for a malformed file"


def test_open_recent_missing_file(env, tmp_path):
    env.reset()
    win = env.win
    gone = tmp_path / "gone.rjt"
    win.prefs.add_recent(str(gone))
    win._fill_recent()
    act = next(a for a in win.recent_menu.actions() if a.text() == str(gone))
    c = env.driver.run("file", "open a recent file that was deleted", act.trigger, check_undo=False)
    assert c.status != "fail", c.detail


def test_preferences_dialog_applies(env):
    from rexjaw.ui.dialogs import PreferencesDialog

    env.reset()
    win = env.win

    def handler(dlg):
        dlg.units.setCurrentText("m")
        dlg.cache.setValue(1024)
        dlg.autosave.setChecked(False)
        return 1

    env.dialogs.dialog_handlers["PreferencesDialog"] = handler
    try:
        c = env.driver.run("dialog", "Preferences OK", win.reg["edit.preferences"].trigger, check_undo=False)
    finally:
        env.dialogs.dialog_handlers.pop("PreferencesDialog")
    assert c.status != "fail", c.detail
    assert win.prefs.units == "m" and win.prefs.cache_mb == 1024 and not win.prefs.autosave_enabled
    assert win.plates.cache.max_bytes == 1024 * 1024 * 1024
    assert not win.autosave_timer.isActive()
    assert PreferencesDialog  # imported for the class name above


def test_hotkey_editor(env):
    env.reset()
    win = env.win
    state = {}

    def handler(dlg):
        dlg.filter.setText("fit")
        state["rows"] = sum(not dlg.table.isRowHidden(r) for r in range(dlg.table.rowCount()))
        dlg.filter.setText("")
        dlg.edits["view.fit"].setKeySequence(QKeySequence("Ctrl+Alt+9"))
        dlg._export()
        state["export"] = env.dialogs.saved_files[-1]
        return 1

    env.dialogs.dialog_handlers["HotkeyEditor"] = handler
    try:
        c = env.driver.run("dialog", "Hotkeys OK", win.reg["window.hotkeys"].trigger, check_undo=False)
    finally:
        env.dialogs.dialog_handlers.pop("HotkeyEditor")
    assert c.status != "fail", c.detail
    assert 1 <= state["rows"] < len(win.reg.actions)
    assert win.reg["view.fit"].shortcut().toString() == "Ctrl+Alt+9"
    exported = json.loads(state["export"].read_text())
    assert set(exported) == set(win.reg.actions)
    win.reg.hotkeys.reset()
    win.reg.hotkeys.save()
    win.reg.apply_all()


def test_hotkey_editor_import_bad_file(env):
    env.reset()
    win = env.win
    env.dialogs.file_answers.insert(0, (r"hotkey", str(env.data["hotkeys_bad"])))

    def handler(dlg):
        dlg._import()
        return 0

    env.dialogs.dialog_handlers["HotkeyEditor"] = handler
    try:
        c = env.driver.run("dialog", "Hotkeys > Import a broken file", win.reg["window.hotkeys"].trigger,
                           check_undo=False)
    finally:
        env.dialogs.dialog_handlers.pop("HotkeyEditor")
        env.dialogs.file_answers.pop(0)
    assert c.status != "fail", c.detail


def test_hotkey_editor_conflict_is_not_accepted_silently(env):
    """OK with a clash: either refused, or both shortcuts still work. A dead key is a defect."""
    env.reset()
    win = env.win

    state = {}

    def handler(dlg):
        dlg.edits["view.fit"].setKeySequence(QKeySequence("Ctrl+Alt+8"))
        dlg.edits["view.one_to_one"].setKeySequence(QKeySequence("Ctrl+Alt+8"))
        dlg.accept()                 # the dialog's own OK handling (may refuse)
        state["accepted"] = dlg.result() == 1
        return dlg.result()

    env.dialogs.dialog_handlers["HotkeyEditor"] = handler
    try:
        win.reg["window.hotkeys"].trigger()
        H.settle()
        acts = {k: win.reg[k] for k in ("view.fit", "view.one_to_one")}
        spy = H.ShortcutSpy(acts)
        win.viewport.setFocus()
        H.send_shortcut(win.viewport, QKeySequence("Ctrl+Alt+8"))
        H.settle()
        spy.remove()
        dead = sum(spy.hits.values()) == 0
    finally:
        env.dialogs.dialog_handlers.pop("HotkeyEditor")
        win.reg.hotkeys.reset()
        win.reg.hotkeys.save()
        win.reg.apply_all()
    if not state.get("accepted"):
        return                       # refused on OK: fine
    assert not dead, "the hotkey editor accepted a clashing shortcut and now neither action fires"


def test_window_fits_1080p(env):
    """The main window must fit a 1920x1080 screen with every built-in layout."""
    win = env.win
    worst = (0, 0)
    for n in ("Overview", "Tracking", "Lens", "Solving", "Curves", "Orientation", "Lineup"):
        win.apply_layout(n)
        H.settle(20)
        m = win.minimumSizeHint()
        worst = (max(worst[0], m.width()), max(worst[1], m.height()))
    env.driver.report.add(H.Check("window", "minimum size", "pass" if worst[0] <= 1920 and worst[1] <= 1040
                                  else "fail", f"minimum {worst[0]}x{worst[1]} (offscreen font metrics)"))
    assert worst[0] <= 1920 and worst[1] <= 1040, f"window minimum size {worst} does not fit 1920x1080"


def test_frame_box_shows_clamped_frame(env):
    """Typing a frame past the range must show the frame actually displayed."""
    env.reset()
    bar = env.win.playback_bar
    env.win.playback.seek(env.win.playback.last)
    bar.frame_box.setValue(999999)
    H.settle()
    assert bar.frame_box.value() == env.win.playback.frame, \
        f"frame box shows {bar.frame_box.value()} while frame {env.win.playback.frame} is displayed"


def test_in_out_survives_edits(env):
    env.reset()
    win = env.win
    win.playback.set_range(1003, 1008)       # Playback > Adjust Playback Range (3DE deck has no in / out boxes)
    win.session.set_attr(win.session.project.lenses[0].id, "focal_mm", 40.0)
    H.settle()
    assert (win.playback.first, win.playback.last) == (1003, 1008)
