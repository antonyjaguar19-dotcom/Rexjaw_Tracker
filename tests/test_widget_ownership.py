"""No widget may be left for Python's garbage collector to delete.

The collector can start in the middle of a Qt call. A widget it deletes there
while Qt or PySide still holds its address ends the program (heap corruption,
0xc0000374). So every widget has a parent, the list of top-level widgets is
only made with the collector held, and a closed second window is deleted by Qt.
See rexjaw/ui/qt_safe.py.
"""
import ast
import gc
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

import shiboken6  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui import theme  # noqa: E402
from rexjaw.ui.qt_safe import collector_held, top_level_widgets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    from rexjaw.ui.viewport import set_default_gl_format

    if QApplication.instance() is None:
        set_default_gl_format()
    return QApplication.instance() or QApplication([])


@pytest.fixture(params=["rexjaw", "studio"])
def win(app, request):
    from rexjaw.ui.main_window import MainWindow

    theme.apply(app, request.param)
    w = MainWindow(Prefs(decode_processes=-1, ui_theme=request.param), Hotkeys())
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    theme.apply(app, theme.DEFAULT)


def _orphans(known: set[int]) -> list[str]:
    """Widgets without a parent that belong to Python, not counting `known` ones."""
    return [f"{type(w).__name__} {w.objectName()!r}" for w in top_level_widgets()
            if shiboken6.getCppPointer(w)[0] not in known and shiboken6.ownedByPython(w)]


def _addresses() -> set[int]:
    return {shiboken6.getCppPointer(w)[0] for w in top_level_widgets()}


def test_a_window_leaves_no_widget_without_a_parent(app):
    from rexjaw.ui.main_window import MainWindow

    for look in ("rexjaw", "studio"):
        theme.apply(app, look)
        known = _addresses()
        w = MainWindow(Prefs(decode_processes=-1, ui_theme=look), Hotkeys())
        try:
            w.show()
            app.processEvents()
            for env in ("Tracking", "Lineup", "Orientation", "Lens"):
                w.apply_layout(env)
                app.processEvents()
            known.add(shiboken6.getCppPointer(w)[0])          # the window itself: held by this test
            assert _orphans(known) == []
        finally:
            w.session.undo_stack.set_clean()
            w.close()
    theme.apply(app, theme.DEFAULT)


def test_the_collector_deletes_no_widget_of_an_open_window(win, app):
    win.open_help()
    win.reg["adjust.open"].trigger()
    app.processEvents()
    with collector_held():
        before = _addresses()
        gc.collect()                       # outside any Qt call: safe, and shows what it would take
        gone = before - _addresses()
    assert not gone


def test_a_closed_second_window_is_deleted_by_qt(win, app):
    w2 = win.open_new_window()
    app.processEvents()
    assert shiboken6.isValid(w2)
    w2.close()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not shiboken6.isValid(w2)
    win.session.add_camera("after")        # nothing still listens for the closed window
    win.session.undo()
    app.processEvents()
    assert win.isVisible()


def test_the_collector_waits_while_widgets_are_listed(app):
    ran = []
    old = gc.get_threshold()

    def note(phase, _info):
        ran.append(phase)

    parent = QWidget()
    kids = [QWidget(parent) for _ in range(50)]
    gc.callbacks.append(note)
    gc.set_threshold(1, 1, 1)              # a collection at nearly every allocation
    try:
        with collector_held():
            ran.clear()
            listed = app.topLevelWidgets()
            during = list(ran)
        assert during == []
        assert any(w is parent for w in listed) and kids
        assert gc.isenabled()
    finally:
        gc.callbacks.remove(note)
        gc.set_threshold(*old)


def test_collector_held_restores_what_it_found():
    gc.disable()
    try:
        with collector_held():
            assert not gc.isenabled()
        assert not gc.isenabled()
    finally:
        gc.enable()
    with pytest.raises(ValueError), collector_held():
        raise ValueError
    assert gc.isenabled()


def test_top_level_widgets_are_listed_in_one_place_only():
    """QApplication.topLevelWidgets() and its relatives are called nowhere else."""
    risky = {"topLevelWidgets", "allWidgets", "topLevelWindows", "allWindows"}
    found = []
    for folder in ("rexjaw", "tests", "tools"):
        for p in (ROOT / folder).rglob("*.py"):
            if p.name in ("qt_safe.py", Path(__file__).name):
                continue
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig"))):
                if isinstance(n, ast.Attribute) and n.attr in risky:
                    found.append(f"{p.relative_to(ROOT).as_posix()}:{n.lineno} {n.attr}")
    assert found == []
