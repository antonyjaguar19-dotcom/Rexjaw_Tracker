"""Lists of top-level widgets that are safe to build from Python.

``QApplication.topLevelWidgets()`` hands PySide a list of C++ pointers, which it
turns into Python objects one after the other. Doing so allocates, so Python's
garbage collector can start halfway. If the garbage holds a widget without a
parent, the collector deletes that widget and its popups while they are still
further down the list; PySide then wraps freed memory and Windows stops the
program (heap corruption 0xc0000374, or an access violation). Seen with PySide
6.12; ``tests/test_widget_ownership.py`` reproduces it without RexJaw.

Qt has the same weak spot inside: a new palette, font or style sheet walks a list
of all widgets and runs our ``changeEvent`` code on the way.

Two rules keep the app clear of it: give every widget a parent, and ask for
top-level widgets, or restyle the application, only with the collector held.
"""
from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import Iterator

from PySide6.QtWidgets import QApplication, QWidget


@contextmanager
def collector_held() -> Iterator[None]:
    """No garbage collection inside the ``with`` block (it only waits; nothing is lost)."""
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


def top_level_widgets() -> list[QWidget]:
    """``QApplication.topLevelWidgets()`` with the garbage collector held off."""
    app = QApplication.instance()
    if app is None:
        return []
    with collector_held():
        return app.topLevelWidgets()
