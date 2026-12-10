"""Right click any button to give it a shortcut.

A button that stands for a registered action (a tool button whose default
action is one) defines that action's shortcut. Any other button becomes an
action of its own, ``button.<panel>.<label>``, whose shortcut clicks the button
where it is shown. These are saved in hotkeys.json with the rest, listed in
Windows > Hotkeys, and checked for clashes like every other shortcut.

Buttons that have their own right-click menu (control bar, environment tabs)
keep it; they already offer "Define Shortcut...".

A plain button ignores a right click, so Qt passes it on to the widgets that
hold the button; the filter sits on the main window and its panels only (not
on the whole application, which would run Python for every event).
"""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QAbstractButton, QApplication, QDockWidget, QMenu, QToolButton, QWidget

PREFIX = "button."


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _caption(btn: QAbstractButton) -> str:
    text = btn.text().replace("&", "").strip()
    if not text:
        text = (btn.toolTip() or "").split("\n")[0].split("  (")[0].strip()
    return text


def _scope(btn: QWidget) -> tuple[str, str]:
    """(id part, readable name) of the panel holding the button."""
    w = btn.parentWidget()
    while w is not None:
        if isinstance(w, QDockWidget):
            return w.objectName().removeprefix("dock."), w.windowTitle()
        w = w.parentWidget()
    top = btn.window()
    name = top.objectName() or type(top).__name__
    return _slug(name), top.windowTitle() or name


def button_id(btn: QAbstractButton) -> str | None:
    """Stable id of a button for its shortcut, or None when it has no caption."""
    cap = _caption(btn)
    if not cap or not _slug(cap):
        return None
    return f"{PREFIX}{_scope(btn)[0]}.{_slug(cap)}"


def button_label(btn: QAbstractButton) -> str:
    return f"{_scope(btn)[1]}: {_caption(btn)}"


class ButtonShortcuts(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.win = window
        # actions for saved button shortcuts work before the button is ever right-clicked
        for aid in list(window.reg.hotkeys.user):
            if aid.startswith(PREFIX):
                self._ensure(aid, aid[len(PREFIX):].replace("_", " ").replace(".", ": ", 1))

    # ---------------------------------------------------------------- actions

    def _ensure(self, aid: str, label: str):
        act = self.win.reg.actions.get(aid)
        if act is None:
            act = self.win.reg.add(aid, label, lambda a=aid: self.click(a))
        else:
            act.setText(label)
        return act

    def buttons(self, aid: str) -> list[QAbstractButton]:
        return [b for b in self.win.findChildren(QAbstractButton) if button_id(b) == aid]

    def click(self, aid: str) -> bool:
        """The shortcut of a button: click it where it is shown and enabled."""
        for b in self.buttons(aid):
            if b.isVisible() and b.isEnabled():
                b.click()
                return True
        self.win.statusBar().showMessage(f"{self.win.reg.label(aid)}: the button is not shown", 3000)
        return False

    def action_for(self, btn: QAbstractButton) -> str | None:
        """Action id a right click on this button defines the shortcut of."""
        if isinstance(btn, QToolButton) and btn.defaultAction() is not None:
            name = btn.defaultAction().objectName()
            if name in self.win.reg.actions:
                return name
        aid = button_id(btn)
        if aid is None:
            return None
        self._ensure(aid, button_label(btn))
        return aid

    # ------------------------------------------------------------ right click

    def watch(self, w: QWidget) -> None:
        w.installEventFilter(self)

    def eventFilter(self, obj, ev) -> bool:
        if ev.type() != QEvent.ContextMenu:
            return False
        try:
            pos = ev.globalPos()
            w = QApplication.widgetAt(pos)
            while w is not None and not isinstance(w, QAbstractButton):
                if w is obj:
                    return False
                w = w.parentWidget()
            if w is None or w.contextMenuPolicy() != Qt.DefaultContextMenu or not obj.isAncestorOf(w):
                return False
        except RuntimeError:        # the window is gone
            return False
        self.menu(w, pos)
        return True

    def menu(self, btn: QAbstractButton, pos) -> None:
        aid = self.action_for(btn)
        m = QMenu(btn)
        if aid is None:
            m.addAction("This button has no name to bind a shortcut to").setEnabled(False)
        else:
            key = self.win.reg[aid].shortcut().toString()
            m.addAction("Define Shortcut..." + (f"  ({key})" if key else ""),
                        lambda: QTimer.singleShot(0, lambda: self.win.define_shortcut(aid)))
            if key:
                m.addAction("Clear Shortcut", lambda: self.clear(aid))
        m.exec(pos)

    def clear(self, aid: str) -> None:
        reg = self.win.reg
        reg.hotkeys.set(aid, "")
        reg.hotkeys.save()
        reg.apply_all()


def install(window) -> ButtonShortcuts:
    bs = ButtonShortcuts(window)
    bs.watch(window)
    for d in window.docks:          # floating panels are windows of their own
        bs.watch(d)
    return bs
