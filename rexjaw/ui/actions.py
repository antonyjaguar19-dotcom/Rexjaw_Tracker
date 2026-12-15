"""Registry of every user action, so menus, toolbars and the hotkey editor share one list.

Hotkeys belong to a place (``rexjaw.core.config.hotkey_scope``), as in 3DE
where a shortcut belongs to the window whose menu holds it: the same keys may
be given to one action per place. Keys used once are plain Qt shortcuts. Keys
shared by several actions are taken by one dispatcher shortcut each, which
runs the action of the place under the mouse (innermost first), else the
global one, else the one of the place with keyboard focus. The actions keep
the keys (shown in menus) with a widget context, so they do not fight.

A widget says which place it is by ``setProperty("hotkey_scope", "curves")``
or a ``hotkey_scope()`` method (the view panes, whose content changes); a
panel header counts as the panel.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QDockWidget, QWidget

from rexjaw.core.config import ACTION_SCOPES, HOTKEY_SCOPES, Hotkeys, hotkey_scope


def _own_scope(w: QWidget) -> str:
    fn = getattr(w, "hotkey_scope", None)
    s = fn() if callable(fn) else w.property("hotkey_scope")
    if not s and isinstance(w, QDockWidget):          # its header: the panel inside
        inner = getattr(w, "panel", None) or w.widget()
        if inner is not None:
            s = inner.property("hotkey_scope")
    return s if isinstance(s, str) else ""


def scopes_of(w: QWidget | None) -> list[str]:
    """Places a widget lies in, innermost first."""
    out: list[str] = []
    while w is not None:
        s = _own_scope(w)
        if s and s not in out:
            out.append(s)
        w = w.parentWidget()
    return out


def scopes_under_mouse() -> list[str]:
    return scopes_of(QApplication.widgetAt(QCursor.pos()))


class ActionRegistry:
    def __init__(self, parent: QWidget, hotkeys: Hotkeys):
        self.parent = parent
        self.hotkeys = hotkeys
        self.actions: dict[str, QAction] = {}
        # shortcuts taken by the application itself (menu-bar mnemonics), set by the main window
        self.reserved: dict[str, str] = {}
        self.dispatchers: dict[str, QShortcut] = {}   # lower-case keys -> shortcut, for shared keys
        self.shared: dict[str, list[str]] = {}         # lower-case keys -> action ids sharing them
        self.before: Callable[[], None] | None = None  # called before every action, set by the main window

    def conflicts(self) -> dict[str, list[str]]:
        return self.hotkeys.conflicts(list(self.actions), self.reserved)

    def add(self, action_id: str, text: str, slot: Callable[[], None], tip: str = "",
            default: str = "", scope: str | None = None) -> QAction:
        """Register an action. `default` = its default shortcut (extensions use this);
        `scope` = where its hotkey works (a HOTKEY_SCOPES key; default from its id)."""
        if default:
            from rexjaw.core.config import DEFAULT_HOTKEYS

            DEFAULT_HOTKEYS.setdefault(action_id, default)
        if scope is not None:
            ACTION_SCOPES[action_id] = scope
        if action_id in self.actions:
            raise ValueError(f"action {action_id!r} is already registered")
        act = QAction(text, self.parent)
        act.setObjectName(action_id)
        act.setStatusTip(tip or text.replace("&", ""))
        act.triggered.connect(lambda _checked=False: self._run(slot))
        self.parent.addAction(act)  # shortcuts work even when a menu is hidden
        self.actions[action_id] = act
        self._apply(action_id)
        return act

    def _run(self, slot: Callable[[], None]) -> None:
        if self.before is not None:
            self.before()
        slot()

    def alias(self, action_id: str, default: str) -> QAction:
        """A second shortcut for an action, listed on its own in the hotkey editor."""
        act = self.actions[action_id]
        return self.add(f"{action_id}.2", f"{self.label(action_id)} (Second Shortcut)", act.trigger,
                        default=default)

    def __getitem__(self, action_id: str) -> QAction:
        return self.actions[action_id]

    def scope(self, action_id: str) -> str:
        return hotkey_scope(action_id)

    def scope_label(self, action_id: str) -> str:
        s = hotkey_scope(action_id)
        return HOTKEY_SCOPES.get(s, s)

    def _apply(self, action_id: str) -> None:
        key = self.hotkeys.get(action_id).lower()
        if key and (key in self.shared or any(a != action_id and self.hotkeys.get(a).lower() == key
                                              for a in self.actions)):
            self.apply_all()          # the keys are (now) shared: dispatch them
            return
        act = self.actions[action_id]
        act.setShortcut(QKeySequence(self.hotkeys.get(action_id)))
        act.setShortcutContext(Qt.WindowShortcut)

    def apply_all(self) -> None:
        self.shared = self.hotkeys.shared(list(self.actions))
        in_shared = {a for ids in self.shared.values() for a in ids}
        for aid, act in self.actions.items():
            act.setShortcut(QKeySequence(self.hotkeys.get(aid)))
            # shared keys: shown in the menus, fired only through the dispatcher
            act.setShortcutContext(Qt.WidgetShortcut if aid in in_shared else Qt.WindowShortcut)
        for key in list(self.dispatchers):
            if key not in self.shared:
                sc = self.dispatchers.pop(key)
                sc.setEnabled(False)
                sc.setParent(None)
                sc.deleteLater()
        for key, ids in self.shared.items():
            if key not in self.dispatchers:
                sc = QShortcut(QKeySequence(self.hotkeys.get(ids[0])), self.parent)
                sc.setContext(Qt.WindowShortcut)
                sc.activated.connect(lambda k=key: self.dispatch(k))
                self.dispatchers[key] = sc

    def pick(self, key: str, under_mouse: list[str] | None = None,
             focus: list[str] | None = None) -> str | None:
        """The action that shared `key` runs: the one of the place under the
        mouse, else the global one, else the one of the place with focus."""
        ids = self.shared.get(key.lower(), [])
        by_scope: dict[str, str] = {}
        for a in ids:
            by_scope.setdefault(hotkey_scope(a), a)
        if under_mouse is None:
            under_mouse = scopes_under_mouse()
        for s in under_mouse:
            if s in by_scope:
                return by_scope[s]
        if "" in by_scope:
            return by_scope[""]
        if focus is None:
            focus = scopes_of(QApplication.focusWidget())
        for s in focus:
            if s in by_scope:
                return by_scope[s]
        return None

    def dispatch(self, key: str) -> None:
        if key.lower() == "ctrl+a":
            from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit

            focus = QApplication.focusWidget()
            under = QApplication.widgetAt(QCursor.pos())
            txt = (QLineEdit, QAbstractSpinBox, QPlainTextEdit, QTextEdit)
            target = focus if isinstance(focus, txt) and (under is None or isinstance(under, txt) or under is focus) else None
            if isinstance(target, QAbstractSpinBox):
                target = target.lineEdit()
            if target is not None and hasattr(target, "selectAll"):
                target.selectAll()
                return
        aid = self.pick(key)
        if aid is not None:
            self.actions[aid].trigger()
            return
        ids = self.shared.get(key, [])
        places = sorted({self.scope_label(a) for a in ids})
        bar = getattr(self.parent, "statusBar", None)
        if callable(bar) and places:
            bar().showMessage(f"{self.hotkeys.get(ids[0])}: move the mouse over the "
                              + " or the ".join(places), 4000)

    def label(self, action_id: str) -> str:
        base = self.actions[action_id].text().split("\t", 1)[0]
        return base.replace("&&", "\0").replace("&", "").replace("\0", "&")
