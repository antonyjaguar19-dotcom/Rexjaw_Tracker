"""Registry of every user action, so menus, toolbars and the hotkey editor share one list."""
from __future__ import annotations

from typing import Callable

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QWidget

from rexjaw.core.config import Hotkeys


class ActionRegistry:
    def __init__(self, parent: QWidget, hotkeys: Hotkeys):
        self.parent = parent
        self.hotkeys = hotkeys
        self.actions: dict[str, QAction] = {}
        # shortcuts taken by the application itself (menu-bar mnemonics), set by the main window
        self.reserved: dict[str, str] = {}

    def conflicts(self) -> dict[str, list[str]]:
        return self.hotkeys.conflicts(list(self.actions), self.reserved)

    def add(self, action_id: str, text: str, slot: Callable[[], None], tip: str = "",
            default: str = "") -> QAction:
        """Register an action. `default` = its default shortcut (extensions use this)."""
        if default:
            from rexjaw.core.config import DEFAULT_HOTKEYS

            DEFAULT_HOTKEYS.setdefault(action_id, default)
        if action_id in self.actions:
            raise ValueError(f"action {action_id!r} is already registered")
        act = QAction(text, self.parent)
        act.setObjectName(action_id)
        act.setStatusTip(tip or text.replace("&", ""))
        act.triggered.connect(lambda _checked=False: slot())
        self.parent.addAction(act)  # shortcuts work even when a menu is hidden
        self.actions[action_id] = act
        self._apply(action_id)
        return act

    def __getitem__(self, action_id: str) -> QAction:
        return self.actions[action_id]

    def _apply(self, action_id: str) -> None:
        self.actions[action_id].setShortcut(QKeySequence(self.hotkeys.get(action_id)))

    def apply_all(self) -> None:
        for a in self.actions:
            self._apply(a)

    def label(self, action_id: str) -> str:
        return self.actions[action_id].text().replace("&", "")
