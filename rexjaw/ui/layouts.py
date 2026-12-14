"""Saved window layouts (which panels are open, where, and how big)."""
from __future__ import annotations

import base64
import json
import os
from typing import Callable

from PySide6.QtCore import QByteArray
from PySide6.QtWidgets import QMainWindow

from rexjaw.core.config import config_dir

BUILT_IN = ("Default", "Tracking", "Overview", "Tracking Only", "Autotracking", "Timeline", "Lens", "Motion Curves",
            "Orientation", "Lineup", "Solving")
STATE_VERSION = 6   # window states saved by an earlier arrangement no longer fit


class LayoutManager:
    """Named QMainWindow states, stored in <config>/layouts.json.

    Built-in layouts are produced by a function the main window supplies, so
    they always exist and can be restored even after the user overwrites them.
    """

    def __init__(self, window: QMainWindow, arrange_builtin: Callable[[str], None]):
        self.window = window
        self.arrange_builtin = arrange_builtin
        self.path = config_dir() / "layouts.json"
        self.saved: dict[str, str] = self._read()

    def _read(self) -> dict[str, str]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.get("layouts", {}).items()}
        except (OSError, ValueError):
            return {}

    def _write(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"layouts": self.saved}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def names(self) -> list[str]:
        extra = sorted(n for n in self.saved if n not in BUILT_IN)
        return list(BUILT_IN) + extra

    def apply(self, name: str) -> None:
        if self.restore(name):
            return
        if name in BUILT_IN:
            self.arrange_builtin(name)

    def restore(self, name: str) -> bool:
        """Restore a saved state; False when there is none or it is from the old UI."""
        state = self.saved.get(name)
        ok = bool(state) and self.window.restoreState(QByteArray(base64.b64decode(state)), STATE_VERSION)
        bar = getattr(self.window, "top_tool_bar", None)
        if ok and bar is not None:          # the look, not the saved layout, decides the top bar
            from rexjaw.ui import theme

            bar.setVisible(theme.modern())
        return ok

    def save_current(self, name: str) -> None:
        raw = bytes(self.window.saveState(STATE_VERSION).data())
        self.saved[name] = base64.b64encode(raw).decode("ascii")
        self._write()

    def delete(self, name: str) -> None:
        """Delete a user layout, or reset a built-in one to its default."""
        if self.saved.pop(name, None) is not None:
            self._write()
