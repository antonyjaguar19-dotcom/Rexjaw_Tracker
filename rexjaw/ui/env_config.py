"""Environments > Configure Environments..., laid out as 3DEqualizer's window:
the environments in a list, a name field under it and the buttons to add,
delete, load and save them, and to make one the environment RexJaw starts in
(marked ``(STARTUP)``).

An environment here is a window layout: which panels are open, where, and how
big. The built-in ones can be saved over and put back (Delete resets them).
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from rexjaw.ui.environments import BY_NAME
from rexjaw.ui.layouts import BUILT_IN

STARTUP = " (STARTUP)"


class EnvironmentsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Configure Environments")
        self.win = window
        self.list = QListWidget()
        self.name = QLineEdit()
        self.name.setPlaceholderText("")
        self.buttons: dict[str, QPushButton] = {}
        row = QHBoxLayout()
        row.setSpacing(2)
        for key, text, tip, slot in (
                ("add", "Add", "A new environment from the window as it is now", self.add),
                ("delete", "Delete", "Delete it (a built-in one goes back to its standard layout)", self.delete),
                ("load", "Load", "Switch to it", self.load),
                ("save", "Save", "Store the window as it is now in it", self.save),
                ("startup", "Make Startup", "RexJaw starts in it", self.make_startup)):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            self.buttons[key] = b
            row.addWidget(b)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name"))
        name_row.addWidget(self.name, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.list, 1)
        lay.addLayout(name_row)
        lay.addLayout(row)
        self.resize(340, 540)
        self.list.currentItemChanged.connect(self._picked)
        self.list.itemDoubleClicked.connect(lambda _i: self.load())
        self.fill()

    # ------------------------------------------------------------------ list

    def label(self, name: str) -> str:
        env = BY_NAME.get(name)
        return env.label if env is not None else name

    def fill(self, keep: str = "") -> None:
        keep = keep or self.current() or getattr(self.win, "environment", "")
        start = self.win.prefs.startup_environment
        self.list.clear()
        for n in self.win.layouts.names():
            if n.startswith("__"):
                continue
            it = QListWidgetItem(self.label(n) + (STARTUP if n == start else ""))
            it.setData(Qt.UserRole, n)
            self.list.addItem(it)
            if n == keep:
                self.list.setCurrentItem(it)

    def current(self) -> str:
        it = self.list.currentItem()
        return it.data(Qt.UserRole) if it is not None else ""

    def _picked(self, it, _old=None) -> None:
        if it is not None:
            self.name.setText(self.label(it.data(Qt.UserRole)))
            self.buttons["delete"].setToolTip("Put it back to its standard layout" if it.data(Qt.UserRole) in BUILT_IN
                                              else "Delete it")

    # --------------------------------------------------------------- actions

    def _named(self) -> str:
        text = self.name.text().strip()
        for n in BUILT_IN:                     # the label of a built-in one means that one
            if text == self.label(n):
                return n
        return text

    def add(self) -> None:
        name = self._named()
        if not name or name.startswith("__"):
            return
        if name in self.win.layouts.saved or name in BUILT_IN:
            if QMessageBox.question(self, "Add Environment", f"'{self.label(name)}' exists. Replace it?") \
                    != QMessageBox.Yes:
                return
        self.win.layouts.save_current(name)
        self.win._refresh_layout_combo()
        self.fill(name)

    def delete(self) -> None:
        name = self.current()
        if not name:
            return
        self.win.layouts.delete(name)
        if self.win.prefs.startup_environment == name and name not in BUILT_IN:
            self.win.prefs.startup_environment = ""
            self.win.prefs.save()
        self.win._refresh_layout_combo()
        if self.win.environment == name:
            self.win.apply_layout(name if name in BUILT_IN else "Tracking")
        self.fill()

    def load(self) -> None:
        if self.current():
            self.win.apply_layout(self.current())

    def save(self) -> None:
        if self.current():
            self.win.layouts.save_current(self.current())
            self.win.statusBar().showMessage(f"Environment {self.label(self.current())} saved", 4000)

    def make_startup(self) -> None:
        name = self.current()
        if name:
            p = self.win.prefs
            p.startup_environment = "" if p.startup_environment == name else name   # again: off
            p.save()
            self.fill(name)
