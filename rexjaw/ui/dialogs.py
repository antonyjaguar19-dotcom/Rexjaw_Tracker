"""Preferences window and hotkey editor."""
from __future__ import annotations

import json

from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.scene import UNITS
from rexjaw.ui.actions import ActionRegistry


class PreferencesDialog(QDialog):
    def __init__(self, prefs: Prefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.prefs = prefs
        self.units = QComboBox()
        self.units.addItems(list(UNITS))
        self.units.setCurrentText(prefs.units)
        self.cache = QSpinBox()
        self.cache.setRange(256, 1024 * 1024)
        self.cache.setSingleStep(512)
        self.cache.setSuffix(" MB")
        self.cache.setValue(prefs.cache_mb)
        self.autosave = QCheckBox("Enabled")
        self.autosave.setChecked(prefs.autosave_enabled)
        self.minutes = QSpinBox()
        self.minutes.setRange(1, 120)
        self.minutes.setSuffix(" min")
        self.minutes.setValue(prefs.autosave_minutes)
        self.undo = QSpinBox()
        self.undo.setRange(10, 100000)
        self.undo.setValue(prefs.undo_limit)

        form = QFormLayout()
        form.addRow("Default scene units", self.units)
        form.addRow("Frame cache size", self.cache)
        form.addRow("Autosave", self.autosave)
        form.addRow("Autosave every", self.minutes)
        form.addRow("Undo steps kept", self.undo)
        note = QLabel("Undo steps apply to projects opened after the change.")
        note.setStyleSheet("color: #8b9197;")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(buttons)

    def apply(self) -> None:
        p = self.prefs
        p.units = self.units.currentText()
        p.cache_mb = self.cache.value()
        p.autosave_enabled = self.autosave.isChecked()
        p.autosave_minutes = self.minutes.value()
        p.undo_limit = self.undo.value()
        p.save()


class HotkeyEditor(QDialog):
    """Every action with its shortcut. Conflicts are shown in the status line."""

    def __init__(self, registry: ActionRegistry, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hotkeys")
        self.resize(560, 520)
        self.registry = registry
        self.work = Hotkeys(dict(registry.hotkeys.user))
        self.ids = sorted(registry.actions)

        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter actions")
        self.filter.textChanged.connect(self._filter)
        self.table = QTableWidget(len(self.ids), 2)
        self.table.setHorizontalHeaderLabels(["Action", "Shortcut"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 260)
        self.edits: dict[str, QKeySequenceEdit] = {}
        for row, aid in enumerate(self.ids):
            item = QTableWidgetItem(registry.label(aid))
            item.setToolTip(aid)
            self.table.setItem(row, 0, item)
            ed = QKeySequenceEdit(QKeySequence(self.work.get(aid)))
            ed.setClearButtonEnabled(True)
            ed.keySequenceChanged.connect(lambda seq, a=aid: self._changed(a, seq))
            self.table.setCellWidget(row, 1, ed)
            self.edits[aid] = ed

        self.status = QLabel()
        reset = QPushButton("Reset to defaults")
        reset.clicked.connect(self._reset)
        imp = QPushButton("Import...")
        imp.clicked.connect(self._import)
        exp = QPushButton("Export...")
        exp.clicked.connect(self._export)
        row = QHBoxLayout()
        for b in (reset, imp, exp):
            row.addWidget(b)
        row.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.filter)
        lay.addWidget(self.table)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(buttons)
        self._check()

    def _changed(self, aid: str, seq: QKeySequence) -> None:
        self.work.set(aid, seq.toString())
        self._check()

    def _label(self, aid: str) -> str:
        if aid.startswith("menu:"):
            return f"the {aid[5:]} menu (Alt+letter opens it)"
        return self.registry.label(aid)

    def _clashes(self) -> dict[str, list[str]]:
        return self.work.conflicts(self.ids, getattr(self.registry, "reserved", None))

    def _check(self) -> None:
        clashes = self._clashes()
        if clashes:
            parts = [f"{k}: {', '.join(self._label(a) for a in v)}" for k, v in clashes.items()]
            self.status.setText("Shortcut used twice, so it will not work - " + "; ".join(parts))
            self.status.setStyleSheet("color: #e5534b;")
        else:
            self.status.setText("No conflicts.")
            self.status.setStyleSheet("color: #8b9197;")

    def accept(self) -> None:
        if self._clashes():
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Hotkeys", "Some shortcuts are used twice (see the red line). "
                                "Change or clear them before pressing OK.")
            return
        super().accept()

    def _filter(self, text: str) -> None:
        t = text.lower()
        for row, aid in enumerate(self.ids):
            hit = t in aid.lower() or t in self.registry.label(aid).lower()
            self.table.setRowHidden(row, not hit)

    def _reload(self) -> None:
        for aid, ed in self.edits.items():
            ed.blockSignals(True)
            ed.setKeySequence(QKeySequence(self.work.get(aid)))
            ed.blockSignals(False)
        self._check()

    def _reset(self) -> None:
        self.work.reset()
        self._reload()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import hotkeys", "", "Hotkeys (*.json)")
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    raise ValueError("expected an object of action id to shortcut")
            except (OSError, ValueError) as exc:
                from PySide6.QtWidgets import QMessageBox

                QMessageBox.warning(self, "Import hotkeys", f"Could not read {path}:\n{exc}")
                return
            self.work = Hotkeys({str(k): str(v) for k, v in data.items() if k in self.edits})
            self._reload()

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export hotkeys", "hotkeys.json", "Hotkeys (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({a: self.work.get(a) for a in self.ids}, fh, indent=2)

    def apply(self) -> None:
        self.registry.hotkeys.user = dict(self.work.user)
        self.registry.hotkeys.save()
        self.registry.apply_all()
