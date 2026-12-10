"""Preferences window and hotkey editor."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.scene import UNITS
from rexjaw.ui import theme
from rexjaw.ui.actions import ActionRegistry
from rexjaw.ui.delta_slider import DeltaSlider
from rexjaw.ui.fold import FoldSection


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
        self.autosave = QCheckBox()
        self.autosave.setChecked(prefs.autosave_enabled)
        self.minutes = QSpinBox()
        self.minutes.setRange(1, 120)
        self.minutes.setSuffix(" min")
        self.minutes.setValue(prefs.autosave_minutes)
        self.undo = QSpinBox()
        self.undo.setRange(10, 100000)
        self.undo.setValue(prefs.undo_limit)
        # Image Cache, as in 3DE's preferences
        self.buf_on = QCheckBox("Decode each plate once into 8 bit buffers")
        self.buf_on.setChecked(prefs.buffer_enabled)
        self.buf_size = DeltaSlider(1, 90, 0, " % of Ram")
        self.buf_size.setValue(prefs.buffer_percent)
        self.buf_size.setToolTip("Memory for the compressed image buffers. Usually 50 % of the RAM is a good setting.")
        self.buf_compress = QCheckBox("about 10:1")
        self.buf_compress.setChecked(prefs.buffer_compress)
        self.buf_quality = DeltaSlider(50, 100, 0)
        self.buf_quality.setValue(prefs.buffer_quality)
        self.buf_quality.setToolTip("JPEG quality of the compressed buffers; 90+ keeps tracking detail")
        self.buf_ssd = QCheckBox("buffer files on a fast SSD")
        self.buf_ssd.setChecked(prefs.buffer_ssd_mode)
        self.buf_store = QComboBox()
        for key, label in (("sequence", "in Sequence Directory"), ("project", "in Project Directory"),
                           ("custom", "in Custom Directory")):
            self.buf_store.addItem(label, key)
        self.buf_store.setCurrentIndex(max(0, self.buf_store.findData(prefs.buffer_store)))
        self.buf_dir = QLineEdit(prefs.buffer_dir)
        self.buf_dir.setPlaceholderText("custom directory for buffer compression files")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_buffer_dir)
        self.look = QComboBox()
        for k, label in theme.LABELS.items():
            self.look.addItem(label, k)
        self.look.setCurrentIndex(max(0, self.look.findData(prefs.ui_theme)))
        self.tooltips = QCheckBox()
        self.tooltips.setChecked(prefs.tooltips)
        self.invert_wheel = QCheckBox()
        self.invert_wheel.setChecked(prefs.wheel_invert)
        self.invert_wheel.setToolTip("Zoom the other way round with the mouse wheel")
        self.wheel = DeltaSlider(1.01, 3.0, 2, label="x per wheel step")
        self.wheel.setValue(prefs.wheel_zoom)
        self.fps = DeltaSlider(0.1, None, 3, " fps", step=0.01)
        self.fps.setValue(prefs.default_fps)
        self.first = QSpinBox()
        self.first.setRange(-10_000_000, 10_000_000)
        self.first.setValue(prefs.default_first_frame)
        fbw, fbh = prefs.filmback()
        self.fb_w = DeltaSlider(0.1, None, 3, " mm", step=0.01)
        self.fb_w.setValue(fbw)
        self.fb_h = DeltaSlider(0.1, None, 3, " mm", step=0.01)
        self.fb_h.setValue(fbh)
        self.decode = QComboBox()
        self.decode.addItem("Automatic", 0)
        self.decode.addItem("Threads Only (no extra processes)", -1)
        for n in (1, 2, 4, 6, 8, 12, 16):
            self.decode.addItem(f"{n} Processes", n)
        self.decode.setCurrentIndex(max(0, self.decode.findData(prefs.decode_processes)))
        self.decode.setToolTip("Processes decoding the plates; takes effect after a restart")
        self.backups = QSpinBox()
        self.backups.setRange(0, 20)
        self.backups.setSpecialValueText("None")
        self.backups.setValue(prefs.backups)
        self.heavy = QComboBox()
        for n, label in ((100_000, "100k triangles (fastest)"), (300_000, "300k triangles"),
                         (1_000_000, "1M triangles"), (3_000_000, "3M triangles"), (0, "Everything (slow)")):
            self.heavy.addItem(label, n)
        i = self.heavy.findData(prefs.heavy_display_tris)
        if i < 0:
            self.heavy.addItem(f"{prefs.heavy_display_tris:,} triangles", prefs.heavy_display_tris)
            i = self.heavy.count() - 1
        self.heavy.setCurrentIndex(i)
        self.heavy.setToolTip("Lidar scans and other heavy models are drawn over the plate with at most this many "
                              "triangles (the 3D views take ten times as many). Picking, projecting and snapping "
                              "always use the whole scan.")
        self.backups.setToolTip("On save, keep this many older copies beside the project (shot.rjt~1, ~2 ...)")

        # 3DE's Preferences, section for section and row for row: File Paths, Look
        # And Feel, Defaults, Image Cache, Network Calculation, System. Rows RexJaw
        # has not got stay in place, greyed; RexJaw's own rows follow a line at the
        # bottom of the section they belong to.
        self.setMinimumWidth(640)
        paths = FoldSection("File Paths", open_=False)
        for t in ("Projects...", "Images...", "Python...", "Objs..."):
            self._pending(paths, t, button=True)
        self._pending(paths, "Texteditor")
        look = FoldSection("Look And Feel")
        for t in ("Transparency", "Brightness", "Widget Size", "Display Area Background"):
            self._pending(look, t)
        for t in ("Always Collapse Menus", "Autom. Close Progress Window", "Autom. Save Window Layout",
                  "Show Latest Python Scripts Only", "Switch Attribute Tab Instantly"):
            self._pending(look, t, check=True)
        look.row("Invert Mousewheel, Zooming Only", self.invert_wheel)
        self._pending(look, "Use Legacy OpenGL Image Rendering", check=True)
        self._rule(look)
        look.row("Window Look", self.look)
        look.row("Show Tool Tips", self.tooltips)
        look.row("Mouse Wheel Zoom", self.wheel)
        defaults = FoldSection("Defaults")
        fb = QWidget()
        fbl = QHBoxLayout(fb)
        fbl.setContentsMargins(0, 0, 0, 0)
        fbl.addWidget(self.fb_w)
        fbl.addWidget(self.fb_h)
        defaults.row("Default Filmback", fb)
        defaults.row("Default FPS", self.fps)
        self._pending(defaults, "Default Gamma")
        self._pending(defaults, "Default Softclip")
        defaults.row("Default First Frame", self.first)
        self._pending(defaults, "Default Clipping Planes")
        defaults.row("Regular Units", self.units)
        for t in ("Filmback Units", "Focal Length Units", "Focus Distance Units"):
            self._pending(defaults, t, menu=True)
        self._pending(defaults, "Compensate Luminance Default", check=True)
        cache = FoldSection("Image Cache")
        cache.row("Image Cache Size", self.buf_size)
        cache.row("Image Cache Compression", self.buf_compress)
        cache.row("Don't Load Compressed Data into Memory", self.buf_ssd)
        cache.row("Compression Quality", self.buf_quality)
        cache.row("Store Compression File", self.buf_store)
        cache.form.addRow(self._label_cell(browse), self.buf_dir)     # Browse... in the label column (3DE)
        self._rule(cache)
        cache.row("Image Buffers", self.buf_on)
        cache.row("Decoded Frame Cache", self.cache)
        network = FoldSection("Network Calculation", open_=False)
        self._pending(network, "Network Calculation Mode", menu=True)
        for t in ("Allow For Network Calculation", "Port", "Master Node Hostname", "Primary IP Address Range",
                  "Primary Netmask", "Secondary IP Address Range", "Secondary Netmask", "3rd IP Address Range",
                  "3rd Netmask"):
            self._pending(network, t)
        system = FoldSection("System")
        self._pending(system, "Anaglyph Correction")
        self._pending(system, "Autom. Determine # CPUs", check=True)
        self._pending(system, "Autom. Determine Ram", check=True)
        system.row("Save Backups of Current Project", self.backups)
        self._rule(system)
        system.row("Decoding", self.decode)
        system.row("Heavy Model Display", self.heavy)
        system.row("Undo Steps Kept", self.undo)
        note = QLabel("Undo steps apply to projects opened after the change.")
        note.setObjectName("hint")
        system.row("", note)
        system.row("Autosave", self.autosave)
        system.row("Autosave Every", self.minutes)
        self.sections = (paths, look, defaults, cache, network, system)
        # 3DE applies every change at once; the window only has Close
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.accept)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.accept)
        self.changed = None        # called after each live change (the main window applies them)
        self._live()
        lay = QVBoxLayout(self)
        lay.setSpacing(0)
        for sec in self.sections:
            lay.addWidget(sec)
        lay.addStretch(1)
        lay.addSpacing(8)
        lay.addWidget(buttons)

    def _live(self) -> None:
        """Every field applies as soon as it changes, as in 3DE."""
        for w in (self.units, self.look, self.decode, self.buf_store, self.heavy):
            w.activated.connect(self._changed)
        for w in (self.tooltips, self.autosave, self.buf_on, self.buf_compress, self.buf_ssd, self.invert_wheel):
            w.toggled.connect(self._changed)
        for w in (self.cache, self.minutes, self.undo, self.first, self.backups):
            w.valueChanged.connect(self._changed)
        for w in (self.wheel, self.fps, self.fb_w, self.fb_h, self.buf_size, self.buf_quality):
            w.committed.connect(self._changed)
        self.buf_dir.editingFinished.connect(self._changed)

    def _changed(self, *_a) -> None:
        self.apply()
        if self.changed is not None:
            self.changed()

    @staticmethod
    def _pending(sec, label: str, check: bool = False, menu: bool = False, button: bool = False) -> None:
        """A 3DE row RexJaw has not got: in place, greyed, saying so."""
        tip = "Not in RexJaw yet"
        if button:
            b = QPushButton(label)
            lab, field = PreferencesDialog._label_cell(b), QLineEdit()
            b.setEnabled(False)
            b.setToolTip(tip)
        else:
            from rexjaw.ui.fold import LABEL_WIDTH

            lab = QLabel(label)
            lab.setMinimumWidth(LABEL_WIDTH)
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            field = QCheckBox() if check else QComboBox() if menu else QLineEdit()
        for w in (lab, field):
            w.setEnabled(False)
            w.setToolTip(tip)
            w.setProperty("pending", True)
        sec.form.addRow(lab, field)

    @staticmethod
    def _rule(sec) -> None:
        """The line after which a section lists RexJaw's own rows."""
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {theme.MUTED};")
        sec.form.addRow(line)

    @staticmethod
    def _label_cell(button: QPushButton) -> QWidget:
        """A button standing in the label column, right-aligned like the labels."""
        from rexjaw.ui.fold import LABEL_WIDTH

        w = QWidget()
        w.setFixedWidth(LABEL_WIDTH)
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(button)
        return w

    def apply(self) -> None:
        p = self.prefs
        p.units = self.units.currentText()
        p.cache_mb = self.cache.value()
        p.buffer_enabled = self.buf_on.isChecked()
        p.buffer_percent = int(round(self.buf_size.value()))
        p.buffer_compress = self.buf_compress.isChecked()
        p.buffer_quality = int(round(self.buf_quality.value()))
        p.buffer_ssd_mode = self.buf_ssd.isChecked()
        p.buffer_store = self.buf_store.currentData()
        p.buffer_dir = self.buf_dir.text().strip()
        p.autosave_enabled = self.autosave.isChecked()
        p.autosave_minutes = self.minutes.value()
        p.undo_limit = self.undo.value()
        p.tooltips = self.tooltips.isChecked()
        p.wheel_zoom = round(float(self.wheel.value()), 3)
        p.wheel_invert = self.invert_wheel.isChecked()
        p.default_fps = float(self.fps.value())
        p.default_first_frame = self.first.value()
        fb = [float(self.fb_w.value()), float(self.fb_h.value())]
        p.default_filmback = None if fb == [36.0, 24.0] else fb
        p.decode_processes = int(self.decode.currentData())
        p.backups = self.backups.value()
        p.heavy_display_tris = int(self.heavy.currentData())
        if p.ui_theme != self.look.currentData():
            p.ui_theme = self.look.currentData()
            theme.apply(QApplication.instance(), p.ui_theme)
        p.save()


    def _browse_buffer_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Directory for buffer compression files", self.buf_dir.text())
        if d:
            self.buf_dir.setText(d)
            self.buf_store.setCurrentIndex(self.buf_store.findData("custom"))
            self._changed()


def _scope_label(aid: str) -> str:
    """Where an action's hotkey works ("Global", "Curve Editor" ...)."""
    from rexjaw.core.config import HOTKEY_SCOPES, hotkey_scope

    s = hotkey_scope(aid)
    return HOTKEY_SCOPES.get(s, s)


class ShortcutDialog(QDialog):
    """Define the shortcut of one action (right click on a button).

    When the keys are already used by another action, "Clear There, Use Here"
    takes them away from it (it is left without a shortcut) and gives them to
    this one."""

    def __init__(self, registry: ActionRegistry, action_id: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define Shortcut")
        self.registry, self.action_id = registry, action_id
        self.edit = QKeySequenceEdit(QKeySequence(registry.hotkeys.get(action_id)))
        self.edit.setClearButtonEnabled(True)
        self.edit.keySequenceChanged.connect(lambda _s: self._check())
        self.status = QLabel()
        self.status.setWordWrap(True)
        remove = QPushButton("Remove")
        remove.setToolTip("Leave this action without a shortcut")
        remove.clicked.connect(self.edit.clear)
        self.take = QPushButton("Clear There, Use Here")
        self.take.setToolTip("Remove the keys from the other action and give them to this one")
        self.take.clicked.connect(self.take_over)
        self.take.hide()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self.edit, 1)
        row.addWidget(remove)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"{registry.label(action_id)} (works in: {_scope_label(action_id)}): "
                             "press the new keys"))
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(self.take)
        lay.addWidget(buttons)

    def clashes(self) -> list[str]:
        """Ids of other actions ("menu:<name>" for a menu's Alt+letter) using these keys."""
        work = Hotkeys(dict(self.registry.hotkeys.user))
        key = self.edit.keySequence().toString()
        if not key:
            return []
        work.set(self.action_id, key)
        clash = work.conflicts(list(self.registry.actions), self.registry.reserved).get(key.lower(), [])
        return [a for a in clash if a != self.action_id]

    def _name(self, aid: str) -> str:
        if aid.startswith("menu:"):
            return f"the {aid[5:]} menu (Alt+letter)"
        return f"{self.registry.label(aid)} ({_scope_label(aid)})"

    def taken_by(self) -> list[str]:
        """Names of other actions (or menus) that already use these keys."""
        return [self._name(a) for a in self.clashes()]

    def _check(self) -> bool:
        """Show who else uses the keys; True when nobody does."""
        clash = self.clashes()
        menus = [a for a in clash if a.startswith("menu:")]
        if not clash:
            self.status.setText("")
            self.status.setStyleSheet("")
            self.take.hide()
            return True
        text = "Already used by " + ", ".join(self._name(a) for a in clash)
        if menus:
            text += ". A menu's Alt+letter cannot be cleared: pick other keys."
        self.status.setText(text)
        self.status.setStyleSheet(theme.NOTE_STYLE)
        self.take.setVisible(not menus)
        return False

    def _store(self) -> None:
        self.registry.hotkeys.set(self.action_id, self.edit.keySequence().toString())
        self.registry.hotkeys.save()
        self.registry.apply_all()

    def take_over(self) -> None:
        """Clear the keys from the actions that use them, then use them here."""
        clash = self.clashes()
        if any(a.startswith("menu:") for a in clash):
            return
        for a in clash:
            self.registry.hotkeys.set(a, "")
        self._store()
        super().accept()

    def accept(self) -> None:
        if not self._check():
            return
        self._store()
        super().accept()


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
        # "Where": the place a hotkey works (3DE). The same keys may be given to
        # one action per place; the place under the mouse picks which one runs.
        self.table = QTableWidget(len(self.ids), 3)
        self.table.setHorizontalHeaderLabels(["Action", "Where", "Shortcut"])
        self.table.horizontalHeaderItem(1).setToolTip(
            "Where the hotkey works. The same keys can be given to one action in each place:\n"
            "the place under the mouse decides, elsewhere the Global one runs.")
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 260)
        self.table.setColumnWidth(1, 110)
        self.edits: dict[str, QKeySequenceEdit] = {}
        for row, aid in enumerate(self.ids):
            item = QTableWidgetItem(registry.label(aid))
            item.setToolTip(aid)
            self.table.setItem(row, 0, item)
            where = QTableWidgetItem(_scope_label(aid))
            where.setFlags(where.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 1, where)
            ed = QKeySequenceEdit(QKeySequence(self.work.get(aid)))
            ed.setClearButtonEnabled(True)
            ed.keySequenceChanged.connect(lambda seq, a=aid: self._changed(a, seq))
            self.table.setCellWidget(row, 2, ed)
            self.edits[aid] = ed

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.last: str | None = None          # the action changed last
        self.take = QPushButton("Clear Other Uses")
        self.take.setToolTip("Keep the shortcut you just set and remove it from the other actions")
        self.take.clicked.connect(self.take_over)
        self.take.hide()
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
        lay.addWidget(self.take)
        lay.addWidget(buttons)
        self._check()

    def _changed(self, aid: str, seq: QKeySequence) -> None:
        self.work.set(aid, seq.toString())
        self.last = aid
        self._check()

    def _others(self) -> list[str]:
        """Other actions using the keys of the action changed last."""
        key = self.work.get(self.last).lower() if self.last else ""
        return [a for a in self._clashes().get(key, []) if a != self.last] if key else []

    def take_over(self) -> None:
        """Clear the keys from the other actions; the one changed last keeps them."""
        others = self._others()
        if not others or any(a.startswith("menu:") for a in others):
            return
        for a in others:
            self.work.set(a, "")
        self._reload()

    def _label(self, aid: str) -> str:
        if aid.startswith("menu:"):
            return f"the {aid[5:]} menu (Alt+letter opens it)"
        return f"{self.registry.label(aid)} ({_scope_label(aid)})"

    def _clashes(self) -> dict[str, list[str]]:
        return self.work.conflicts(self.ids, getattr(self.registry, "reserved", None))

    def _check(self) -> None:
        clashes = self._clashes()
        if clashes:
            parts = [f"{k}: {', '.join(self._label(a) for a in v)}" for k, v in clashes.items()]
            self.status.setText("Shortcut used twice in one place, so it will not work - " + "; ".join(parts))
            self.status.setStyleSheet(theme.NOTE_STYLE)
        else:
            self.status.setText("No conflicts.")
            self.status.setStyleSheet("")
        others = self._others()
        if others and not any(a.startswith("menu:") for a in others):
            self.take.setText(f"Clear {self.work.get(self.last)} from " + ", ".join(self._label(a) for a in others))
            self.take.show()
        else:
            self.take.hide()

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
            hit = (t in aid.lower() or t in self.registry.label(aid).lower()
                   or t in _scope_label(aid).lower() or t == self.work.get(aid).lower())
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
