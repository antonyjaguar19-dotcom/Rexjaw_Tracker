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
        self.backups.setToolTip("On save, keep this many older copies beside the project (shot.rjt~1, ~2 ...), "
                                "with their tracks. Open one with Open... and the file type RexJaw backup.")

        # 3DE's Preferences, section for section and row for row: File Paths, Look
        # And Feel, Defaults, Image Cache, Network Calculation, System. Rows RexJaw
        # has not got stay in place, greyed; RexJaw's own rows follow a line at the
        # bottom of the section they belong to.
        self.setMinimumWidth(640)
        paths = FoldSection("File Paths", open_=False)
        self.paths = {}
        for t, key in (("Projects...", "path_projects"), ("Images...", "path_images"), ("Python...", "path_python"),
                       ("Objs...", "path_objs")):
            b = QPushButton(t)
            e = QLineEdit(getattr(prefs, key))
            e.setPlaceholderText("the dialogs' own default")
            e.editingFinished.connect(self._changed)
            b.clicked.connect(lambda _c=False, e=e, t=t: self._browse_dir(e, t))
            paths.form.addRow(self._label_cell(b), e)
            self.paths[key] = e
        self.texteditor = QLineEdit(prefs.texteditor)
        self.texteditor.setPlaceholderText("the system's editor")
        self.texteditor.setToolTip("Command that opens scripts for editing, e.g. notepad++ or code")
        self.texteditor.editingFinished.connect(self._changed)
        paths.row("Texteditor", self.texteditor)
        look = FoldSection("Look And Feel")
        self.transparency = DeltaSlider(0, 80, 0, " %")
        self.transparency.setValue(prefs.transparency)
        self.transparency.setToolTip("How see-through floating windows are")
        self.brightness = DeltaSlider(-50, 50, 0, " %")
        self.brightness.setValue(prefs.brightness)
        self.brightness.setToolTip("The interface lighter or darker")
        self.widget_size = QSpinBox()
        self.widget_size.setRange(0, 24)
        self.widget_size.setSpecialValueText("As the look has it")
        self.widget_size.setSuffix(" pt")
        self.widget_size.setValue(prefs.widget_size)
        self.display_bg = QPushButton(prefs.display_bg or "As the look has it")
        self.display_bg.setToolTip("Colour around the image in the 2D and 3D views (right-click: back to the look's)")
        self.display_bg.clicked.connect(self._pick_bg)
        self.display_bg.setContextMenuPolicy(Qt.CustomContextMenu)
        self.display_bg.customContextMenuRequested.connect(lambda _p: self._set_bg(""))
        self._bg = prefs.display_bg
        for t, w in (("Transparency", self.transparency), ("Brightness", self.brightness),
                     ("Widget Size", self.widget_size), ("Display Area Background", self.display_bg)):
            look.row(t, w)
        self.look_checks = {}
        for t, key in (("Always Collapse Menus", "collapse_menus"),
                       ("Autom. Close Progress Window", "auto_close_progress"),
                       ("Autom. Save Window Layout", "auto_save_layout"),
                       ("Show Latest Python Scripts Only", "latest_scripts_only"),
                       ("Switch Attribute Tab Instantly", "switch_attr_tab")):
            c = QCheckBox()
            c.setChecked(bool(getattr(prefs, key)))
            c.toggled.connect(self._changed)
            look.row(t, c)
            self.look_checks[key] = c
        look.row("Invert Mousewheel, Zooming Only", self.invert_wheel)
        self.legacy_gl = QCheckBox()
        self.legacy_gl.setChecked(prefs.legacy_gl)
        self.legacy_gl.setToolTip("Image controls and the display transform on the CPU (slower; for graphics "
                                  "drivers that draw the image wrongly)")
        self.legacy_gl.toggled.connect(self._changed)
        look.row("Use Legacy OpenGL Image Rendering", self.legacy_gl)
        # RexJaw only, below 3DE's rows
        c = QCheckBox()
        c.setChecked(bool(prefs.hint_popups))
        c.setToolTip("Status bar messages (such as 'select a point first') also pop up over the views")
        c.toggled.connect(self._changed)
        look.row("Show Messages Over The Views", c)
        self.look_checks["hint_popups"] = c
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
        self.gamma = DeltaSlider(0.1, 5.0, 3)
        self.gamma.setValue(prefs.default_gamma)
        self.gamma.setToolTip("New cameras: gamma of the 8 bit conversion")
        self.softclip = DeltaSlider(0.0, 1.0, 3)
        self.softclip.setValue(prefs.default_softclip)
        self.softclip.setToolTip("New cameras: softclip of the 8 bit conversion")
        defaults.row("Default Gamma", self.gamma)
        defaults.row("Default Softclip", self.softclip)
        defaults.row("Default First Frame", self.first)
        clip = prefs.default_clip or [0.0, 0.0]
        self.clip_near = DeltaSlider(0.0, None, 4)
        self.clip_near.setValue(clip[0])
        self.clip_far = DeltaSlider(0.0, None, 1)
        self.clip_far.setValue(clip[1])
        cw = QWidget()
        cl = QHBoxLayout(cw)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.clip_near)
        cl.addWidget(self.clip_far)
        cw.setToolTip("New projects: near / far clipping planes of the 3D views (0 0: automatic)")
        defaults.row("Default Clipping Planes", cw)
        defaults.row("Regular Units", self.units)
        self.unit_boxes = {}
        for t, key, opts in (("Filmback Units", "filmback_units", ("mm", "cm", "in")),
                             ("Focal Length Units", "focal_units", ("mm", "cm", "in")),
                             ("Focus Distance Units", "focus_units", ("m", "cm", "mm", "ft", "in"))):
            b = QComboBox()
            for o in opts:
                b.addItem(o)
            b.setCurrentText(getattr(prefs, key))
            b.setToolTip("Units the Attribute Editor shows these values in")
            b.activated.connect(self._changed)
            defaults.row(t, b)
            self.unit_boxes[key] = b
        self.luminance = QCheckBox()
        self.luminance.setChecked(prefs.compensate_luminance)
        self.luminance.setToolTip("New points track with luminance changes compensated")
        self.luminance.toggled.connect(self._changed)
        defaults.row("Compensate Luminance Default", self.luminance)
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
        from rexjaw.core.netcalc import MODE_LABELS, MODES

        self.net_mode = QComboBox()
        for m in MODES:
            self.net_mode.addItem(MODE_LABELS[m], m)
        self.net_mode.setCurrentIndex(max(0, self.net_mode.findData(prefs.net_mode)))
        self.net_mode.setToolTip("Send: solves run on the calculation node named below (here when it does not "
                                 "answer). Calculation Node: this RexJaw solves projects other machines send.")
        self.net_mode.activated.connect(self._changed)
        network.row("Network Calculation Mode", self.net_mode)
        self.net_allow = QCheckBox()
        self.net_allow.setChecked(prefs.net_allow)
        self.net_allow.setToolTip("Network calculation on or off")
        self.net_allow.toggled.connect(self._changed)
        network.row("Allow For Network Calculation", self.net_allow)
        self.net_port = QSpinBox()
        self.net_port.setRange(1024, 65535)
        self.net_port.setValue(int(prefs.net_port))
        self.net_port.valueChanged.connect(self._changed)
        network.row("Port", self.net_port)
        self.net_host = QLineEdit(prefs.net_host)
        self.net_host.setToolTip("Host name or address of the calculation node solves are sent to")
        self.net_host.editingFinished.connect(self._changed)
        network.row("Master Node Hostname", self.net_host)
        ranges = list(prefs.net_ranges or []) + [["", ""]] * 3
        self.net_ranges = []
        for k, name in enumerate(("Primary", "Secondary", "3rd")):
            a, m = QLineEdit(ranges[k][0]), QLineEdit(ranges[k][1])
            a.setPlaceholderText("e.g. 192.168.1.0")
            m.setPlaceholderText("e.g. 255.255.255.0")
            for e in (a, m):
                e.setToolTip("Addresses a calculation node accepts work from (none: this machine only)")
                e.editingFinished.connect(self._changed)
            network.row(f"{name} IP Address Range", a)
            network.row(f"{name} Netmask" if k < 2 else "3rd Netmask", m)
            self.net_ranges.append((a, m))
        system = FoldSection("System")
        self.anaglyph = DeltaSlider(0.0, 1.0, 2)
        self.anaglyph.setValue(prefs.anaglyph_correction)
        self.anaglyph.setToolTip("Overview anaglyph: 0 full colour, 1 grey (least ghosting)")
        system.row("Anaglyph Correction", self.anaglyph)
        self.auto_cpus = QCheckBox()
        self.auto_cpus.setChecked(prefs.auto_cpus)
        self.auto_cpus.setToolTip("Decoding processes chosen from the CPU cores (Decoding below is then ignored)")
        self.auto_ram = QCheckBox()
        self.auto_ram.setChecked(prefs.auto_ram)
        self.auto_ram.setToolTip("Decoded frame cache sized from the free memory (Decoded Frame Cache is then ignored)")
        for w in (self.auto_cpus, self.auto_ram):
            w.toggled.connect(self._changed)
        system.row("Autom. Determine # CPUs", self.auto_cpus)
        system.row("Autom. Determine Ram", self.auto_ram)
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
        for w in (self.wheel, self.fps, self.fb_w, self.fb_h, self.buf_size, self.buf_quality, self.transparency,
                  self.brightness, self.gamma, self.softclip, self.clip_near, self.clip_far, self.anaglyph):
            w.committed.connect(self._changed)
        self.widget_size.valueChanged.connect(self._changed)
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
        for key, e in self.paths.items():
            setattr(p, key, e.text().strip())
        p.texteditor = self.texteditor.text().strip()
        p.transparency = int(round(self.transparency.value()))
        p.brightness = int(round(self.brightness.value()))
        p.widget_size = int(self.widget_size.value())
        p.display_bg = self._bg
        for key, c in self.look_checks.items():
            setattr(p, key, c.isChecked())
        p.default_gamma = float(self.gamma.value())
        p.default_softclip = float(self.softclip.value())
        near, far = float(self.clip_near.value()), float(self.clip_far.value())
        p.default_clip = [near, far] if (near or far) else None
        for key, b in self.unit_boxes.items():
            setattr(p, key, b.currentText())
        p.compensate_luminance = self.luminance.isChecked()
        p.anaglyph_correction = float(self.anaglyph.value())
        p.auto_cpus = self.auto_cpus.isChecked()
        p.auto_ram = self.auto_ram.isChecked()
        p.legacy_gl = self.legacy_gl.isChecked()
        p.net_mode = self.net_mode.currentData()
        p.net_allow = self.net_allow.isChecked()
        p.net_port = int(self.net_port.value())
        p.net_host = self.net_host.text().strip()
        p.net_ranges = [[a.text().strip(), m.text().strip()] for a, m in self.net_ranges]
        if p.ui_theme != self.look.currentData():
            p.ui_theme = self.look.currentData()
            theme.apply(QApplication.instance(), p.ui_theme)
        p.save()


    def _browse_dir(self, edit, title: str) -> None:
        d = QFileDialog.getExistingDirectory(self, title.rstrip("."), edit.text())
        if d:
            edit.setText(d)
            self._changed()

    def _pick_bg(self) -> None:
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog

        c = QColorDialog.getColor(QColor(self._bg or theme.VIEW_BG), self, "Display Area Background")
        if c.isValid():
            self._set_bg(c.name())

    def _set_bg(self, color: str) -> None:
        self._bg = color
        self.display_bg.setText(color or "As the look has it")
        self._changed()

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
