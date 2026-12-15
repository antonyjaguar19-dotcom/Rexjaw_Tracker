"""Lens Editor panel: model, distortion parameters (static, animated or
dynamic), dynamic lookup tables and the lens library.

Every change goes through window.session (one undo step per artist action).
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.lens import backend, focal_at, get_model, lens_context, lens_params
from rexjaw.core.lens import editing
from rexjaw.core.lens.dynamic import BY, BY_LABELS, validate_table
from rexjaw.core.lens.library import (
    apply_commands,
    library_dir,
    list_library,
    read_lens_file,
    safe_filename,
    save_lens_file,
)
from rexjaw.core.scene import LENS_MODELS
from rexjaw.ui.fields import wheel_scrolls

log = logging.getLogger("rexjaw.lens")

MODE_LABELS = {"static": "Static", "animated": "Animated", "dynamic": "Dynamic"}
BACKEND_LABELS = {"ldpk": "LDPK", "cpp": "native (C++)", "numpy": "native (NumPy fallback)"}


# ------------------------------------------------------------ shared helpers


def active_lens(window, lens_id: str = ""):
    """(camera, lens) being worked on: the given lens or the active camera's."""
    proj = window.session.project
    cam = window.active_camera()
    if lens_id:
        lens = proj.try_find(lens_id)
        if lens is not None and lens.KIND == "lens":
            if cam is None or cam.lens_id != lens.id:
                cam = next((c for c in proj.cameras if c.lens_id == lens.id), cam)
            return cam, lens
    lens = proj.try_find(cam.lens_id) if cam is not None and cam.lens_id else None
    if lens is None and proj.lenses:
        lens = proj.lenses[0]
    return cam, lens


def plate_size(window, cam) -> tuple[int, int]:
    """Full-resolution plate size of a camera (1920 x 1080 without footage)."""
    if cam is not None and cam.footage:
        try:
            pi = window.plates.plate(cam.footage)
            if pi is not None:
                return int(pi.info.width), int(pi.info.height)
        except Exception:
            log.debug("plate size unavailable", exc_info=True)
    return 1920, 1080


class _NoCamera:
    """Stand-in camera when a lens has none (default filmback)."""

    filmback = (36.0, 24.0)
    pixel_aspect = 1.0
    curves: dict = {}


def lens_state(window, frame=None, lens_id: str = ""):
    """(camera, lens, model, params, ctx) at a frame, or None without a lens."""
    cam, lens = active_lens(window, lens_id)
    if lens is None:
        return None
    frame = window.playback.frame if frame is None else frame
    w, h = plate_size(window, cam)
    c = cam if cam is not None else _NoCamera()
    return cam, lens, get_model(lens.model), lens_params(lens, frame, c), lens_context(c, lens, frame, w, h)


# -------------------------------------------------------- dynamic table dialog


class DynamicTableDialog(QDialog):
    """Edit one parameter's lookup table over focal and/or focus distance."""

    def __init__(self, table: dict, param: str, focal: float, focus: float, current: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Dynamic distortion: {param}")
        self.focal, self.focus, self.current = focal, focus, current
        from rexjaw.ui.attribute_editor import display_factor
        from rexjaw.ui.start_dirs import UNITS

        ff, fu = display_factor("focus_m")
        self._focus_scale = ff
        self._focus_unit = fu or UNITS.get("focus", "m")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.by = QComboBox()
        for b in BY:
            self.by.addItem(BY_LABELS[b], b)
        self.by.setCurrentIndex(BY.index(table.get("by", "focal")))
        form.addRow("Depends on", self.by)
        lay.addLayout(form)
        self.help = QLabel()
        self.help.setWordWrap(True)
        lay.addWidget(self.help)
        self.table = QTableWidget()
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        for text, fn in (("Add Stop", self.add_row), ("Add Focus Stop", self.add_col),
                         ("Remove Selected", self.remove_selected), ("Add Current", self.add_current)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
            if text == "Add Focus Stop":
                self.add_col_btn = b
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._load(table)
        self.by.currentIndexChanged.connect(self._by_changed)
        self.resize(520, 360)

    # table layout: 1D -> columns (stop, value); 2D -> row 0 = focus stops,
    # column 0 = focal stops, cells = values
    def _load(self, t: dict) -> None:
        by = t.get("by", "focal")
        tw = self.table
        tw.clear()
        if by in ("focal", "focus"):
            xs, vs = t.get(by, []), t.get("values", [])
            tw.setColumnCount(2)
            tw.setRowCount(len(xs))
            tw.setHorizontalHeaderLabels(
                ["Focal (mm)" if by == "focal" else f"Focus ({self._focus_unit})", "Value"])
            fs = self._focus_scale if by == "focus" else 1.0
            for i, (x, v) in enumerate(zip(xs, vs)):
                tw.setItem(i, 0, QTableWidgetItem(f"{float(x) * fs:g}"))
                tw.setItem(i, 1, QTableWidgetItem(f"{float(v):.6g}"))
            self.help.setText("One row per measured stop. Values in between are interpolated smoothly.")
        else:
            fl, fo, vals = t.get("focal", []), t.get("focus", []), t.get("values", [])
            tw.setRowCount(len(fl) + 1)
            tw.setColumnCount(len(fo) + 1)
            tw.setHorizontalHeaderLabels([f"Focal (mm) \\ Focus ({self._focus_unit})"] + [""] * len(fo))
            tw.setItem(0, 0, QTableWidgetItem("focus ->"))
            fs = self._focus_scale
            for j, d in enumerate(fo):
                tw.setItem(0, j + 1, QTableWidgetItem(f"{float(d) * fs:g}"))
            for i, f in enumerate(fl):
                tw.setItem(i + 1, 0, QTableWidgetItem(f"{float(f):g}"))
                for j in range(len(fo)):
                    tw.setItem(i + 1, j + 1, QTableWidgetItem(f"{float(vals[i][j]):.6g}"))
            self.help.setText(f"First row: focus stops ({self._focus_unit}). First column: focal stops (mm). Cells: values.")
        self.add_col_btn.setEnabled(by == "focal_focus")

    def _by_changed(self) -> None:
        by = self.by.currentData()
        self._load({"by": by, "focal": [self.focal], "focus": [self.focus],
                    "values": [[self.current]] if by == "focal_focus" else [self.current]})

    def add_row(self) -> None:
        self.table.insertRow(self.table.rowCount())

    def add_col(self) -> None:
        self.table.insertColumn(self.table.columnCount())

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        two_d = self.by.currentData() == "focal_focus"
        for r in rows:
            if not (two_d and r == 0):
                self.table.removeRow(r)

    def add_current(self) -> None:
        by = self.by.currentData()
        tw = self.table
        if by in ("focal", "focus"):
            r = tw.rowCount()
            tw.insertRow(r)
            val = self.focal if by == "focal" else self.focus * self._focus_scale
            tw.setItem(r, 0, QTableWidgetItem(f"{val:g}"))
            tw.setItem(r, 1, QTableWidgetItem(f"{self.current:.6g}"))
        else:
            r = tw.rowCount()
            tw.insertRow(r)
            tw.setItem(r, 0, QTableWidgetItem(f"{self.focal:g}"))
            for j in range(1, tw.columnCount()):
                tw.setItem(r, j, QTableWidgetItem(f"{self.current:.6g}"))

    def result_table(self) -> dict:
        by = self.by.currentData()
        tw = self.table

        def num(r, c):
            it = tw.item(r, c)
            if it is None or not it.text().strip():
                raise ValueError(f"empty cell at row {r + 1}, column {c + 1}")
            return float(it.text())

        if by in ("focal", "focus"):
            fs = self._focus_scale if by == "focus" else 1.0
            pairs = sorted((num(r, 0) / fs, num(r, 1)) for r in range(tw.rowCount()))
            t = {"by": by, by: [p[0] for p in pairs], "values": [p[1] for p in pairs]}
        else:
            fs = self._focus_scale
            fo = [num(0, j) / fs for j in range(1, tw.columnCount())]
            rows = sorted((num(i, 0), [num(i, j) for j in range(1, tw.columnCount())])
                          for i in range(1, tw.rowCount()))
            order = sorted(range(len(fo)), key=lambda j: fo[j])
            t = {"by": by, "focal": [r[0] for r in rows], "focus": [fo[j] for j in order],
                 "values": [[r[1][j] for j in order] for r in rows]}
        validate_table(t)
        return t

    def _accept(self) -> None:
        try:
            self.result_table()
        except (ValueError, KeyError, IndexError) as exc:
            QMessageBox.warning(self, "Dynamic distortion", f"The table is not valid: {exc}")
            return
        self.accept()


# ------------------------------------------------------------------ the panel


class LensEditor(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.session = window.session
        self.lens_id = ""            # "" = follow the active camera's lens
        self._struct_key = None
        self._rows: dict[str, tuple[QDoubleSpinBox, QComboBox, QPushButton]] = {}

        lay = QVBoxLayout(self)
        top = QFormLayout()
        self.lens_combo = QComboBox()
        self.lens_combo.activated.connect(self._lens_picked)
        top.addRow("Lens", self.lens_combo)
        self.model_combo = QComboBox()
        for m in LENS_MODELS:
            self.model_combo.addItem(get_model(m).label, m)
        self.model_combo.activated.connect(self._model_picked)
        top.addRow("Distortion model", self.model_combo)
        self.focal = self._spin(0.1, 5000, 3, " mm")
        self.focal.valueChanged.connect(lambda v: self._set_attr("focal_mm", v))
        top.addRow("Focal length", self.focal)
        self.focus = self._spin(0.01, 1e6, 3, " m")
        self.focus.valueChanged.connect(lambda v: self._set_attr("focus_m", v))
        top.addRow("Focus distance", self.focus)
        lay.addLayout(top)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        box = QGroupBox("Distortion parameters")
        bl = QVBoxLayout(box)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.scroll.setWidget(self.grid_host)
        bl.addWidget(self.scroll)
        reset = QPushButton("Reset All to Defaults")
        reset.clicked.connect(self.reset_params)
        bl.addWidget(reset)
        lay.addWidget(box, 1)

        lib = QGroupBox("Lens library")
        ll = QGridLayout(lib)
        for i, (text, fn) in enumerate((("Save to Library...", self.save_to_library),
                                        ("Load from Library...", self.load_from_library),
                                        ("Export Lens File...", self.export_file),
                                        ("Import Lens File...", self.import_file),
                                        ("Open Library Folder", self.open_library_folder))):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            ll.addWidget(b, i // 2, i % 2)
        lay.addWidget(lib)

        self.session.subscribe(self.refresh)
        window.playback.frame_changed.connect(lambda _f: self.refresh())
        window.active_camera_changed.connect(self._camera_changed)
        self.refresh()

    @staticmethod
    def _spin(lo, hi, dec, suffix="") -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        return s

    # ---------------------------------------------------------------- state
    def state(self):
        return lens_state(self.window, lens_id=self.lens_id)

    @property
    def frame(self) -> int:
        return int(self.window.playback.frame)

    def _camera_changed(self, _cid: str) -> None:
        self.lens_id = ""
        self.refresh()

    def _lens_picked(self, _i: int) -> None:
        self.lens_id = self.lens_combo.currentData() or ""
        self.refresh()

    def _batch(self, label: str, cmds) -> None:
        cmds = list(cmds)
        if not cmds:
            return
        try:
            self.session.batch(label, cmds)
        except Exception as exc:
            log.error("%s failed: %s", label, exc)
            QMessageBox.warning(self, "Lens", f"{label} failed: {exc}")
            self.refresh()

    # -------------------------------------------------------------- refresh
    def refresh(self) -> None:
        proj = self.session.project
        st = self.state()
        self.lens_combo.blockSignals(True)
        self.lens_combo.clear()
        for l in proj.lenses:
            self.lens_combo.addItem(l.name, l.id)
        if st is not None:
            self.lens_combo.setCurrentIndex(max(0, self.lens_combo.findData(st[1].id)))
        self.lens_combo.blockSignals(False)
        enabled = st is not None
        for w in (self.model_combo, self.focal, self.focus, self.grid_host):
            w.setEnabled(enabled)
        if st is None:
            self.info.setText("No lens. Create a camera or a lens first.")
            self._rebuild(None)
            return
        cam, lens, model, params, ctx = st
        self.model_combo.blockSignals(True)
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(lens.model)))
        self.model_combo.blockSignals(False)
        from rexjaw.ui.attribute_editor import display_factor
        from rexjaw.ui.start_dirs import UNITS

        ff, fu = display_factor("focus_m")
        u = fu or UNITS.get("focus", "m")
        self.focus.blockSignals(True)
        self.focus.setSuffix(f" {u}")
        self.focus.setRange(0.01 * ff, 1e6 * ff)
        self.focus.setDecimals(max(2 if ff >= 10 else 3, 2))
        self.focus.blockSignals(False)
        for spin, ch in ((self.focal, "focal_mm"), (self.focus, "focus_m")):
            spin.blockSignals(True)
            spin.setValue(ctx.focal_mm if ch == "focal_mm" else ctx.focus_m * ff)
            animated = ch in lens.curves and len(lens.curves[ch]) or (
                ch == "focal_mm" and cam is not None and len(cam.curves.get("focal", ()))) or (
                ch == "focus_m" and cam is not None and cam.focus_mode == "animated" and len(cam.curves.get("focus_m", ())))
            spin.setReadOnly(bool(animated))
            spin.setToolTip("Animated: edit the curve in the curve editor" if animated else "")
            spin.blockSignals(False)
        cam_txt = f"{cam.name}: filmback {cam.filmback[0]:g} x {cam.filmback[1]:g} mm, " \
                  f"pixel aspect {cam.pixel_aspect:g}" if cam is not None else "no camera uses this lens"
        self.info.setText(f"{cam_txt}. Plate {ctx.width_px} x {ctx.height_px}. "
                          f"Models: {BACKEND_LABELS.get(backend.active(), backend.active())}.")
        self._rebuild(lens)
        for spec in model.params:
            spin, mode, tbl = self._rows[spec.name]
            m = editing.param_mode(lens, spec.name)
            spin.blockSignals(True)
            spin.setValue(float(params.get(spec.name, spec.default)))
            spin.blockSignals(False)
            mode.blockSignals(True)
            mode.setCurrentIndex(editing.MODES.index(m))
            mode.blockSignals(False)
            tbl.setEnabled(m == "dynamic")
            tip = {"static": "Same value on every frame",
                   "animated": f"Keyed per frame (curve dist:{spec.name}); editing sets a key at this frame",
                   "dynamic": "Looked up from focal / focus; editing sets the table entry at the current "
                              "focal / focus"}[m]
            spin.setToolTip(tip)

    def _rebuild(self, lens) -> None:
        key = None if lens is None else (lens.id, lens.model)
        if key == self._struct_key:
            return
        self._struct_key = key
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._rows.clear()
        if lens is None:
            return
        model = get_model(lens.model)
        if not model.params:
            self.grid.addWidget(QLabel("This model has no parameters."), 0, 0)
            return
        for c, h in enumerate(("Parameter", "Value", "Mode", "Range", "")):
            self.grid.addWidget(QLabel(f"<b>{h}</b>"), 0, c)
        for r, spec in enumerate(model.params, start=1):
            self.grid.addWidget(QLabel(spec.label), r, 0)
            spin = self._spin(spec.minimum, spec.maximum, spec.decimals, f" {spec.unit}" if spec.unit else "")
            spin.setSingleStep(max(1e-4, (spec.maximum - spec.minimum) / 1000))
            spin.valueChanged.connect(lambda v, n=spec.name: self.set_param(n, v))
            self.grid.addWidget(spin, r, 1)
            mode = QComboBox()
            for m in editing.MODES:
                mode.addItem(MODE_LABELS[m], m)
            mode.activated.connect(lambda _i, n=spec.name, w=mode: self.set_mode(n, w.currentData()))
            self.grid.addWidget(mode, r, 2)
            self.grid.addWidget(QLabel(f"{spec.minimum:g} .. {spec.maximum:g}"), r, 3)
            tbl = QPushButton("Table...")
            tbl.clicked.connect(lambda _=False, n=spec.name: self.edit_table(n))
            self.grid.addWidget(tbl, r, 4)
            self._rows[spec.name] = (spin, mode, tbl)
        wheel_scrolls(self.grid_host)
        self.grid.setRowStretch(len(model.params) + 1, 1)

    # ---------------------------------------------------------------- edits
    def _set_attr(self, attr: str, value: float) -> None:
        if attr == "focus_m":
            from rexjaw.ui.attribute_editor import display_factor

            value = float(value) / display_factor("focus_m")[0]
        st = self.state()
        if st is None or getattr(st[1], attr) == value:
            return
        try:
            self.session.set_attr(st[1].id, attr, value)
        except Exception as exc:
            log.error("Set %s failed: %s", attr, exc)
            self.refresh()

    def _model_picked(self, _i: int) -> None:
        self.set_model(self.model_combo.currentData())

    def set_model(self, model_name: str) -> None:
        st = self.state()
        if st is None or st[1].model == model_name:
            return
        self._batch(f"Lens model {get_model(model_name).label}", editing.set_model_commands(st[1], model_name))

    def set_param(self, name: str, value: float) -> None:
        st = self.state()
        if st is None:
            return
        cam, lens, _m, params, _c = st
        if abs(float(params.get(name, 0.0)) - value) < 1e-12:
            return
        self._batch(f"Set {name}", editing.set_param_commands(lens, name, value, self.frame, cam))

    def set_mode(self, name: str, mode: str, by: str | None = None) -> None:
        st = self.state()
        if st is None:
            return
        cam, lens = st[0], st[1]
        if mode == "dynamic" and by is None:
            dyn_mode = getattr(lens, "dynamic_mode", "off")
            if dyn_mode in BY:
                by = dyn_mode
            else:
                labels = [BY_LABELS[b] for b in BY]
                choice, ok = QInputDialog.getItem(self, "Dynamic distortion", f"{name} depends on", labels, 0, False)
                if not ok:
                    self.refresh()
                    return
                by = BY[labels.index(choice)]
        self._batch(f"{name}: {MODE_LABELS[mode]}",
                    editing.set_mode_commands(lens, name, mode, self.frame, cam, by or "focal"))

    def edit_table(self, name: str) -> None:
        st = self.state()
        if st is None or name not in st[1].dynamic:
            return
        cam, lens, _m, params, ctx = st
        dlg = DynamicTableDialog(lens.dynamic[name], name, focal_at(cam, lens, self.frame),
                                 float(lens.value("focus_m", self.frame)), float(params.get(name, 0.0)), self)
        if dlg.exec() == QDialog.Accepted:
            self.set_table(name, dlg.result_table())

    def set_table(self, name: str, table: dict) -> None:
        st = self.state()
        if st is None:
            return
        validate_table(table)
        lens = st[1]
        dyn = dict(lens.dynamic)
        dyn[name] = table
        from rexjaw.core.commands import SetData

        self._batch(f"Dynamic table {name}", [SetData(lens.id, "dynamic", dyn)])

    def reset_params(self) -> None:
        st = self.state()
        if st is not None:
            self._batch("Reset lens distortion", editing.reset_commands(st[1]))

    # -------------------------------------------------------------- library
    def save_to_library(self, name: str | None = None) -> Path | None:
        st = self.state()
        if st is None:
            return None
        if name is None:
            name, ok = QInputDialog.getText(self, "Save to Library", "Lens name", text=st[1].name)
            if not ok or not name.strip():
                return None
        path = library_dir() / (safe_filename(name.strip()) + ".json")
        out = save_lens_file(st[1], path, st[0], name=name.strip())
        log.info("Saved lens %s to %s", name, out)
        return out

    def load_from_library(self, path: str | Path | None = None) -> None:
        if path is None:
            items = list_library()
            if not items:
                QMessageBox.information(self, "Lens library", f"The library is empty.\n{library_dir()}")
                return
            labels = [n for n, _ in items]
            choice, ok = QInputDialog.getItem(self, "Load from Library", "Lens", labels, 0, False)
            if not ok:
                return
            path = items[labels.index(choice)][1]
        self.import_file(path)

    def export_file(self, path: str | Path | None = None) -> Path | None:
        st = self.state()
        if st is None:
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export Lens File", safe_filename(st[1].name) + ".json",
                                                  "Lens file (*.json)")
            if not path:
                return None
        return save_lens_file(st[1], path, st[0])

    def import_file(self, path: str | Path | None = None) -> None:
        st = self.state()
        if st is None:
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import Lens File", str(library_dir()), "Lens file (*.json)")
            if not path:
                return
        try:
            data = read_lens_file(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Lens file", str(exc))
            return
        lens, cam = st[1], st[0]
        if cam is not None and "filmback_mm" in data and \
                tuple(map(float, data["filmback_mm"])) != tuple(map(float, cam.filmback)):
            log.warning("Lens %s was calibrated for filmback %s; this camera has %s", data.get("name"),
                        data["filmback_mm"], list(cam.filmback))
        self._batch(f"Load lens {data.get('name', '')}", apply_commands(lens, data))

    def open_library_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(library_dir())))


def install(window):
    editor = LensEditor(window)
    dock = window.add_dock(editor, "Lens Editor", "dock.lens_editor", layouts=())   # Windows > Panels
    dock.hide()

    def show_editor():
        dock.show()
        dock.raise_()
        editor.setFocus()

    m = window.lens_menu
    m.addAction(window.reg.add("lens.editor", "Lens &Editor", show_editor, default="F7"))
    m.addSeparator()
    m.addAction(window.reg.add("lens.library_save", "Save Lens to Library...", lambda: editor.save_to_library()))
    m.addAction(window.reg.add("lens.library_load", "Load Lens from Library...", lambda: editor.load_from_library()))
    m.addAction(window.reg.add("lens.file_export", "Export Lens File...", lambda: editor.export_file()))
    m.addAction(window.reg.add("lens.file_import", "Import Lens File...", lambda: editor.import_file()))
    m.addSeparator()
    editor.dock = dock
    return editor
