"""File > Export: scene export dialog for every format in rexjaw.core.export.

Menu entries (File > Export):
    Scene Export...             Ctrl+E        the dialog, last format
    Repeat Last Export          Ctrl+Shift+E  same format, file and options, no dialog
    2D Tracks...                Ctrl+Alt+E    the dialog with "2D Tracks" chosen
    <one entry per format>                    the dialog with that format chosen
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.export import ExportOptions, export_scene, formats, get_format
from rexjaw.core.export.transforms import UNIT_METRES
from rexjaw.ui.extensions.pipeline_common import default_dir, recall, remember

log = logging.getLogger(__name__)
VERIFIABLE = ("maya", "nuke", "fbx", "blender")


def _path_row(edit: QLineEdit, pick) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(edit, 1)
    b = QPushButton("...")
    b.setFixedWidth(28)
    b.clicked.connect(pick)
    h.addWidget(b)
    return w


class ExportDialog(QDialog):
    """Target, file, cameras, frame range, units, scene scale and plate/STMap paths."""

    def __init__(self, window, fmt: str = ""):
        super().__init__(window)
        self.win = window
        self.setWindowTitle("Export Scene")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        lay.addLayout(form)

        self.format = QComboBox()
        for f in formats():
            self.format.addItem(f.label, f.name)
        form.addRow("Target", self.format)
        self.path = QLineEdit()
        form.addRow("File", _path_row(self.path, self._pick_file))
        self.cameras = QListWidget()
        self.cameras.setMaximumHeight(80)
        form.addRow("Cameras", self.cameras)
        rng = QWidget()
        rh = QHBoxLayout(rng)
        rh.setContentsMargins(0, 0, 0, 0)
        self.first, self.last, self.shift = QSpinBox(), QSpinBox(), QSpinBox()
        for sb in (self.first, self.last, self.shift):
            sb.setRange(-10_000_000, 10_000_000)
        self.use_range = QCheckBox("Custom")
        for wdg in (self.use_range, QLabel("first"), self.first, QLabel("last"), self.last):
            rh.addWidget(wdg)
        form.addRow("Frame range", rng)
        form.addRow("Frame shift", self.shift)
        self.units = QComboBox()
        self.units.addItem("Format default", "")
        for u in UNIT_METRES:
            self.units.addItem(u, u)
        form.addRow("Units", self.units)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(1e-6, 1e6)
        self.scale.setDecimals(6)
        self.scale.setValue(1.0)
        form.addRow("Scene scale", self.scale)
        self.plate = QLineEdit()
        self.plate.setPlaceholderText("camera footage")
        form.addRow("Plate", _path_row(self.plate, lambda: self._pick_into(self.plate, "Plate")))
        ov = QWidget()
        oh = QHBoxLayout(ov)
        oh.setContentsMargins(0, 0, 0, 0)
        self.ovx, self.ovy = QDoubleSpinBox(), QDoubleSpinBox()
        for sb in (self.ovx, self.ovy):
            sb.setRange(1.0, 4.0)
            sb.setDecimals(5)
            sb.setValue(1.0)
            oh.addWidget(sb)
        form.addRow("Plate overscan (x, y)", ov)
        self.stmap = QLineEdit()
        self.stmap.setPlaceholderText("<file folder>/stmap/<camera>_undistort.####.exr")
        form.addRow("Nuke undistort STMap", _path_row(self.stmap, lambda: self._pick_into(self.stmap, "STMap")))
        self.rd_stmap = QLineEdit()
        self.rd_stmap.setPlaceholderText("<file folder>/stmap/<camera>_redistort.####.exr")
        form.addRow("Nuke redistort STMap",
                    _path_row(self.rd_stmap, lambda: self._pick_into(self.rd_stmap, "STMap")))
        self.profile = QLineEdit()
        self.profile.setPlaceholderText("built-in LDPK node mapping")
        form.addRow("Nuke lens node profile", _path_row(self.profile, lambda: self._pick_into(self.profile, "JSON")))
        self.points = QCheckBox("Points")
        self.groups = QCheckBox("Object groups")
        self.meshes = QCheckBox("Meshes")
        self.solved = QCheckBox("Solved points only")
        self.verify = QCheckBox("Re-read and verify after export")
        inc = QWidget()
        ih = QHBoxLayout(inc)
        ih.setContentsMargins(0, 0, 0, 0)
        for cb in (self.points, self.groups, self.meshes, self.solved):
            cb.setChecked(cb is not self.solved)
            ih.addWidget(cb)
        form.addRow("Include", inc)
        form.addRow("", self.verify)
        self.report = QLabel()
        self.report.setWordWrap(True)
        self.report.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.report)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        self.b_export = bb.addButton("Export", QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.do_export)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.format.currentIndexChanged.connect(self._format_changed)
        self.refresh()
        self.load(recall("export"))
        if fmt:
            self.set_format(fmt)

    # --------------------------------------------------------------- state
    def refresh(self) -> None:
        self.cameras.clear()
        p = self.win.session.project
        for c in p.cameras:
            it = QListWidgetItem(c.name)
            it.setData(Qt.UserRole, c.id)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            self.cameras.addItem(it)
        if p.cameras:
            c = p.cameras[0]
            self.first.setValue(c.first_frame + c.frame_offset)
            self.last.setValue(c.last_frame + c.frame_offset)

    def set_format(self, name: str) -> None:
        i = self.format.findData(name)
        if i >= 0:
            self.format.setCurrentIndex(i)

    def _format_changed(self) -> None:
        f = get_format(self.format.currentData())
        cur = self.path.text()
        stem = Path(cur).with_suffix("") if cur else Path(default_dir(self.win)) / (
            self.win.session.path.stem if self.win.session.path else "shot")
        stem_s = str(stem)
        for suf in (".rjx", "_blender", "_houdini"):
            stem_s = stem_s[: -len(suf)] if stem_s.endswith(suf) else stem_s
        extra = {"blender": "_blender", "houdini": "_houdini"}.get(f.name, "")
        self.path.setText(stem_s + extra + f.extension)
        self.verify.setEnabled(f.name in VERIFIABLE)

    def _pick_file(self) -> None:
        f = get_format(self.format.currentData())
        p, _ = QFileDialog.getSaveFileName(self, "Export to", self.path.text(), f"{f.label} (*{f.extension})")
        if p:
            self.path.setText(p)

    def _pick_into(self, edit: QLineEdit, what: str) -> None:
        p, _ = QFileDialog.getOpenFileName(self, what, edit.text() or default_dir(self.win))
        if p:
            edit.setText(p)

    def options(self) -> ExportOptions:
        ids = [self.cameras.item(i).data(Qt.UserRole) for i in range(self.cameras.count())
               if self.cameras.item(i).checkState() == Qt.Checked]
        o = ExportOptions(
            camera_ids=ids if len(ids) != self.cameras.count() else [],
            first=self.first.value() if self.use_range.isChecked() else None,
            last=self.last.value() if self.use_range.isChecked() else None,
            frame_shift=self.shift.value(), units=self.units.currentData() or "",
            scale=self.scale.value(), plate_path=self.plate.text().strip(),
            overscan=(self.ovx.value(), self.ovy.value()),
            include_points=self.points.isChecked(), include_groups=self.groups.isChecked(),
            include_meshes=self.meshes.isChecked(), solved_only=self.solved.isChecked(),
            stmap_path=self.stmap.text().strip(), redistort_stmap_path=self.rd_stmap.text().strip(),
            ld_profile=self.profile.text().strip(),
            shot_name=self.win.session.path.stem if self.win.session.path else "")
        return o

    def load(self, d: dict) -> None:
        if not d:
            return
        self.set_format(d.get("format", ""))
        if d.get("path"):
            self.path.setText(d["path"])
        o = ExportOptions.from_dict(d.get("options", {}))
        self.shift.setValue(o.frame_shift)
        i = self.units.findData(o.units)
        self.units.setCurrentIndex(max(i, 0))
        self.scale.setValue(o.scale)
        self.ovx.setValue(o.overscan[0])
        self.ovy.setValue(o.overscan[1])
        self.points.setChecked(o.include_points)
        self.groups.setChecked(o.include_groups)
        self.meshes.setChecked(o.include_meshes)
        self.solved.setChecked(o.solved_only)
        self.profile.setText(o.ld_profile)

    # --------------------------------------------------------------- export
    def do_export(self):
        fmt = self.format.currentData()
        path = self.path.text().strip()
        if not path:
            self.report.setText("Choose a file to export to.")
            return None
        opts = self.options()
        try:
            res = export_scene(self.win.session.project, fmt, path, opts)
        except Exception as exc:
            log.exception("Export failed")
            self.report.setText(f"Export failed: {exc}")
            return None
        lines = [f"Wrote {len(res.files)} file(s): {', '.join(os.path.basename(f) for f in res.files[:6])}"]
        lines += res.notes
        if self.verify.isChecked() and fmt in VERIFIABLE:
            from rexjaw.core.export.readback import verify

            v = verify(self.win.session.project, fmt, res.files[0], opts)
            lines.append(f"Verified: camera channels within {v['channel_error']:.2e}, "
                         f"projection within {v['projection_error_px']:.2e} px "
                         f"({v['frames']} frames, {v['points']} points)")
        self.report.setText("\n".join(lines))
        remember("export", {"format": fmt, "path": path, "options": opts.to_dict()})
        log.info("Exported %s to %s", fmt, path)
        self.win.statusBar().showMessage(f"Exported {fmt}: {path}", 5000)
        self.last_result = res
        return res


def repeat_last(window):
    d = recall("export")
    if not d.get("path"):
        open_dialog(window)
        return None
    opts = ExportOptions.from_dict(d.get("options", {}))
    try:
        res = export_scene(window.session.project, d["format"], d["path"], opts)
    except Exception as exc:
        log.error("Export failed: %s", exc)
        return None
    window.statusBar().showMessage(f"Exported {d['format']}: {d['path']}", 5000)
    log.info("Exported %s to %s", d["format"], d["path"])
    return res


def open_dialog(window, fmt: str = "") -> ExportDialog:
    dlg = window.extensions.get("pipeline_export", {}).get("dialog") if isinstance(
        window.extensions.get("pipeline_export"), dict) else None
    if dlg is None:
        dlg = ExportDialog(window, fmt)
        state = window.extensions.get("pipeline_export")
        if isinstance(state, dict):
            state["dialog"] = dlg
    else:
        dlg.refresh()
        if fmt:
            dlg.set_format(fmt)
    dlg.show()
    dlg.raise_()
    return dlg


def install(window):
    reg = window.reg
    m = window.export_menu
    m.addAction(reg.add("pipeline.export", "Scene &Export...", lambda: open_dialog(window),
                        "Export the scene to another package", default="Ctrl+Alt+P"))
    m.addAction(reg.add("pipeline.export_again", "&Repeat Last Export", lambda: repeat_last(window),
                        "Export again with the last format, file and options", default="Ctrl+Shift+E"))
    m.addAction(reg.add("pipeline.export_tracks", "2D &Tracks...", lambda: open_dialog(window, "tracks"),
                        "Export 2D tracks for compositing trackers", default="Ctrl+Alt+E"))
    m.addSeparator()
    for f in formats():
        m.addAction(reg.add(f"pipeline.export.{f.name}", f"{f.label}...",
                            lambda name=f.name: open_dialog(window, name), f.description))
    return {"dialog": None}
