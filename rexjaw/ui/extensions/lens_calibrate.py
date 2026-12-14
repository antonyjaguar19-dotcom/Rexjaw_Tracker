"""Lens Calibration panel: grid-chart calibration, straight-line calibration
(with its viewport drawing tool) and lens metadata import.

Straight lines are kept in Project.extra["lens_lines"] = {lens_id: [{"camera":
id, "frame": n, "points": [[x, y], ...]}]} in plate pixels, so they are saved
with the project and every edit is undoable.
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.commands import SetAttr, SetCurve
from rexjaw.core.lens import editing
from rexjaw.core.lens.calib_grid import calibrate_grid, default_solve, detect_grid
from rexjaw.core.lens.calib_lines import line_residuals, solve_lines
from rexjaw.core.lens.metadata import FOCUS_UNITS, metadata_curves, read_metadata
from rexjaw.ui.extensions.lens_editor import lens_state

log = logging.getLogger("rexjaw.lens")
LINES_KEY = "lens_lines"


class LineTool:
    """Viewport tool: click to add points, double-click / Enter / right-click
    to finish the line, Backspace removes the last point, Esc cancels."""

    def __init__(self, panel: "LensCalibration"):
        self.panel = panel
        self.points: list[list[float]] = []
        self.hover: tuple[float, float] | None = None

    def _plate(self, ix, iy):
        return [float(v) for v in self.panel.window.viewport.view_to_plate([[ix, iy]])[0]]

    def press(self, e, ix, iy):
        if e.button() == Qt.LeftButton:
            p = self._plate(ix, iy)
            if np.isfinite(p).all():
                self.points.append(p)
            return True
        if e.button() == Qt.RightButton and self.points:
            self.finish()
            return True
        return False

    def move(self, e, ix, iy):
        self.hover = (ix, iy)
        return bool(self.points)

    def double_click(self, e, ix, iy):
        self.finish()
        return True

    def key(self, e):
        k = e.key()
        if k in (Qt.Key_Return, Qt.Key_Enter):
            self.finish()
        elif k == Qt.Key_Backspace and self.points:
            self.points.pop()
        elif k == Qt.Key_Escape:
            self.points = []
        else:
            return False
        return True

    def finish(self):
        pts, self.points = self.points, []
        if len(pts) >= 2:
            self.panel.add_line(pts)


class LensCalibration(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.session = window.session
        self.tool = LineTool(self)
        self.detections: dict[int, object] = {}     # frame -> GridDetection
        self.grid_result = None
        self.line_rms: list[float] = []
        self._param_key = None
        self.show_matrix = True       # Distortion Grid window: View > Show Matrix

        lay = QVBoxLayout(self)
        self.target = QLabel()
        lay.addWidget(self.target)
        pbox = QGroupBox("Parameters to solve")
        pl = QVBoxLayout(pbox)
        self.param_list = QListWidget()
        self.param_list.setMaximumHeight(150)
        pl.addWidget(self.param_list)
        lay.addWidget(pbox)

        gbox = QGroupBox("Grid chart")
        gl = QVBoxLayout(gbox)
        form = QFormLayout()
        row = QHBoxLayout()
        self.cols = QSpinBox()
        self.cols.setRange(3, 60)
        self.cols.setValue(9)
        self.rows = QSpinBox()
        self.rows.setRange(3, 60)
        self.rows.setValue(6)
        row.addWidget(self.cols)
        row.addWidget(QLabel("x"))
        row.addWidget(self.rows)
        form.addRow("Inner corners", row)
        gl.addLayout(form)
        self.frame_list = QListWidget()
        self.frame_list.setMaximumHeight(90)
        gl.addWidget(self.frame_list)
        row = QHBoxLayout()
        for text, fn in (("Add Current Frame", self.add_current_frame), ("Remove Frame", self.remove_frame),
                         ("Detect Chart", self.detect)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            row.addWidget(b)
        gl.addLayout(row)
        self.solve_focal = QCheckBox("Also solve the focal length (chart must be at an angle)")
        self.solve_focal.setChecked(True)
        gl.addWidget(self.solve_focal)
        b = QPushButton("Calibrate from Chart")
        b.clicked.connect(lambda: self.calibrate())
        gl.addWidget(b)
        self.grid_label = QLabel()
        self.grid_label.setWordWrap(True)
        gl.addWidget(self.grid_label)
        lay.addWidget(gbox)

        lbox = QGroupBox("Straight lines")
        ll = QVBoxLayout(lbox)
        self.draw_btn = QPushButton("Draw Lines")
        self.draw_btn.setCheckable(True)
        self.draw_btn.toggled.connect(self.set_drawing)
        ll.addWidget(self.draw_btn)
        ll.addWidget(QLabel("Click along an edge that is straight in reality; double-click, Enter or "
                            "right-click ends the line. Backspace removes a point, Esc cancels."))
        self.line_list = QListWidget()
        self.line_list.setMaximumHeight(110)
        ll.addWidget(self.line_list)
        row = QHBoxLayout()
        for text, fn in (("Delete Line", self.delete_line), ("Clear Lines", self.clear_lines),
                         ("Straighten Lines", self.straighten)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            row.addWidget(b)
        ll.addLayout(row)
        self.line_label = QLabel()
        self.line_label.setWordWrap(True)
        ll.addWidget(self.line_label)
        lay.addWidget(lbox)
        lay.addStretch(1)

        self.session.subscribe(self.refresh)
        window.active_camera_changed.connect(lambda _c: self.refresh())
        window.playback.frame_changed.connect(lambda _f: window.viewport.update())
        window.viewport.overlays.append(self.draw_overlay)
        self.refresh()

    # ---------------------------------------------------------------- state
    def state(self):
        return lens_state(self.window)

    def solve_names(self) -> list[str]:
        out = []
        for i in range(self.param_list.count()):
            it = self.param_list.item(i)
            if it.checkState() == Qt.Checked:
                out.append(it.data(Qt.UserRole))
        return out

    def set_solve_names(self, names) -> None:
        for i in range(self.param_list.count()):
            it = self.param_list.item(i)
            it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in names else Qt.Unchecked)

    def lines(self) -> list[dict]:
        st = self.state()
        if st is None:
            return []
        return list(self.session.project.extra.get(LINES_KEY, {}).get(st[1].id, []))

    def _set_lines(self, lines: list[dict], label: str) -> None:
        st = self.state()
        if st is None:
            return
        extra = copy.deepcopy(self.session.project.extra)
        extra.setdefault(LINES_KEY, {})[st[1].id] = lines
        self.session.set_data(self.session.project.id, "extra", extra, label)

    def refresh(self) -> None:
        st = self.state()
        if st is None:
            self.target.setText("No lens.")
            self.param_list.clear()
            self._param_key = None
            self.line_list.clear()
            return
        cam, lens, model, _p, _c = st
        self.target.setText(f"Calibrating <b>{lens.name}</b> ({model.label})")
        key = (lens.id, lens.model)
        if key != self._param_key:
            self._param_key = key
            self.param_list.clear()
            defaults = default_solve(lens.model)
            for spec in model.params:
                it = QListWidgetItem(spec.label)
                it.setData(Qt.UserRole, spec.name)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if spec.name in defaults else Qt.Unchecked)
                self.param_list.addItem(it)
            self.detections.clear()
            self.grid_result = None
            self.line_rms = []
        self.line_list.clear()
        for i, ln in enumerate(self.lines()):
            res = f", {self.line_rms[i]:.3f} px" if i < len(self.line_rms) else ""
            self.line_list.addItem(f"Line {i + 1}: frame {ln['frame']}, {len(ln['points'])} points{res}")

    # ------------------------------------------------------------ grid chart
    def add_current_frame(self, frame: int | None = None) -> None:
        f = int(self.window.playback.frame if frame is None else frame)
        existing = {self.frame_list.item(i).data(Qt.UserRole) for i in range(self.frame_list.count())}
        if f not in existing:
            it = QListWidgetItem(f"Frame {f}")
            it.setData(Qt.UserRole, f)
            self.frame_list.addItem(it)

    def remove_frame(self) -> None:
        for it in self.frame_list.selectedItems():
            self.detections.pop(it.data(Qt.UserRole), None)
            self.frame_list.takeItem(self.frame_list.row(it))
        self.window.viewport.update()

    def frames(self) -> list[int]:
        return [self.frame_list.item(i).data(Qt.UserRole) for i in range(self.frame_list.count())]

    def detect(self, images: dict[int, np.ndarray] | None = None) -> int:
        """Find the chart on every listed frame. `images` (frame -> image)
        bypasses loading plates (scripts and tests). Returns frames found."""
        st = self.state()
        if st is None:
            return 0
        cam = st[0]
        if not self.frames():
            self.add_current_frame()
        pattern = (self.cols.value(), self.rows.value())
        self.detections.clear()
        found = 0
        for i, f in enumerate(self.frames()):
            img = images.get(f) if images is not None else (
                self.window.plates.frame_blocking(cam, f, 1) if cam is not None and cam.footage else None)
            it = self.frame_list.item(i)
            if img is None:
                it.setText(f"Frame {f}: no image")
                continue
            det = detect_grid(img, pattern, f)
            if det is None:
                it.setText(f"Frame {f}: chart not found")
                continue
            self.detections[f] = det
            found += 1
            it.setText(f"Frame {f}: {len(det.corners)} corners")
        self.grid_label.setText(f"Chart found on {found} of {len(self.frames())} frames.")
        self.window.viewport.update()
        return found

    def calibrate(self):
        st = self.state()
        if st is None or not self.detections:
            self.grid_label.setText("Detect the chart first.")
            return None
        cam, lens, model, params, ctx = st
        names = self.solve_names()
        if not names and not self.solve_focal.isChecked():
            self.grid_label.setText("Choose parameters to solve.")
            return None
        dets = [self.detections[f] for f in sorted(self.detections)]
        try:
            res = calibrate_grid(lens.model, dets, ctx, params, names, self.solve_focal.isChecked())
        except Exception as exc:
            log.exception("Chart calibration failed")
            self.grid_label.setText(f"Calibration failed: {exc}")
            return None
        self.grid_result = res
        frame = int(self.window.playback.frame)
        cmds = editing.apply_values_commands(lens, res.params, frame, cam)
        txt_f = ""
        if self.solve_focal.isChecked():
            f_val = float(np.clip(round(res.focal_mm, 6), 0.1, 5000.0))
            animated = "focal_mm" in lens.curves and len(lens.curves["focal_mm"])
            if animated:
                cmds.append(SetCurve(lens.id, "focal_mm", editing._key_curve(lens.curves["focal_mm"], frame,
                                                                             f_val)))
            else:
                cmds.append(SetAttr(lens.id, "focal_mm", f_val))
            txt_f = f", focal {f_val:.3f} mm"
        self.session.batch("Calibrate lens from chart", cmds)
        per = ", ".join(f"frame {f}: {v:.3f}" for f, v in sorted(res.per_frame_rms.items()))
        self.grid_label.setText(f"Residual {res.rms_px:.3f} px RMS, {res.max_px:.3f} px max{txt_f}. ({per})")
        log.info("Chart calibration: %.3f px RMS, %.3f px max%s", res.rms_px, res.max_px, txt_f)
        self.window.viewport.update()
        return res

    # -------------------------------------------------------- straight lines
    def set_drawing(self, on: bool) -> None:
        vp = self.window.viewport
        if on:
            vp.set_tool(self.tool)
            vp.setFocus()
        elif vp.tool is self.tool:
            self.tool.points = []
            vp.set_tool(None)
        if self.draw_btn.isChecked() != on:
            self.draw_btn.blockSignals(True)
            self.draw_btn.setChecked(on)
            self.draw_btn.blockSignals(False)

    def toggle_drawing(self) -> None:
        self.set_drawing(self.window.viewport.tool is not self.tool)

    def add_line(self, points) -> None:
        st = self.state()
        if st is None:
            return
        cam = st[0]
        lines = self.lines()
        lines.append({"camera": cam.id if cam is not None else "", "frame": int(self.window.playback.frame),
                      "points": [[float(x), float(y)] for x, y in points]})
        self.line_rms = []
        self._set_lines(lines, "Add straight line")

    def delete_line(self) -> None:
        rows = sorted({self.line_list.row(it) for it in self.line_list.selectedItems()}, reverse=True)
        if not rows:
            return
        lines = self.lines()
        for r in rows:
            del lines[r]
        self.line_rms = []
        self._set_lines(lines, "Delete straight line")

    def clear_lines(self) -> None:
        if self.lines():
            self.line_rms = []
            self._set_lines([], "Clear straight lines")

    def straighten(self):
        st = self.state()
        if st is None:
            return None
        cam, lens, model, params, ctx = st
        lines = [np.array(l["points"]) for l in self.lines()]
        names = self.solve_names()
        try:
            res = solve_lines(lens.model, lines, ctx, params, names)
        except Exception as exc:
            self.line_label.setText(str(exc))
            return None
        self.line_rms = res.per_line_rms
        self.session.batch("Straighten lines", editing.apply_values_commands(
            lens, res.params, int(self.window.playback.frame), cam))
        self.line_label.setText(f"Residual {res.rms_px:.3f} px RMS over {len(lines)} lines.")
        log.info("Straight-line calibration: %.3f px RMS", res.rms_px)
        self.refresh()
        return res

    # --------------------------------------------------------------- overlay
    def draw_overlay(self, p, xf, frame) -> None:
        vp = self.window.viewport

        def to_w(xy):
            v = vp.plate_to_view(np.asarray(xy, np.float64).reshape(-1, 2))
            return [QPointF(*xf.image_to_widget(x, y)) for x, y in v if np.isfinite(x) and np.isfinite(y)]

        st = self.state()
        cam_id = st[0].id if st is not None and st[0] is not None else ""
        lines = self.lines()
        if lines:
            resid = None
            if st is not None and self.line_rms:
                resid = line_residuals(st[1].model, [np.array(l["points"]) for l in lines], st[3], st[4])
            for i, ln in enumerate(lines):
                if ln.get("camera", "") not in ("", cam_id) or ln["frame"] != frame:
                    continue
                pts = to_w(ln["points"])
                if len(pts) < 2:
                    continue
                p.setPen(QPen(QColor(90, 200, 250), 1.5))
                path = QPainterPath(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                p.drawPath(path)
                for q in pts:
                    p.drawEllipse(q, 2.5, 2.5)
                label = f"{i + 1}"
                if resid is not None and i < len(self.line_rms):
                    label += f"  {self.line_rms[i]:.2f}px"
                p.drawText(pts[0] + QPointF(6, -6), label)
        if self.tool.points and vp.tool is self.tool:
            pts = to_w(self.tool.points)
            p.setPen(QPen(QColor(255, 204, 51), 1.5, Qt.DashLine))
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            if self.tool.hover is not None:
                path.lineTo(QPointF(*xf.image_to_widget(*self.tool.hover)))
            p.drawPath(path)
        det = self.detections.get(frame) if self.show_matrix else None
        if det is not None:
            p.setPen(QPen(QColor(80, 220, 120), 1))
            for q in to_w(det.corners):
                p.drawLine(q + QPointF(-4, 0), q + QPointF(4, 0))
                p.drawLine(q + QPointF(0, -4), q + QPointF(0, 4))
            res = self.grid_result
            if res is not None:
                idx = sorted(self.detections).index(frame)
                if idx < len(res.residuals):
                    p.setPen(QPen(QColor(255, 80, 80), 1))
                    a = to_w(det.corners)
                    b = to_w(det.corners + 20 * res.residuals[idx])
                    for qa, qb in zip(a, b):
                        p.drawLine(qa, qb)

    # -------------------------------------------------------------- metadata
    def import_metadata(self, path: str | Path | None = None, focus_unit: str | None = None,
                        frame_offset: int = 0) -> int:
        st = self.state()
        if st is None:
            QMessageBox.information(self, "Lens metadata", "Create a camera or a lens first.")
            return 0
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import Lens Metadata", "",
                                                  "Lens metadata (*.csv *.json *.txt)")
            if not path:
                return 0
        if focus_unit is None:
            units = list(FOCUS_UNITS)
            u, ok = QInputDialog.getItem(self, "Lens metadata", "Focus distance unit (if the file does not say)",
                                         units, 0, False)
            if not ok:
                return 0
            focus_unit = u
        try:
            meta = read_metadata(path, focus_unit)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Lens metadata", f"Could not read {path}: {exc}")
            return 0
        lens = st[1]
        curves = metadata_curves(meta, frame_offset)
        self.session.batch("Import lens metadata", [SetCurve(lens.id, ch, c) for ch, c in curves.items()])
        log.info("Lens metadata: %d frames, channels %s from %s", len(meta), ", ".join(curves), path)
        return len(meta)


def install(window):
    panel = LensCalibration(window)
    dock = window.add_dock(panel, "Lens Calibration", "dock.lens_calibration", layouts=())   # Windows > Panels
    dock.hide()

    def show_panel():
        dock.show()
        dock.raise_()
        panel.setFocus()

    m = window.lens_menu
    m.addAction(window.reg.add("lens.calibration", "Lens &Calibration", show_panel))
    m.addAction(window.reg.add("lens.line_tool", "Draw Straight Lines", panel.toggle_drawing, default="Alt+F7"))
    window.import_menu.addAction(window.reg.add("import.lens_metadata", "Lens Metadata (CSV/JSON)...",
                                                lambda: panel.import_metadata()))
    panel.dock = dock
    return panel
