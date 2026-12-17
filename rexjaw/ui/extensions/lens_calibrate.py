"""Lens Calibration: the guide beside the plate in the Distortion Grid window (F3).

The artist picks one of two ways to measure a lens and follows numbered steps:

* Grid Chart: Find Chart lays the grid over a checkerboard by itself (or Place
  by Hand, fit the small grid and Grow to Fill), then Calculate Lens.
* Straight Lines: click both ends of edges that are straight in reality; the
  line follows the edge between the clicks. Then Calculate Lens.

The grids are the Distortion Grid window's matrices (rexjaw/core/lens/matrix.py),
one per frame. Straight lines are kept in Project.extra["lens_lines"] =
{lens_id: [{"camera": id, "frame": n, "points": [[x, y], ...]}]} in plate
pixels. Both are saved with the project and every edit is undoable.
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.commands import SetAttr, SetCurve
from rexjaw.core.lens import editing, get_model
from rexjaw.core.lens import matrix as MX
from rexjaw.core.lens.calib_grid import FOCAL_SURE, calibrate_robust, default_solve
from rexjaw.core.lens.calib_lines import coverage, default_lines, solve_lines, trace_edge
from rexjaw.core.lens.metadata import FOCUS_UNITS, metadata_curves, read_metadata
from rexjaw.core.scene import LENS_MODELS
from rexjaw.ui.extensions.lens_editor import lens_state
from rexjaw.ui.fold import FoldSection

log = logging.getLogger("rexjaw.lens")
LINES_KEY = "lens_lines"
START_MODEL = "radial_standard_deg4"      # for a camera without a lens or a lens without a model
BAD_FIT_PX = 5.0                          # a fit this far off is a wrong grid or line, not a lens
GOOD_LINES = 6


def verdict(rms: float) -> str:
    return "Good" if rms < 0.4 else "Usable" if rms < 1.2 else "Poor"


class LineTool:
    """Viewport tool: click both ends of a straight edge and the line follows
    the edge. Where the edge is not clear, more clicks along it and Enter
    (double-click, right-click) end the line. Backspace removes the last point,
    Esc cancels."""

    def __init__(self, panel: "LensCalibration"):
        self.panel = panel
        self.points: list[list[float]] = []
        self.hover: tuple[float, float] | None = None

    @property
    def drawing(self) -> bool:
        """A line is begun: Enter, Backspace and Esc are for it (see Viewport2D.event)."""
        return bool(self.points)

    def _plate(self, ix, iy):
        return [float(v) for v in self.panel.window.viewport.view_to_plate([[ix, iy]])[0]]

    def press(self, e, ix, iy):
        if e.button() == Qt.LeftButton:
            p = self._plate(ix, iy)
            if np.isfinite(p).all():
                self.points.append(p)
                self._follow()
            return True
        if e.button() == Qt.RightButton and self.points:
            self.finish()
            return True
        return False

    def _follow(self) -> None:
        """Two clicks or more: done as soon as the edge between them is found."""
        if len(self.points) < 2:
            return
        edge = self.panel.traced(self.points)
        if edge is not None:
            self.points = []
            self.panel.add_line(edge)
        elif self.panel.follow.isChecked() and self.panel.has_image():
            self.panel.say("No clear edge between these clicks. Click a few more points along the edge, "
                           "then press Enter (Esc starts over).")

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
        if not self.points:                       # the edge was found at the last click
            return
        if len(self.points) < 3:
            self.panel.say("A line needs at least three points along the edge: click more, then press Enter.")
            return
        pts, self.points = self.points, []
        self.panel.add_line(pts)


def _text(s: str = "") -> QLabel:
    lab = QLabel(s)
    lab.setWordWrap(True)
    return lab


def _step(n: int, title: str) -> QLabel:
    lab = QLabel(f"<b>{n}.&nbsp; {title}</b>")
    lab.setContentsMargins(0, 8, 0, 0)
    return lab


class LensCalibration(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.session = window.session
        self.tool = LineTool(self)
        self.grid_result = None
        self._used: list = []                       # the detections of grid_result
        self._grids_key = None
        self.line_rms: list[float] = []
        self._param_key = None
        self._ticks: dict[tuple, list[str]] = {}    # (model, method) -> parameters ticked by the artist
        self.method = "grid"
        self.show_matrix = True       # Distortion Grid window: View > Show Matrix

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        self.target = _text()
        lay.addWidget(self.target)
        row = QHBoxLayout()
        self.model_box = QComboBox()
        self.model_box.setMinimumContentsLength(10)
        self.model_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model_box.setToolTip("Radial for normal (spherical) lenses, Anamorphic for squeezed plates, "
                                  "Fisheye for very wide lenses")
        for name in LENS_MODELS:
            self.model_box.addItem("Choose a lens model..." if name == "none" else get_model(name).label, name)
        self.model_box.activated.connect(lambda _i: self.set_model(self.model_box.currentData()))
        row.addWidget(QLabel("Model"))
        row.addWidget(self.model_box, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(2)
        self.tabs = {}
        for key, text, tip in (("grid", "Grid Chart", "You have footage of a checkerboard shot with this lens"),
                               ("lines", "Straight Lines", "No chart: use edges in the shot that are straight "
                                                           "in reality, like a building")):
            b = QPushButton(text)
            b.setObjectName("wideToggle")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, key=key: self.set_method(key, start=True))
            row.addWidget(b, 1)
            self.tabs[key] = b
        lay.addLayout(row)
        self.pages = {"grid": self._grid_page(), "lines": self._lines_page()}
        for page in self.pages.values():
            lay.addWidget(page)

        fold = FoldSection("Advanced: Parameters to Solve", False)
        self.param_list = QListWidget()
        self.param_list.setMaximumHeight(150)
        self.param_list.itemChanged.connect(self._ticked)
        fold.form.addRow(_text("The ticked values are calculated, the others stay as they are. "
                               "The default suits most lenses."))
        fold.form.addRow(self.param_list)
        lay.addWidget(fold)
        lay.addStretch(1)

        self.session.subscribe(self.refresh)
        window.active_camera_changed.connect(lambda _c: self.refresh())
        window.playback.frame_changed.connect(lambda _f: (self._show_status(), window.viewport.update()))
        window.viewport.overlays.append(self.draw_overlay)
        self.set_method("grid")
        self.refresh()

    # ---------------------------------------------------------------- pages
    def _button(self, text: str, fn, tip: str = "", big: bool = False) -> QPushButton:
        b = QPushButton(text)
        if big:
            b.setObjectName("bigButton")
        b.setFocusPolicy(Qt.NoFocus)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False: fn())
        return b

    @staticmethod
    def _row(lay, *widgets) -> None:
        row = QHBoxLayout()
        row.setSpacing(4)
        for w in widgets:
            row.addWidget(w, 1)
        lay.addLayout(row)

    def _check_step(self, lay, n: int) -> QPushButton:
        lay.addWidget(_step(n, "Check it"))
        b = QPushButton("Show Undistorted Plate")
        b.setCheckable(True)
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(lambda _c=False: self._toggle_undistort())
        lay.addWidget(b)
        lay.addWidget(_text("Edges that are straight in reality must now look straight."))
        return b

    def _grid_page(self) -> QWidget:
        page = QWidget()
        gl = QVBoxLayout(page)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(_step(1, "Find the checkerboard"))
        gl.addWidget(_text("Go to a sharp frame where the chart fills most of the image."))
        self.find_btn = self._button("Find Chart", self.find_chart, "Lay the grid over the checkerboard on this "
                                     "frame. Its size does not matter and it may run out of the image.", True)
        gl.addWidget(self.find_btn)
        self.hand_btn = self._button("Place by Hand", self.place_by_hand, "A small grid in the middle of the image: "
                                     "drag its corners onto corners of the chart (Reset Matrix)")
        self.grow_btn = self._button("Grow to Fill", self.grow, "Add rows and columns for as long as they land on "
                                     "corners of the chart")
        self._row(gl, self.hand_btn, self.grow_btn)
        self.grid_hint = _text()
        gl.addWidget(self.grid_hint)
        gl.addWidget(_step(2, "Add more frames (optional)"))
        gl.addWidget(_text("Two or three frames with the chart at different angles are safer, and also "
                           "measure the focal length."))
        self.frame_list = QListWidget()
        self.frame_list.setMaximumHeight(70)
        self.frame_list.itemClicked.connect(lambda it: self.window.playback.seek(it.data(Qt.UserRole)))
        gl.addWidget(self.frame_list)
        self.remove_btn = self._button("Remove Grid of This Frame", self.remove_frame)
        gl.addWidget(self.remove_btn)
        gl.addWidget(_step(3, "Calculate"))
        self.solve_focal = QCheckBox("Also measure the focal length")
        self.solve_focal.setToolTip("Works when the chart is seen at an angle. Seen square-on it says nothing about "
                                    "the focal length, which then stays as it is.")
        self.solve_focal.setChecked(True)
        gl.addWidget(self.solve_focal)
        self.calc_btn = self._button("Calculate Lens", self.calibrate, "Calc Distortion/Camera Geometry", True)
        gl.addWidget(self.calc_btn)
        self.grid_label = _text()
        self.grid_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        gl.addWidget(self.grid_label)
        self.check_grid = self._check_step(gl, 4)
        return page

    def _lines_page(self) -> QWidget:
        page = QWidget()
        ll = QVBoxLayout(page)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(_step(1, "Draw along straight edges"))
        ll.addWidget(_text("Click both ends of a long edge that is straight in reality: a wall, a ledge, a door "
                           "frame. The line follows the edge between the clicks."))
        self.draw_btn = QPushButton("Draw Lines")
        self.draw_btn.setObjectName("wideToggle")
        self.draw_btn.setCheckable(True)
        self.draw_btn.setFocusPolicy(Qt.NoFocus)
        self.draw_btn.toggled.connect(self.set_drawing)
        ll.addWidget(self.draw_btn)
        self.follow = QCheckBox("Follow the edge")
        self.follow.setToolTip("Off: the line is exactly your clicks. Click three or more points along the edge and "
                               "press Enter.")
        self.follow.setChecked(True)
        ll.addWidget(self.follow)
        ll.addWidget(_step(2, "Draw six or more"))
        self.line_hint = _text()
        ll.addWidget(self.line_hint)
        self.line_list = QListWidget()
        self.line_list.setMaximumHeight(120)
        self.line_list.itemSelectionChanged.connect(self._line_picked)
        ll.addWidget(self.line_list)
        self._row(ll, self._button("Delete Line", self.delete_line, "Delete the line picked in the list"),
                  self._button("Clear Lines", self.clear_lines))
        ll.addWidget(_step(3, "Calculate"))
        self.straighten_btn = self._button("Calculate Lens", self.straighten, "Find the distortion that makes the "
                                           "drawn lines straight", True)
        ll.addWidget(self.straighten_btn)
        self.line_label = _text()
        self.line_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.line_label)
        self.check_lines = self._check_step(ll, 4)
        return page

    # ---------------------------------------------------------------- state
    def state(self):
        return lens_state(self.window)

    def say(self, text: str, ms: int = 9000) -> None:
        self.window.statusBar().showMessage(text, ms)

    def in_window(self) -> bool:
        return getattr(self.window, "environment", "") == "Lens"

    def camera(self):
        return self.window.active_camera()

    def ensure_lens(self) -> bool:
        """A camera without a lens gets one, a lens without a model the usual one."""
        cam = self.camera()
        if cam is None:
            self.say("Add a camera and its footage first.")
            return False
        lens = self.session.project.try_find(cam.lens_id) if cam.lens_id else None
        if lens is None:
            lens = self.session.add_lens(model=START_MODEL)
            self.session.set_attr(cam.id, "lens_id", lens.id)
        elif lens.model == "none":
            self.set_model(START_MODEL)
        return True

    def set_model(self, name: str) -> None:
        cam = self.camera()
        if name == "none" or cam is None:
            self.refresh()
            return
        if not cam.lens_id or self.session.project.try_find(cam.lens_id) is None:
            self.ensure_lens()
        st = self.state()
        if st[1].model != name:
            self.session.batch("Lens distortion model", editing.set_model_commands(st[1], name))
        self.refresh()

    def set_method(self, key: str, start: bool = False) -> None:
        """Grid Chart or Straight Lines; `start`: take up its mouse tool too."""
        self.method = key
        for k, b in self.tabs.items():
            b.setChecked(k == key)
            self.pages[k].setVisible(k == key)
        self._fill_params()
        if start:
            self.set_drawing(key == "lines")
        self.window.viewport.update()

    def has_image(self) -> bool:
        cam = self.camera()
        return bool(cam is not None and cam.footage)

    def _image(self, frame: int | None = None):
        if not self.has_image():
            return None
        f = int(self.window.playback.frame if frame is None else frame)
        return self.window.plates.frame_blocking(self.camera(), f, 1)

    def _toggle_undistort(self) -> None:
        act = self.window.reg.actions.get("view.lens_undistort")
        if act is not None:
            act.trigger()
        self._sync_check()

    def _sync_check(self, *_a) -> None:
        act = self.window.reg.actions.get("view.lens_undistort")
        on = bool(act is not None and act.isChecked())
        for b in (self.check_grid, self.check_lines):
            b.setChecked(on)
            b.setText("Show Original Plate" if on else "Show Undistorted Plate")

    # ----------------------------------------------------------- parameters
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

    def _ticked(self, _item=None) -> None:
        st = self.state()
        if st is not None:
            self._ticks[(st[1].model, self.method)] = self.solve_names()

    def _fill_params(self) -> None:
        st = self.state()
        self.param_list.blockSignals(True)
        self.param_list.clear()
        if st is not None:
            default = (default_solve if self.method == "grid" else default_lines)(st[1].model)
            on = self._ticks.get((st[1].model, self.method), default)
            for spec in st[2].params:
                it = QListWidgetItem(spec.label)
                it.setData(Qt.UserRole, spec.name)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if spec.name in on else Qt.Unchecked)
                self.param_list.addItem(it)
        self.param_list.blockSignals(False)

    def refresh(self) -> None:
        st = self.state()
        cam = self.camera()
        if cam is None:
            self.target.setText("Add a camera and its footage first.")
        elif not cam.lens_id:
            self.target.setText(f"Camera <b>{cam.name}</b> has no lens yet. One is made when you start.")
        elif st is not None:
            self.target.setText(f"Lens <b>{st[1].name}</b> of camera <b>{cam.name}</b>")
        self.model_box.setEnabled(cam is not None)
        self.model_box.setCurrentIndex(self.model_box.findData(st[1].model if st is not None else "none"))
        key = (st[1].id, st[1].model) if st is not None else None
        if key != self._param_key:
            self._param_key = key
            self.grid_result = None
            self.line_rms = []
            self.grid_label.clear()
            self.line_label.clear()
            self._fill_params()
        self._fill_frames()
        self._fill_lines()
        self._show_status()
        self._sync_check()

    # ------------------------------------------------------------ grid chart
    def matrices(self) -> dict[int, dict]:
        """The grids of the active camera, by frame."""
        cam = self.camera()
        if cam is None:
            return {}
        got = MX.all_matrices(self.session.project).get(cam.id, {}).get("frames", {})
        return {int(f): m for f, m in sorted(got.items(), key=lambda kv: int(kv[0]))}

    def frames(self) -> list[int]:
        return list(self.matrices())

    @property
    def detections(self) -> dict[int, object]:
        """What the calibration uses: the placed points of every grid."""
        got = {f: MX.to_detection(m, f) for f, m in self.matrices().items()}
        return {f: d for f, d in got.items() if d is not None}

    def _fill_frames(self) -> None:
        ms = self.matrices()
        cam = self.camera()
        key = (cam.id if cam is not None else "", repr(ms))
        if key == self._grids_key:
            return
        self._grids_key = key
        self.grid_result = None                    # it belonged to the grids as they were
        self.grid_label.clear()
        self.frame_list.clear()
        for f, m in ms.items():
            s = MX.summary(m)
            it = QListWidgetItem(f"Frame {f}: {m['cols']} x {m['rows']}, {s['auto'] + s['manual']} of "
                                 f"{s['points']} points placed")
            it.setData(Qt.UserRole, f)
            self.frame_list.addItem(it)

    def _show_status(self) -> None:
        """What to do next on this frame."""
        m = self.matrices().get(int(self.window.playback.frame))
        self.grow_btn.setEnabled(m is not None)
        self.remove_btn.setEnabled(m is not None)
        if m is None:
            text = "No grid on this frame yet. Place by Hand is for charts that Find Chart does not see."
        elif m.get("fit"):
            text = ("Drag inside the grid to move it. Drag its four corners onto corners of the chart, so that the "
                    "grid covers 3 x 3 squares. Then press Grow to Fill.")
        else:
            s = MX.summary(m)
            text = (f"This frame: {m['cols']} x {m['rows']} grid, {s['auto'] + s['manual']} of {s['points']} points "
                    "placed. Grey points are not used. Drag a point that sits wrong. "
                    "Ctrl+arrow adds a row or column on that side, Alt+arrow deletes it.")
        self.grid_hint.setText(text)

    def _store(self, grids: dict[int, dict | None], label: str) -> None:
        extra = copy.deepcopy(self.session.project.extra or {})
        frames = extra.setdefault(MX.KEY, {}).setdefault(self.camera().id, {}).setdefault("frames", {})
        for f, m in grids.items():
            if m is None:
                frames.pop(str(int(f)), None)
            else:
                frames[str(int(f))] = MX._clean(m)
        self.session.set_data(self.session.project.id, "extra", extra, label)
        dw = getattr(self.window, "distortion_window", None)
        if dw is not None:
            dw.selected = set()
            dw.take_mouse()
        self.window.viewport.update()

    def find_chart(self, frames=None, images: dict[int, np.ndarray] | None = None) -> int:
        """Find the checkerboard on this frame (or on `frames`) and lay the grid
        over it. `images` (frame -> image) bypasses loading plates (scripts and
        tests). Returns the number of frames where it was found."""
        if not self.ensure_lens():
            return 0
        frames = [int(self.window.playback.frame)] if frames is None else [int(f) for f in frames]
        noise = float(self.camera().snap_noise)
        got, seen = {}, 0
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for f in frames:
                img = images.get(f) if images is not None else self._image(f)
                if img is None:
                    continue
                seen += 1
                m = MX.find(img, noise)
                if m is not None:
                    got[f] = m
        finally:
            QApplication.restoreOverrideCursor()
        if got:
            self._store(got, "Find chart")
        if not seen:
            self.say("Find Chart: there is no image on this frame.")
        elif not got:
            self.say("No checkerboard found on this frame. Try a sharper frame, or press Place by Hand.")
        else:
            m = next(iter(got.values()))
            self.say(f"Chart found: {m['cols']} x {m['rows']} corners. Next: Calculate Lens.")
        return len(got)

    def place_by_hand(self) -> None:
        if self.ensure_lens():
            self.window.reg["dg.reset_matrix"].trigger()

    def grow(self) -> int:
        """Grow to Fill: snap the grid, then follow the chart outwards."""
        f = int(self.window.playback.frame)
        m, img = self.matrices().get(f), self._image()
        if m is None or img is None:
            self.say("Grow to Fill needs a grid and an image on this frame.")
            return 0
        noise = float(self.camera().snap_noise)
        m, n = MX.snap(m, img, None, noise)
        if n < 0.6 * len(m["pts"]):
            self.say("The grid does not sit on the chart yet: drag its corners closer to corners of the chart.")
            return 0
        m = {k: v for k, v in m.items() if k != "fit"}
        before = len(m["pts"])
        m = MX.grow(m, img, noise)
        self._store({f: m}, "Grow grid to fill the chart")
        self.say(f"Grid is now {m['cols']} x {m['rows']}. Next: Calculate Lens." if len(m["pts"]) > before else
                 "The grid already covers the chart. Next: Calculate Lens.")
        return len(m["pts"]) - before

    def remove_frame(self) -> None:
        f = int(self.window.playback.frame)
        if f in self.matrices():
            self._store({f: None}, "Remove grid")

    def calibrate(self):
        dets = list(self.detections.values())
        if not dets:
            self.grid_label.setText("No grid yet: press Find Chart first (step 1).")
            return None
        if not self.ensure_lens():
            return None
        cam, lens, _model, params, ctx = self.state()
        names = self.solve_names()
        if not names:
            self.grid_label.setText("Tick the parameters to solve under Advanced.")
            return None
        want_focal = self.solve_focal.isChecked()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res, used, dropped = calibrate_robust(lens.model, dets, ctx, params, names, want_focal)
        except Exception as exc:
            log.exception("Chart calibration failed")
            self.grid_label.setText(f"Calibration failed: {exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
        if not np.isfinite(res.rms_px) or res.rms_px > BAD_FIT_PX:
            worst = max(res.per_frame_rms, key=res.per_frame_rms.get)
            self.grid_label.setText(f"<b>No lens fits this grid</b> ({res.rms_px:.1f} px off). Nothing was changed. "
                                    f"Check the grid on frame {worst}: every point must sit on its own corner, "
                                    "with no row or column left out.")
            return None
        frame = int(self.window.playback.frame)
        cmds = editing.apply_values_commands(lens, res.params, frame, cam)
        focal = ""
        if want_focal and res.focal_sd <= FOCAL_SURE:
            f_val = float(np.clip(round(res.focal_mm, 6), 0.1, 5000.0))
            if "focal_mm" in lens.curves and len(lens.curves["focal_mm"]):
                cmds.append(SetCurve(lens.id, "focal_mm", editing._key_curve(lens.curves["focal_mm"], frame, f_val)))
            else:
                cmds.append(SetAttr(lens.id, "focal_mm", f_val))
            focal = f"Focal length: <b>{f_val:.2f} mm</b>."
        elif want_focal:
            focal = (f"Focal length stays {ctx.focal_mm:.2f} mm: the chart is seen square-on, which does not show it. "
                     "Add a frame with the chart at an angle to measure it.")
        self.session.batch("Calibrate lens from chart", cmds)
        self.grid_result, self._used = res, used
        n = sum(len(d.corners) for d in used)
        text = [f"<b>{verdict(res.rms_px)}: {res.rms_px:.2f} px off on average</b> ({res.max_px:.2f} px at most, "
                f"{n} points on {len(used)} frame{'s' if len(used) > 1 else ''})."]
        if focal:
            text.append(focal)
        if dropped:
            text.append(f"{dropped} point(s) sat on a wrong corner and were left out.")
        if len(res.per_frame_rms) > 1:
            text.append(", ".join(f"frame {f}: {v:.2f} px" for f, v in sorted(res.per_frame_rms.items())) + ".")
        self.grid_label.setText("<br>".join(text))
        log.info("Chart calibration: %.3f px RMS, %.3f px max%s", res.rms_px, res.max_px,
                 f", focal {res.focal_mm:.3f} mm" if want_focal and res.focal_sd <= FOCAL_SURE else "")
        self.window.viewport.update()
        return res

    # -------------------------------------------------------- straight lines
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
        self.line_rms = []
        self.session.set_data(self.session.project.id, "extra", extra, label)

    def _bad_lines(self) -> list[int]:
        """Lines (from 0) that stay bent while the others are straight."""
        if not self.line_rms:
            return []
        limit = max(0.5, 4 * float(np.median(self.line_rms)))
        return [i for i, r in enumerate(self.line_rms) if r > limit]

    def _fill_lines(self) -> None:
        lines = self.lines()
        if len(self.line_rms) != len(lines):       # (an undo changed them)
            self.line_rms = []
        bad = self._bad_lines()
        self.line_list.blockSignals(True)
        self.line_list.clear()
        for i, ln in enumerate(lines):
            text = f"Line {i + 1}: frame {ln['frame']}, {len(ln['points'])} points"
            if self.line_rms:
                text += f", {self.line_rms[i]:.2f} px" + ("  - check this one" if i in bad else "")
            self.line_list.addItem(text)
        self.line_list.blockSignals(False)
        n = len(lines)
        if not n:
            hint = "Use edges all over the image, above all near its borders, across and down."
        elif n < GOOD_LINES:
            hint = (f"{n} line{'s' if n > 1 else ''} drawn, {GOOD_LINES - n} more for a safe result. "
                    "Edges near the borders count most.")
        elif self._reach(lines) < 0.75:
            hint = f"{n} lines drawn, but all near the middle. Add some close to the image borders."
        else:
            hint = f"{n} lines drawn. Next: Calculate Lens."
        self.line_hint.setText(hint)

    def _reach(self, lines) -> float:
        st = self.state()
        return coverage([ln["points"] for ln in lines], st[4]) if st is not None else 0.0

    def _line_picked(self) -> None:
        rows = [self.line_list.row(it) for it in self.line_list.selectedItems()]
        lines = self.lines()
        if rows and rows[0] < len(lines) and lines[rows[0]]["frame"] != int(self.window.playback.frame):
            self.window.playback.seek(lines[rows[0]]["frame"])
        self.window.viewport.update()

    def set_drawing(self, on: bool) -> None:
        vp = self.window.viewport
        if on and not self.ensure_lens():
            on = False
        if on:
            if self.method != "lines":
                self.set_method("lines")
            vp.set_tool(self.tool)
            vp.setFocus()
        else:
            if vp.tool is self.tool:
                self.tool.points = []
                vp.set_tool(None)
            dw = getattr(self.window, "distortion_window", None)
            if dw is not None:
                dw.take_mouse()
        if self.draw_btn.isChecked() != on:
            self.draw_btn.blockSignals(True)
            self.draw_btn.setChecked(on)
            self.draw_btn.blockSignals(False)
        self.draw_btn.setText("Drawing: click both ends" if on else "Draw Lines")

    def toggle_drawing(self) -> None:
        self.set_drawing(self.window.viewport.tool is not self.tool)

    def traced(self, clicks) -> np.ndarray | None:
        """Points along the picture edge between the clicks, or None."""
        if not self.follow.isChecked():
            return None
        img = self._image()
        if img is None:
            return None
        try:
            return trace_edge(img, clicks)
        except Exception:
            log.exception("Following the edge failed")
            return None

    def add_line(self, points) -> None:
        st = self.state()
        if st is None:
            return
        cam = st[0]
        lines = self.lines()
        lines.append({"camera": cam.id if cam is not None else "", "frame": int(self.window.playback.frame),
                      "points": [[float(x), float(y)] for x, y in points]})
        self._set_lines(lines, "Add straight line")

    def delete_line(self) -> None:
        rows = sorted({self.line_list.row(it) for it in self.line_list.selectedItems()}, reverse=True)
        if not rows:
            self.say("Delete Line: pick a line in the list first.")
            return
        lines = self.lines()
        for r in rows:
            del lines[r]
        self._set_lines(lines, "Delete straight line")

    def clear_lines(self) -> None:
        if self.lines():
            self._set_lines([], "Clear straight lines")

    def straighten(self):
        data = self.lines()
        if not data:
            self.line_label.setText("No lines yet: draw along straight edges first (step 1).")
            return None
        if not self.ensure_lens():
            return None
        cam, lens, _model, params, ctx = self.state()
        lines = [np.array(ln["points"]) for ln in data]
        names = self.solve_names()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = solve_lines(lens.model, lines, ctx, params, names)
        except Exception as exc:
            self.line_label.setText(f"Calculation failed: {exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
        if not np.isfinite(res.rms_px) or float(np.median(res.per_line_rms)) > BAD_FIT_PX:
            self.line_label.setText(f"<b>No lens makes these lines straight</b> ({res.rms_px:.1f} px off). Nothing was "
                                    "changed. Draw along edges that are straight in reality.")
            return None
        self.session.batch("Straighten lines", editing.apply_values_commands(
            lens, res.params, int(self.window.playback.frame), cam))
        self.line_rms = res.per_line_rms
        bad = self._bad_lines()
        good = [r for i, r in enumerate(res.per_line_rms) if i not in bad]
        rms = float(np.sqrt(np.mean(np.square(good))))
        text = [f"<b>{verdict(rms)}: lines are straight to {rms:.2f} px</b> ({len(good)} of {len(lines)} lines)."]
        if bad:
            many = len(bad) > 1
            text.append(f"Line{'s' if many else ''} {', '.join(str(i + 1) for i in bad)} "
                        f"{'stay' if many else 'stays'} bent and hardly counted. Delete, draw again along one clear "
                        "edge, and calculate again.")
        if len(lines) < GOOD_LINES:
            text.append(f"Only {len(lines)} line{'s' if len(lines) > 1 else ''}: draw {GOOD_LINES} or more for a "
                        "result you can trust.")
        elif self._reach(data) < 0.75:
            text.append("No lines near the image borders: the corners may still be wrong.")
        text.append("Lines do not show the focal length: it stays as it is.")
        self.line_label.setText("<br>".join(text))
        log.info("Straight-line calibration: %.3f px RMS over %d lines", res.rms_px, len(lines))
        self._fill_lines()
        self.window.viewport.update()
        return res

    # --------------------------------------------------------------- overlay
    def draw_overlay(self, p, xf, frame) -> None:
        vp = self.window.viewport

        def to_w(xy):
            v = vp.plate_to_view(np.asarray(xy, np.float64).reshape(-1, 2))
            return [QPointF(*xf.image_to_widget(x, y)) for x, y in v if np.isfinite(x) and np.isfinite(y)]

        drawing = vp.tool is self.tool
        if not (drawing or self.in_window() or self.isVisible()):      # the other windows stay clean
            return
        st = self.state()
        cam_id = st[0].id if st is not None and st[0] is not None else ""
        if self.method == "lines" or drawing:
            picked = {self.line_list.row(it) for it in self.line_list.selectedItems()}
            bad = self._bad_lines()
            for i, ln in enumerate(self.lines()):
                if ln.get("camera", "") not in ("", cam_id) or ln["frame"] != frame:
                    continue
                pts = to_w(ln["points"])
                if len(pts) < 2:
                    continue
                color = QColor(255, 204, 51) if i in picked else QColor(255, 95, 95) if i in bad else QColor(90, 200, 250)
                p.setPen(QPen(color, 3 if i in picked else 2))
                path = QPainterPath(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                p.drawPath(path)
                for q in (pts if len(pts) < 20 else (pts[0], pts[-1])):
                    p.drawEllipse(q, 3, 3)
                label = f"{i + 1}"
                if i < len(self.line_rms):
                    label += f"  {self.line_rms[i]:.2f} px"
                mid = pts[len(pts) // 2] + QPointF(8, -8)
                box = p.fontMetrics().boundingRect(label).adjusted(-4, -2, 4, 2).translated(mid.toPoint())
                p.fillRect(box, QColor(20, 23, 28, 200))
                p.drawText(mid, label)
        if self.tool.points and drawing:
            pts = to_w(self.tool.points)
            if pts:
                p.setPen(QPen(QColor(255, 204, 51), 1.5, Qt.DashLine))
                path = QPainterPath(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                if self.tool.hover is not None:
                    path.lineTo(QPointF(*xf.image_to_widget(*self.tool.hover)))
                p.drawPath(path)
                for q in pts:
                    p.drawEllipse(q, 3, 3)
        res = self.grid_result if self.show_matrix and self.method == "grid" else None
        if res is not None:                        # how far each corner is off, 20 times as long
            p.setPen(QPen(QColor(255, 80, 80), 1))
            for d, r in zip(self._used, res.residuals):
                if d.frame != frame:
                    continue
                for a, b in zip(d.corners, d.corners + 20 * r):
                    q = to_w([a, b])
                    if len(q) == 2:
                        p.drawLine(q[0], q[1])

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

    def lines_tool():
        panel.toggle_drawing()
        if panel.draw_btn.isChecked() and not dock.isVisible():
            show_panel()
            window.viewport.setFocus()

    m = window.lens_menu
    m.addAction(window.reg.add("lens.calibration", "Lens &Calibration", show_panel))
    m.addAction(window.reg.add("lens.line_tool", "Draw Straight Lines", lines_tool, default="Alt+F7"))
    window.import_menu.addAction(window.reg.add("import.lens_metadata", "Lens Metadata (CSV/JSON)...",
                                                lambda: panel.import_metadata()))
    panel.dock = dock
    return panel
