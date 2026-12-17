"""Solver panel, outlier finder, solve overlay and the Solve menu.

The panel's frame range is the project's solve range (``Project.extra
["solve_range"]``, the band on the timeline), kept in sync both ways; "Whole
shot" means no solve range.

The solve runs in a worker thread on a deep copy of the project, so the UI
stays live. When it ends the result is held, not applied: "Use Result" (in the
Calc window or here) applies it as ONE undo step ("Solve"), "Discard" drops it,
as in 3DE. Tick "Use the result at once" to skip that step. Scripts that call
``start(wait=True)`` get the result applied unless they pass ``use=False``.
Hotkeys: Alt+C calc all from scratch, Shift+F5 refine, Ctrl+F5 solve the current frame only,
Alt+F5 cancel, F8 find outliers, Shift+F8 disable the listed outliers.
"""
from __future__ import annotations

import copy
import logging
import re
import threading
import time

import numpy as np
from PySide6.QtCore import QLineF, QObject, QPointF, Qt, QThread, Signal
from PySide6.QtGui import QAction, QColor, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QProgressBar, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from rexjaw.core.solve import SolveOptions, survey
from rexjaw.core.solve.api import LOSSES, MODES

log = logging.getLogger("rexjaw.solve")

MODE_LABELS = {"free": "Free move", "nodal": "Nodal (tripod)", "fixed_position": "Fixed position",
               "nodal_offset": "Nodal with offset"}


def parse_frames(text: str) -> list[int]:
    """'5-8, 12' -> [5, 6, 7, 8, 12]. Raises ValueError with a readable message
    on anything that is not a frame number or a range."""
    out: list[int] = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out += list(range(min(a, b), max(a, b) + 1))
        elif re.fullmatch(r"-?\d+", part):
            out.append(int(part))
        else:
            raise ValueError(f"'Solve only': '{part}' is not a frame number or a range (e.g. 5-8, 12)")
    return sorted(set(out))


def parse_distortion(text: str, known=()) -> list[str]:
    """Distortion parameter names from the "Solve for" field.

    Names are separated by commas, semicolons or new lines, because lens
    parameter names contain spaces ("Quartic Distortion - Degree 4"). A piece
    that is not a known name is also tried as a run of known names separated by
    spaces ("Distortion Quartic Distortion"); otherwise it is kept as typed so
    the solver reports the bad name. Matching ignores case and extra spaces;
    the result uses the model's spelling, without duplicates."""
    canon = {" ".join(k.split()).lower(): k for k in known}
    out: list[str] = []
    for piece in re.split(r"[,;\n]+", text):
        words = piece.split()
        if not words:
            continue
        whole = canon.get(" ".join(words).lower())
        if whole is not None or not canon:
            out.append(whole or " ".join(words))
            continue
        names, i = [], 0
        while i < len(words):
            for j in range(len(words), i, -1):          # longest known name first
                hit = canon.get(" ".join(words[i:j]).lower())
                if hit is not None:
                    names.append(hit)
                    i = j
                    break
            else:
                names = None
                break
        out += names if names else [" ".join(words)]
    return list(dict.fromkeys(out))


class _Worker(QObject):
    progress = Signal(float, str)
    finished = Signal(object, object)      # result, error

    def __init__(self, project, options):
        super().__init__()
        self.project, self.options = project, options
        self.cancelled = False

    def run(self):
        from rexjaw.core.netcalc import solve     # on the calculation node when the preferences say so
        try:
            res = solve(self.project, self.options, progress=lambda f, t: self.progress.emit(float(f), str(t)),
                        cancel=lambda: self.cancelled)
            self.finished.emit(res, None)
        except Exception as exc:  # reported in the panel
            self.finished.emit(None, exc)


class _ShotWorker(_Worker):
    """Track and Solve: the whole shot from the plate (core/solve/whole_shot.py)."""

    def __init__(self, project, options, camera_id, source, first, last, retrack, points):
        super().__init__(project, options)
        self.job = (camera_id, source, first, last, retrack, points)
        self._stop = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    @cancelled.setter
    def cancelled(self, on: bool) -> None:
        if on:
            self._stop.set()

    def run(self):
        from rexjaw.core.solve.whole_shot import whole_shot

        cid, source, first, last, retrack, points = self.job
        try:
            res = whole_shot(self.project, cid, source, self.options, first, last, retrack, points,
                             progress=lambda f, t: self.progress.emit(float(f), str(t)), cancel=self._stop)
            self.finished.emit(res, None)
        except Exception as exc:  # reported in the panel
            self.finished.emit(None, exc)


class SolverPanel(QWidget):
    solve_done = Signal(object)
    solve_started = Signal()
    solve_progress = Signal(float, str)
    solve_failed = Signal(str)
    result_used = Signal(object)        # the held result was applied (one undo step)
    result_discarded = Signal()

    def __init__(self, window):
        super().__init__()
        self.win = window
        self.thread: QThread | None = None
        self.worker: _Worker | None = None
        self.last_result = None
        self.pending = None              # finished solve waiting for Use Result / Discard
        self._use_now = False
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.mode = QComboBox()
        for m in MODES:
            self.mode.addItem(MODE_LABELS[m], m)
        form.addRow("Camera motion", self.mode)
        self.cameras = QComboBox()
        self.cameras.addItems(["All cameras", "Active camera"])
        form.addRow("Cameras", self.cameras)
        self.groups = QComboBox()
        self.groups.addItems(["All groups", "Selected groups"])
        form.addRow("Point groups", self.groups)
        rng = QHBoxLayout()
        self.whole = QCheckBox("Whole shot")
        self.whole.setChecked(True)
        self.first = QSpinBox()
        self.last = QSpinBox()
        for sb in (self.first, self.last):
            sb.setRange(-1000000, 1000000)
            sb.setEnabled(False)
        self.first.setValue(1)
        self.last.setValue(100)
        self.whole.setToolTip("Unticked: solve only the frame range (the timeline's solve range)")
        self.whole.toggled.connect(self._range_toggled)
        for sb in (self.first, self.last):
            sb.editingFinished.connect(self._range_edited)
        rng.addWidget(self.whole)
        rng.addWidget(self.first)
        rng.addWidget(QLabel("to"))
        rng.addWidget(self.last)
        form.addRow("Frames", rng)
        self.only = QLineEdit()
        self.only.setPlaceholderText("e.g. 5-8, 12 (empty = all)")
        form.addRow("Solve only", self.only)
        lay.addLayout(form)

        box = QGroupBox("Solve for")
        bl = QVBoxLayout(box)
        self.c_focal = QCheckBox("Focal length")
        self.c_zoom = QCheckBox("Animated focal (zoom)")
        self.c_center = QCheckBox("Lens centre")
        self.c_rs = QCheckBox("Rolling shutter readout")
        self.c_stereo = QCheckBox("Stereo interocular / convergence")
        self.c_points = QCheckBox("Points")
        self.c_points.setChecked(True)
        for w in (self.c_focal, self.c_zoom, self.c_center, self.c_rs, self.c_stereo, self.c_points):
            bl.addWidget(w)
        # Distortion parameters: a checklist built from the lens models in use
        # (the "Distortion..." menu) that fills a comma-separated field.
        drow = QHBoxLayout()
        self.dist = QLineEdit()
        self.dist.setPlaceholderText("distortion parameters, comma separated")
        self.dist.setToolTip("Comma-separated lens parameter names, e.g. Distortion, Quartic Distortion.\n"
                             "Use the Distortion... menu to tick them from the lens model.")
        self.dist_pick = QToolButton()
        self.dist_pick.setText("Distortion...")
        self.dist_pick.setPopupMode(QToolButton.InstantPopup)
        from PySide6.QtWidgets import QMenu
        self.dist_menu = QMenu(self.dist_pick)
        self.dist_menu.aboutToShow.connect(self._fill_dist_menu)
        self.dist_pick.setMenu(self.dist_menu)
        drow.addWidget(self.dist, 1)
        drow.addWidget(self.dist_pick)
        bl.addLayout(drow)
        lay.addWidget(box)
        # an animated focal is a solved focal (the solver implies it too)
        self.c_zoom.toggled.connect(lambda on: on and self.c_focal.setChecked(True))
        self.c_focal.toggled.connect(lambda on: on or self.c_zoom.setChecked(False))

        form2 = QFormLayout()
        self.loss = QComboBox()
        self.loss.addItems(list(LOSSES))
        form2.addRow("Robust loss", self.loss)
        self.iters = QSpinBox()
        self.iters.setRange(1, 1000)
        self.iters.setValue(50)
        form2.addRow("Max iterations", self.iters)
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0, 1e6)
        self.smooth.setValue(1.0)
        form2.addRow("Zoom smoothness", self.smooth)
        lay.addLayout(form2)

        btns = QHBoxLayout()
        self.b_solve = QPushButton("Calc All")
        self.b_refine = QPushButton("Refine")
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_solve.clicked.connect(lambda: self.start(refine=False))
        self.b_refine.clicked.connect(lambda: self.start(refine=True))
        self.b_cancel.clicked.connect(self.cancel)
        for b in (self.b_solve, self.b_refine, self.b_cancel):
            btns.addWidget(b)
        # Calc All / Refine / Cancel are on the Calc control bar and in the Calc
        # menu: not repeated here (3DE: one place). Use Result / Discard stay.
        self.run_box = QWidget()
        self.run_box.setLayout(btns)
        lay.addWidget(self.run_box)
        self.run_box.hide()
        # the whole shot in one go
        self.shot_box = QGroupBox("Track and Solve")
        sl = QVBoxLayout(self.shot_box)
        self.c_retrack = QCheckBox("Track my points again from their keyframes")
        self.c_retrack.setChecked(True)
        self.c_retrack.setToolTip("Unticked: points that are tracked already keep their tracks, apart from\n"
                                  "positions that do not fit the camera. Keyframes are never changed.")
        self.c_pick = QCheckBox("Pick new points where there are too few")
        self.c_pick.setChecked(True)
        self.n_points = QSpinBox()
        self.n_points.setRange(12, 400)
        self.n_points.setValue(60)
        self.n_points.setToolTip("Points wanted on every frame")
        self.c_pick.toggled.connect(self.n_points.setEnabled)
        pick = QHBoxLayout()
        pick.addWidget(self.c_pick, 1)
        pick.addWidget(self.n_points)
        self.b_shot = QPushButton("Track and Solve")
        self.b_shot.setToolTip("From the plate to a solved camera in one go: tracks the points, picks more where there\n"
                               "are too few, solves, and lets the camera and the tracks correct each other.\n"
                               "Uses the settings above (focal length, zoom, rolling shutter, frames).")
        self.b_shot.clicked.connect(lambda: self.start_shot())
        sl.addWidget(self.c_retrack)
        sl.addLayout(pick)
        sl.addWidget(self.b_shot)
        lay.addWidget(self.shot_box)
        btns = QHBoxLayout()
        self.b_use = QPushButton("Use Result")
        self.b_use.setToolTip("Apply the finished solve to the project (one undo step)")
        self.b_use.clicked.connect(self.use_result)
        self.b_discard = QPushButton("Discard")
        self.b_discard.setToolTip("Drop the finished solve; the project stays as it was")
        self.b_discard.clicked.connect(self.discard_result)
        for b in (self.b_use, self.b_discard):
            b.setEnabled(False)
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.auto_use = QCheckBox("Use the result at once (no Use Result step)")
        self.auto_use.setChecked(False)
        lay.addWidget(self.auto_use)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)          # only while a calc runs
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        # points the calc could not place, or whose depth is weak: one click selects them
        self.b_lost, self.b_weak = QPushButton(), QPushButton()
        self.b_lost.setToolTip("These points have no 3D position: they need more frames, or their track does not fit")
        self.b_weak.setToolTip("Seen from less than 1 degree apart: the direction is good, the distance is a rough guess")
        pts = QHBoxLayout()
        for b, kind in ((self.b_lost, "lost_points"), (self.b_weak, "weak_points")):
            b.setVisible(False)
            b.clicked.connect(lambda _c=False, k=kind: self.select_reported(k))
            pts.addWidget(b)
        self.b_frames = QPushButton()
        self.b_frames.setVisible(False)
        self.b_frames.clicked.connect(self.next_weak)
        pts.addWidget(self.b_frames)
        pts.addStretch(1)
        lay.addLayout(pts)
        self.show_overlay = QCheckBox("Show solved points in the viewport")
        self.show_overlay.setChecked(True)
        self.show_overlay.toggled.connect(lambda _on: self.win.viewport.update())
        lay.addWidget(self.show_overlay)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        lay.addWidget(self.report, 1)
        # The frame range IS the project's solve range (Project.extra["solve_range"],
        # drawn on the timeline): edits here write it, edits there show up here.
        window.session.subscribe(self.sync_range)
        window.active_camera_changed.connect(lambda _c: self.sync_range())
        self.sync_range()

    # ------------------------------------------------------------ solve range
    def sync_range(self) -> None:
        """Show the project's solve range (whole shot = the active camera's frames)."""
        from rexjaw.core.curves.ranges import has_solve_range, solve_range
        p = self.win.session.project
        whole = not has_solve_range(p)
        a, b = solve_range(p, self.win.active_camera())
        for w in (self.whole, self.first, self.last):
            w.blockSignals(True)
        try:
            self.whole.setChecked(whole)
            self.first.setValue(a)
            self.last.setValue(b)
            self.first.setEnabled(not whole)
            self.last.setEnabled(not whole)
        finally:
            for w in (self.whole, self.first, self.last):
                w.blockSignals(False)

    def _write_range(self, first, last=None) -> None:
        from rexjaw.core.curves.ranges import KEY, set_solve_range_cmd
        p = self.win.session.project
        cur = p.extra.get(KEY)
        new = None if first is None else sorted((int(first), int(last)))
        if (cur is None and new is None) or (cur is not None and new is not None and list(cur) == new):
            return self.sync_range()
        self.win.session.run(set_solve_range_cmd(first, last))

    def _range_toggled(self, whole: bool) -> None:
        self.first.setEnabled(not whole)
        self.last.setEnabled(not whole)
        self._write_range(None) if whole else self._write_range(self.first.value(), self.last.value())

    def _range_edited(self) -> None:
        if not self.whole.isChecked():
            self._write_range(self.first.value(), self.last.value())

    # ------------------------------------------------------ distortion list
    def distortion_params(self) -> list[str]:
        """Parameter names of the lens models of the cameras the solve uses."""
        from rexjaw.core.lens import get_model
        p = self.win.session.project
        cams = p.cameras
        if self.cameras.currentIndex() == 1 and self.win.active_camera() is not None:
            cams = [self.win.active_camera()]
        names: list[str] = []
        for cam in cams:
            lens = p.try_find(cam.lens_id) if cam.lens_id else None
            if lens is not None:
                names += [ps.name for ps in get_model(lens.model).params]
        return list(dict.fromkeys(names))

    def _fill_dist_menu(self) -> None:
        self.dist_menu.clear()
        known = self.distortion_params()
        ticked = set(parse_distortion(self.dist.text(), known))
        if not known:
            a = self.dist_menu.addAction("(the lens has no distortion parameters)")
            a.setEnabled(False)
        for name in known:
            a = QAction(name, self.dist_menu)
            a.setCheckable(True)
            a.setChecked(name in ticked)
            a.toggled.connect(lambda on, n=name: self._tick_dist(n, on))
            self.dist_menu.addAction(a)

    def _tick_dist(self, name: str, on: bool) -> None:
        cur = parse_distortion(self.dist.text(), self.distortion_params())
        cur = [n for n in cur if n != name] + ([name] if on else [])
        self.dist.setText(", ".join(cur))

    # ---------------------------------------------------------------- options
    def frame_range(self):
        """The project's solve range, or None for the whole shot."""
        from rexjaw.core.curves.ranges import has_solve_range, solve_range
        p = self.win.session.project
        return solve_range(p) if has_solve_range(p) else None

    def options(self, refine: bool = False, frames=None) -> SolveOptions:
        w = self.win
        cams = []
        if self.cameras.currentIndex() == 1 and w.active_camera() is not None:
            cams = [w.active_camera().id]
        groups = []
        if self.groups.currentIndex() == 1:
            p = w.session.project
            for nid in w.browser.selected_ids():
                n = p.try_find(nid)
                if n is None:
                    continue
                if n.KIND == "group":
                    groups.append(n.id)
                elif n.KIND == "point":
                    groups.append(p.group_of(n.id).id)
            groups = list(dict.fromkeys(groups))
        only = frames if frames is not None else (parse_frames(self.only.text()) or None)
        return SolveOptions(
            cameras=cams, groups=groups,
            frame_range=self.frame_range(),
            frames=only, mode=self.mode.currentData(), solve_focal=self.c_focal.isChecked(),
            animated_focal=self.c_zoom.isChecked(), solve_lens_center=self.c_center.isChecked(),
            solve_rolling_shutter=self.c_rs.isChecked(), solve_stereo=self.c_stereo.isChecked(),
            solve_points=self.c_points.isChecked(),
            solve_distortion=parse_distortion(self.dist.text(), self.distortion_params()),
            robust_loss=self.loss.currentText(), max_iterations=self.iters.value(),
            focal_smoothness=self.smooth.value(), refine=refine)

    # ------------------------------------------------------------------- run
    @property
    def running(self) -> bool:
        return self.thread is not None

    def start(self, refine: bool = False, frames=None, wait: bool = False, use: bool | None = None) -> None:
        """Run a solve. The result is held for Use Result / Discard, except with
        "Use the result at once" ticked, or `use` (default: True when `wait`,
        for scripts) which applies it when it ends."""
        if self.running:
            return
        self._drop_pending()
        self._use_now = bool(wait if use is None else use)
        try:
            opts = self.options(refine, frames)
        except ValueError as exc:  # e.g. text in "Solve only"
            self.status.setText(str(exc))
            log.error("%s", exc)
            self.solve_failed.emit(str(exc))
            return
        self._launch(_Worker(copy.deepcopy(self.win.session.project), opts), wait)

    def start_shot(self, wait: bool = False, use: bool | None = None) -> None:
        """Track and Solve on the active camera; the result is held like any other calc."""
        if self.running:
            return
        track = getattr(self.win, "track", None)
        cam = self.win.active_camera()
        if cam is None or track is None or track.plate_size() is None:
            self.status.setText("Track and Solve needs a camera with footage.")
            return
        if track.busy:
            self.status.setText("A tracking run is still going. Stop it first (Ctrl+.).")
            return
        try:
            opts = self.options()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self._drop_pending()
        self._use_now = bool(wait if use is None else use)
        opts.cameras = [cam.id]
        rng = self.frame_range()
        first, last = (max(cam.first_frame, rng[0]), min(cam.last_frame, rng[1])) if rng else (None, None)
        from rexjaw.core.track.engine import PlateSource

        source = PlateSource(self.win.plates, cam, track.display_lut(cam))
        self._launch(_ShotWorker(copy.deepcopy(self.win.session.project), opts, cam.id, source, first, last,
                                 self.c_retrack.isChecked(),
                                 self.n_points.value() if self.c_pick.isChecked() else 0), wait, "Track and Solve")

    def _launch(self, worker, wait: bool, label: str = "Solve") -> None:
        self._label = label
        self._depth = self.win.session.undo_stack.depth
        self._t0 = time.perf_counter()
        self.worker = worker
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self.b_solve.setEnabled(False)
        self.b_refine.setEnabled(False)
        self.b_shot.setText("Stop")
        self.b_shot.clicked.disconnect()
        self.b_shot.clicked.connect(self.cancel)
        self.b_cancel.setEnabled(True)
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.status.setText("Solving...")
        self.solve_started.emit()
        self.thread.start()
        if wait:  # scripting and tests
            while self.running:
                self.thread.wait(20)
                from PySide6.QtWidgets import QApplication
                QApplication.processEvents()

    def cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancelled = True
            self.status.setText("Cancelling...")
        elif hasattr(self.win, "statusBar"):
            self.win.statusBar().showMessage("Cancel Calc: no calculation is currently running.", 4000)

    def _progress(self, frac: float, text: str) -> None:
        self.bar.setValue(int(1000 * max(0.0, min(1.0, frac))))
        self.status.setText(text)
        self.solve_progress.emit(frac, text)

    def _finished(self, res, err) -> None:
        self.thread.quit()
        self.thread.wait()
        self.thread = None
        self.worker = None
        self.bar.setVisible(False)
        self.b_solve.setEnabled(True)
        self.b_refine.setEnabled(True)
        self.b_shot.setText("Track and Solve")
        self.b_shot.clicked.disconnect()
        self.b_shot.clicked.connect(lambda: self.start_shot())
        self.b_cancel.setEnabled(False)
        from rexjaw.core.solve import SolveCancelled
        if err is not None:
            msg = "Solve cancelled" if isinstance(err, SolveCancelled) else f"Solve failed: {err}"
            self.status.setText(msg)
            (log.info if isinstance(err, SolveCancelled) else log.error)(msg)
            self.bar.setValue(0)
            self.solve_failed.emit(msg)
            return
        self.last_result = res
        rep = res.report
        self.bar.setValue(1000)
        self.report.setPlainText(format_report(rep, self.win.session.project))
        log.info("Solve: %s", rep.summary())
        self._show_point_buttons(rep)
        self.pending = res
        if self._use_now or self.auto_use.isChecked():
            if not self.use_result():
                return
        else:
            self.status.setText(rep.summary() + "  -  not applied yet: Use Result keeps it, Discard drops it.")
            self.b_use.setEnabled(True)
            self.b_discard.setEnabled(True)
        self.solve_done.emit(res)

    def _show_point_buttons(self, rep) -> None:
        for b, ids, word in ((self.b_lost, rep.lost_points, "Missing"), (self.b_weak, rep.weak_points, "Weak Depth")):
            b.setVisible(bool(ids))
            b.setText(f"Select {len(ids)} {word} Point{'s' if len(ids) != 1 else ''}")
        self._weak_at = -1
        n = len(rep.weak_frames)
        self.b_frames.setVisible(n > 0)
        self.b_frames.setText(f"Go to Weak Frames ({n})")
        self.b_frames.setToolTip("\n".join(f"{a}-{b}: {why}" for _c, a, b, why in rep.weak_frames))

    def next_weak(self) -> None:
        """Jump to the next range of frames the shot check calls weak."""
        weak = self.last_result.report.weak_frames if self.last_result is not None else []
        if not weak:
            return
        self._weak_at = (self._weak_at + 1) % len(weak)
        _cid, a, b, why = weak[self._weak_at]
        self.win.playback.seek((a + b) // 2)
        self.status.setText(f"Frames {a}-{b}: {why}")

    def check_shot(self) -> None:
        """The shot check alone, on the solve the project holds."""
        from rexjaw.core.solve.api import SolveReport, SolveResult, evaluate_error
        from rexjaw.core.solve.team import add_check

        project = self.win.session.project
        rep = SolveReport(average_px=evaluate_error(project))
        add_check(project, rep, self.options())
        if not rep.messages:
            self.status.setText("Check Shot: nothing is solved yet.")
            return
        self.last_result = SolveResult(rep, [])
        self.report.setPlainText("\n".join(rep.messages))
        self._show_point_buttons(rep)
        self.status.setText(rep.messages[0])

    def select_reported(self, kind: str) -> None:
        """Select the points the last calc could not place ("lost_points") or that have a
        weak depth ("weak_points")."""
        rep = self.last_result.report if self.last_result is not None else None
        ids = [i for i in getattr(rep, kind, ()) if self.win.session.project.try_find(i) is not None]
        if ids:
            self.win.browser.select(ids)

    def use_result(self) -> bool:
        """Apply the held solve as one undo step."""
        res = self.pending
        if res is None:
            return False
        s = self.win.session
        if s.undo_stack.depth != self._depth:
            log.warning("The project changed during the solve; applying the solve on top")
        try:
            s.batch(getattr(self, "_label", "Solve"), res.commands())
        except Exception as exc:
            self._drop_pending()
            self.status.setText(f"Could not apply the solve: {exc}")
            log.error("Could not apply the solve: %s", exc)
            self.solve_failed.emit(f"Could not apply the solve: {exc}")
            return False
        self._drop_pending()
        self.status.setText(res.report.summary())
        self.win.viewport.update()
        self.result_used.emit(res)
        return True

    def discard_result(self) -> None:
        if self.pending is None:
            return
        self._drop_pending()
        self.status.setText("Solve discarded: the project is unchanged.")
        self.result_discarded.emit()

    def _drop_pending(self) -> None:
        self.pending = None
        self.b_use.setEnabled(False)
        self.b_discard.setEnabled(False)


def format_report(rep, project) -> str:
    lines = []
    if getattr(rep, "warnings", None):
        lines += ["WARNING: this solve is suspect"] + [f"  ! {w}" for w in rep.warnings] + [""]
    lines += [f"Average error   {rep.average_px:.3f} px", f"Worst error     {rep.worst_px:.3f} px",
             f"Frames solved   {rep.frames_solved}", f"Time            {rep.seconds:.2f} s", "", "Solved:"]
    lines += [f"  {p}" for p in rep.params_solved]
    for k, v in rep.focal_mm.items():
        lines.append(f"  {k} focal = {v:.3f} mm")
    pf = rep.extra.get("postfilter")
    if isinstance(pf, dict):
        lines += ["", "Post filter:",
                  f"  deviation {pf['raw_px']:.3f} px raw solve, {pf['filtered_px']:.3f} px filtered "
                  f"({pf['filtered_px'] - pf['raw_px']:+.3f} px)"]
        lines += [f"  {c}" for c in pf.get("channels", [])]
        lines.append("")
    for k, v in rep.extra.items():
        if isinstance(v, dict):
            continue
        lines.append(f"  {k} = {np.round(v, 4).tolist() if isinstance(v, list) else round(float(v), 5)}")
    for cid, d in rep.per_frame.items():
        node = project.try_find(cid)
        if d:
            worst = max(d, key=d.get)
            lines.append(f"  {getattr(node, 'name', cid)}: worst frame {worst} ({d[worst]:.3f} px)")
    if rep.messages:
        lines += ["", "Notes:"] + [f"  {m}" for m in rep.messages]
    return "\n".join(lines)


class OutlierPanel(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 1000)
        self.threshold.setValue(2.0)
        self.threshold.setSuffix(" px")
        self.b_find = QPushButton("Find")
        self.b_find.clicked.connect(self.find)
        row.addWidget(QLabel("Over"))
        row.addWidget(self.threshold)
        row.addWidget(self.b_find)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._select)
        lay.addWidget(self.list, 1)
        row2 = QHBoxLayout()
        self.b_disable = QPushButton("Disable selected")
        self.b_disable_all = QPushButton("Disable all")
        self.b_disable.clicked.connect(lambda: self.disable(selected_only=True))
        self.b_disable_all.clicked.connect(lambda: self.disable(selected_only=False))
        row2.addWidget(self.b_disable)
        row2.addWidget(self.b_disable_all)
        lay.addLayout(row2)

    def find(self) -> list:
        found = survey.find_outliers(self.win.session.project, self.threshold.value())
        self.list.clear()
        for pid, name, err in found:
            it = QListWidgetItem(f"{name}    {err:.3f} px")
            it.setData(Qt.UserRole, pid)
            self.list.addItem(it)
        return found

    def find_and_show(self) -> list:
        found = self.find()
        dock = getattr(self, "dock", None)
        if dock is not None:
            dock.show()
            dock.raise_()
        self.setFocus()
        if hasattr(self.win, "statusBar"):
            thr = self.threshold.value()
            msg = (f"Badly tracked points (>{thr:.2f} px): {len(found)} found"
                   if found else f"No badly tracked points over {thr:.2f} px")
            self.win.statusBar().showMessage(msg, 6000)
        return found

    def _ids(self, selected_only: bool) -> list[str]:
        items = self.list.selectedItems() if selected_only else [self.list.item(i) for i in range(self.list.count())]
        return [it.data(Qt.UserRole) for it in items]

    def _select(self) -> None:
        ids = self._ids(True)
        if ids:
            self.win.browser.select(ids)

    def disable(self, selected_only: bool = False) -> None:
        ids = self._ids(selected_only)
        if ids:
            self.win.session.batch(f"Disable {len(ids)} outliers", survey.disable_commands(ids))
            self.find()
            if hasattr(self.win, "statusBar"):
                self.win.statusBar().showMessage(f"Disabled {len(ids)} outlier point(s)", 5000)
        elif hasattr(self.win, "statusBar"):
            self.win.statusBar().showMessage("Disable outliers: run Find outliers first (no outliers listed).", 5000)


def _overlay(window, panel: SolverPanel):
    """Draw each solved point's reprojection and its deviation from the track.

    On the undistorted plate (Undistort Plate, Shift+F7) both go into undistorted
    pixels: the 3D point at its pinhole position, the 2D track through the lens
    (viewport.plate_to_view), so the deviation line is the same one as on the plate
    as shot, only seen in the undistorted image."""
    from rexjaw.core import lens as lensmod
    from rexjaw.core.solve.build import camera_has_pose, plate_size
    from rexjaw.core.solve.transforms import camera_to_world, group_to_world

    def draw(painter, xf, frame):
        if not panel.show_overlay.isChecked():
            return
        cam = window.active_camera()
        if cam is None or not camera_has_pose(cam):
            return
        p = window.session.project
        (W, H), _ = plate_size(p, cam)
        lens = p.try_find(cam.lens_id) if cam.lens_id else None
        M = camera_to_world(cam, frame)
        f = cam.value("focal", frame, lens.value("focal_mm", frame) if lens is not None else 35.0)
        fx = f * W / cam.filmback[0]
        fy = fx * cam.pixel_aspect
        co = lens.center_offset if lens is not None else (0.0, 0.0)
        cx, cy = W / 2 + co[0] * W / cam.filmback[0], H / 2 - co[1] * W * cam.pixel_aspect / cam.filmback[0]
        shot = frame * cam.sync_rate + cam.frame_offset
        X, tracked = [], []
        for g in p.groups:
            T = group_to_world(p, g, shot) if g.kind == "object" else np.eye(4)
            for pt in g.points:
                if not pt.solved:
                    continue
                if g.kind == "mocap":
                    if "pos_x" not in pt.curves:
                        continue
                    pos = np.array([pt.curves[c].evaluate(shot) for c in ("pos_x", "pos_y", "pos_z")])
                else:
                    pos = T[:3, :3] @ np.asarray(pt.pos) + T[:3, 3]
                tr = pt.tracks.get(cam.id)
                X.append(pos)
                tracked.append(tr.at(frame) if tr is not None else None)
        if not X:
            return
        X = np.array(X)
        xc = (X - M[:3, 3]) @ M[:3, :3]
        z = -xc[:, 2]
        ok = z > 1e-9
        uv = np.c_[cx + fx * xc[:, 0] / np.where(ok, z, 1), cy - fy * xc[:, 1] / np.where(ok, z, 1)]
        vp = window.viewport
        undistorted = vp.warp is not None      # the view shows ideal (undistorted) pixels
        if not undistorted:
            uv = lensmod.distort(cam, lens, frame, uv, W, H)
        pen_p = QPen(QColor("#4cd964"))
        pen_p.setWidthF(1.2)
        pen_e = QPen(QColor("#ff3b30"))
        pen_e.setWidthF(1.0)
        # one call per pen for all points (playback draws this every frame)
        has = np.array([t is not None for t in tracked])
        T = np.full((len(tracked), 2), np.nan)
        if has.any():
            T[has] = vp.plate_to_view(np.array([t for t in tracked if t is not None], np.float64))
        good = ok & np.all(np.isfinite(uv), 1)
        sx, sy = xf.sx, xf.sy
        W_ = np.c_[xf.ww / 2 + (uv[:, 0] - xf.cx) * sx, xf.wh / 2 + (uv[:, 1] - xf.cy) * sy]
        Tw = np.c_[xf.ww / 2 + (T[:, 0] - xf.cx) * sx, xf.wh / 2 + (T[:, 1] - xf.cy) * sy]
        crosses, errs = [], []
        for (wx, wy), (tx, ty), g in zip(W_.tolist(), Tw.tolist(), good.tolist()):
            if not g:
                continue
            crosses.append(QLineF(wx - 4, wy, wx + 4, wy))
            crosses.append(QLineF(wx, wy - 4, wx, wy + 4))
            if tx == tx and ty == ty:                 # not NaN
                errs.append(QLineF(wx, wy, tx, ty))
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setPen(pen_p)
        painter.drawLines(crosses)
        painter.setPen(pen_e)
        painter.drawLines(errs)
    return draw


def install(window):
    panel = SolverPanel(window)
    outliers = OutlierPanel(window)
    attrs = getattr(window, "attrs", None)
    if attrs is not None and hasattr(attrs, "clear_edited"):
        panel.solve_done.connect(lambda _res: attrs.clear_edited())     # 3DE: a calc clears the " (*)" marks
    window.add_dock(panel, "Calc Settings", "dock.solve", Qt.RightDockWidgetArea, layouts=("Solving",))
    outliers.dock = window.add_dock(outliers, "Outliers", "dock.solve_outliers", Qt.RightDockWidgetArea,
                                    layouts=("Solving",))
    reg = window.reg
    m = window.solve_menu
    m.addAction(reg.add("solve.run", "Calc All From &Scratch", lambda: panel.start(False), "Solve cameras and points", default="Alt+C"))
    m.addAction(reg.add("solve.refine", "Calc &Refine (Keep Current Result)", lambda: panel.start(True),
                        "Refine the current solve", default="Shift+F5"))
    m.addAction(reg.add("solve.current_frame", "Calc &Current Frame",
                        lambda: panel.start(True, frames=[int(window.playback.frame)]),
                        "Re-solve only the current frame", default="Ctrl+F5"))
    m.addAction(reg.add("solve.track_and_solve", "&Track and Solve", lambda: panel.start_shot(),
                        "From the plate to a solved camera in one go", default="Ctrl+Alt+C"))
    m.addAction(reg.add("solve.check_shot", "Chec&k Shot", panel.check_shot,
                        "Name the frames where the solved camera is loose, and why"))
    m.addAction(reg.add("solve.cancel", "Ca&ncel Calc", panel.cancel, default="Alt+F5"))
    m.addSeparator()
    m.addAction(reg.add("solve.find_outliers", "Find &outliers", outliers.find_and_show, default="F8"))
    m.addAction(reg.add("solve.disable_outliers", "&Disable outliers", lambda: outliers.disable(False),
                        default="Shift+F8"))
    m.addSeparator()
    window.viewport.overlays.append(_overlay(window, panel))
    return {"panel": panel, "outliers": outliers}
