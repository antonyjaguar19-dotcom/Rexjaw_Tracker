"""Render menu: undistorted plates, redistort, STMaps, overlays, playblasts.

Every render runs on a worker thread with a progress bar and a Cancel button;
the dialog stays open and the rest of the UI keeps working.

    Render > Undistorted Plate...      Ctrl+R
    Render > Playblast...              Ctrl+Shift+R
    Render > Redistort CG...
    Render > STMaps...
    Render > Wireframe and Cones...
"""
from __future__ import annotations

import copy
import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.render.jobs import KINDS, Cancelled, RenderSettings, make_job
from rexjaw.core.render.sampling import FILTERS
from rexjaw.ui.extensions.pipeline_common import BackgroundJob, default_dir, recall, remember

log = logging.getLogger(__name__)
DEFAULT_OUT = {"ud": "render/{cam}_ud.####.exr", "redistort": "render/{cam}_redistort.####.exr",
               "stmap": "stmap", "overlay": "render/{cam}_overlay.####.png",
               "playblast": "render/{cam}_playblast.####.jpg"}


class RenderDialog(QDialog):
    def __init__(self, window, kind: str = "ud"):
        super().__init__(window)
        self.win = window
        self.job: BackgroundJob | None = None
        self.result = None
        self.error = None
        self.setWindowTitle("Render")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        lay.addLayout(form)
        self.kind = QComboBox()
        for k, label in KINDS.items():
            self.kind.addItem(label, k)
        form.addRow("Render", self.kind)
        self.camera = QComboBox()
        form.addRow("Camera", self.camera)
        rng = QWidget()
        rh = QHBoxLayout(rng)
        rh.setContentsMargins(0, 0, 0, 0)
        self.first, self.last = QSpinBox(), QSpinBox()
        for sb in (self.first, self.last):
            sb.setRange(-10_000_000, 10_000_000)
        for w in (self.first, QLabel("to"), self.last):
            rh.addWidget(w)
        b_cur = QPushButton("Current")
        b_cur.clicked.connect(self._current_frame)
        rh.addWidget(b_cur)
        form.addRow("Frames", rng)
        self.output = QLineEdit()
        form.addRow("Output (####)", self._row(self.output, self._pick_output))
        self.input = QLineEdit()
        self.input.setPlaceholderText("CG render at the overscan size, ####")
        form.addRow("CG input", self._row(self.input, self._pick_input))
        self.filter = QComboBox()
        self.filter.addItems(FILTERS)
        form.addRow("Filter", self.filter)
        self.overscan = QCheckBox("Automatic overscan (whole undistorted plate)")
        self.overscan.setChecked(True)
        form.addRow("", self.overscan)
        self.half = QCheckBox("EXR as half float (off = 32-bit)")
        self.half.setChecked(True)
        form.addRow("", self.half)
        st = QWidget()
        sh = QHBoxLayout(st)
        sh.setContentsMargins(0, 0, 0, 0)
        self.st_ud, self.st_rd = QCheckBox("Undistort map"), QCheckBox("Redistort map")
        self.st_ud.setChecked(True)
        self.st_rd.setChecked(True)
        sh.addWidget(self.st_ud)
        sh.addWidget(self.st_rd)
        form.addRow("STMaps", st)
        ov = QWidget()
        oh = QHBoxLayout(ov)
        oh.setContentsMargins(0, 0, 0, 0)
        self.wire, self.cones, self.points = QCheckBox("Wireframes"), QCheckBox("Cones"), QCheckBox("Points")
        for cb in (self.wire, self.cones, self.points):
            cb.setChecked(True)
            oh.addWidget(cb)
        form.addRow("Draw", ov)
        self.cone_size = QDoubleSpinBox()
        self.cone_size.setRange(0, 1e6)
        self.cone_size.setDecimals(3)
        self.cone_size.setSpecialValueText("automatic")
        form.addRow("Cone size", self.cone_size)
        self.burn = QCheckBox("Burn-in (shot, frame, focal, solve error)")
        self.burn.setChecked(True)
        form.addRow("", self.burn)
        self.shot = QLineEdit()
        form.addRow("Shot name", self.shot)
        self.movie = QCheckBox("Also write a QuickTime .mov")
        form.addRow("", self.movie)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        bh = QHBoxLayout()
        self.b_render = QPushButton("Render")
        self.b_cancel = QPushButton("Cancel")
        self.b_close = QPushButton("Close")
        self.b_cancel.setEnabled(False)
        self.b_render.clicked.connect(self.start)
        self.b_cancel.clicked.connect(self.cancel)
        self.b_close.clicked.connect(self.close)
        for b in (self.b_render, self.b_cancel, self.b_close):
            bh.addWidget(b)
        lay.addLayout(bh)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.camera.currentIndexChanged.connect(self._camera_changed)
        self.refresh()
        self.set_kind(kind)

    @staticmethod
    def _row(edit, pick):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QPushButton("...")
        b.setFixedWidth(28)
        b.clicked.connect(pick)
        h.addWidget(b)
        return w

    def refresh(self) -> None:
        self.camera.blockSignals(True)
        self.camera.clear()
        for c in self.win.session.project.cameras:
            self.camera.addItem(c.name, c.id)
        active = getattr(self.win, "camera_id", "")
        i = self.camera.findData(active)
        self.camera.setCurrentIndex(max(i, 0))
        self.camera.blockSignals(False)
        self._camera_changed()

    def _cam(self):
        cid = self.camera.currentData()
        return next((c for c in self.win.session.project.cameras if c.id == cid), None)

    def _camera_changed(self) -> None:
        c = self._cam()
        if c is not None:
            self.first.setValue(c.first_frame)
            self.last.setValue(c.last_frame)
        self._kind_changed()

    def _current_frame(self) -> None:
        f = int(self.win.playback.frame)
        self.first.setValue(f)
        self.last.setValue(f)

    def set_kind(self, kind: str) -> None:
        i = self.kind.findData(kind)
        if i >= 0:
            self.kind.setCurrentIndex(i)
        self._kind_changed()

    def _kind_changed(self) -> None:
        k = self.kind.currentData()
        c = self._cam()
        name = (c.name if c else "cam").replace(" ", "_")
        saved = recall("render").get(k, {})
        out = saved.get("output") or f"{default_dir(self.win)}/{DEFAULT_OUT[k].format(cam=name)}"
        self.output.setText(out)
        vis = {"input": k == "redistort", "filter": k in ("ud", "redistort"),
               "overscan": k in ("ud", "redistort", "stmap"), "stmap": k == "stmap",
               "overlay": k in ("overlay", "playblast"), "burn": k == "playblast"}
        self.input.parentWidget().setEnabled(vis["input"])
        self.filter.setEnabled(vis["filter"])
        self.overscan.setEnabled(vis["overscan"])
        self.half.setEnabled(k in ("ud", "redistort"))
        for w in (self.st_ud, self.st_rd):
            w.setEnabled(vis["stmap"])
        for w in (self.wire, self.cones, self.points, self.cone_size, self.movie):
            w.setEnabled(vis["overlay"])
        self.burn.setEnabled(vis["burn"])
        self.shot.setEnabled(vis["burn"])

    def _pick_output(self) -> None:
        if self.kind.currentData() == "stmap":
            p = QFileDialog.getExistingDirectory(self, "STMap folder", self.output.text())
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Output (use #### for the frame)", self.output.text(),
                                               "Images (*.exr *.jpg *.png)")
        if p:
            self.output.setText(p)

    def _pick_input(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "CG render (any frame)", self.input.text() or default_dir(self.win),
                                           "Images (*.exr *.jpg *.png)")
        if p:
            from rexjaw.core.footage import detect

            self.input.setText(detect(p).pattern)

    def settings(self) -> RenderSettings:
        return RenderSettings(
            output=self.output.text().strip(), camera_id=self.camera.currentData() or "",
            first=self.first.value(), last=self.last.value(), filter=self.filter.currentText(),
            overscan=self.overscan.isChecked(), half=self.half.isChecked(), input=self.input.text().strip(),
            stmap_undistort=self.st_ud.isChecked(), stmap_redistort=self.st_rd.isChecked(),
            wireframe=self.wire.isChecked(), cones=self.cones.isChecked(), points=self.points.isChecked(),
            cone_size=self.cone_size.value(), burn_in=self.burn.isChecked(),
            shot_name=self.shot.text().strip() or (self.win.session.path.stem if self.win.session.path else ""),
            movie=self.movie.isChecked())

    # ------------------------------------------------------------- running
    def start(self, wait: bool = False) -> None:
        if self.job is not None and self.job.running:
            return
        kind = self.kind.currentData()
        s = self.settings()
        project = copy.deepcopy(self.win.session.project)   # the artist may keep editing
        try:
            job = make_job(kind, project, s)
        except Exception as exc:
            self.status.setText(f"Cannot render: {exc}")
            return
        saved = recall("render")
        saved[kind] = {"output": s.output}
        remember("render", saved)
        self.result = self.error = None
        self.job = BackgroundJob(lambda progress, cancel: job.run(progress, cancel), self)
        self.job.progress.connect(self._progress)
        self.job.done.connect(self._done)
        self.b_render.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.bar.setValue(0)
        self.status.setText(f"Rendering {job.title}...")
        log.info("Render started: %s", job.title)
        self.job.start()
        if wait:
            self.job.wait()

    def cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()
            self.status.setText("Cancelling...")

    def _progress(self, frac: float, text: str) -> None:
        self.bar.setValue(int(1000 * max(0.0, min(1.0, frac))))
        self.status.setText(text)

    def _done(self, res, err) -> None:
        self.b_render.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.result, self.error = res, err
        if err is not None:
            msg = "Render cancelled" if isinstance(err, Cancelled) else f"Render failed: {err}"
            self.status.setText(msg)
            (log.info if isinstance(err, Cancelled) else log.error)(msg)
            return
        self.bar.setValue(1000)
        text = f"Done: {len(res.files)} file(s)" + "".join(f"\n{n}" for n in res.notes)
        self.status.setText(text)
        log.info("Render finished: %d file(s)", len(res.files))


def open_dialog(window, kind: str = "ud") -> RenderDialog:
    state = window.extensions.get("pipeline_render")
    dlg = state.get("dialog") if isinstance(state, dict) else None
    if dlg is None:
        dlg = RenderDialog(window, kind)
        if isinstance(state, dict):
            state["dialog"] = dlg
    else:
        dlg.refresh()
        dlg.set_kind(kind)
    dlg.show()
    dlg.raise_()
    return dlg


def install(window):
    reg = window.reg
    menu = QMenu("&Render", window)
    tail = getattr(window, "_file_tail", None)       # RexJaw menu, after Export Project (3DE: File)
    if tail is not None:
        window.file_menu.insertMenu(tail, menu)
    else:
        window.menuBar().insertMenu(window.env_menu.menuAction(), menu)
    window.render_menu = menu
    menu.addAction(reg.add("pipeline.render_ud", "&Undistorted Plate...", lambda: open_dialog(window, "ud"),
                           "Render the plate without lens distortion", default="Ctrl+R"))
    menu.addAction(reg.add("pipeline.render_playblast", "&Playblast...", lambda: open_dialog(window, "playblast"),
                           "Plate with overlays and burn-in, optionally as a movie", default="Ctrl+Shift+R"))
    menu.addSeparator()
    menu.addAction(reg.add("pipeline.render_redistort", "&Redistort CG...",
                           lambda: open_dialog(window, "redistort"), "Put a CG render back into plate pixels"))
    menu.addAction(reg.add("pipeline.render_stmap", "&STMaps...", lambda: open_dialog(window, "stmap"),
                           "32-bit EXR undistort / redistort maps"))
    menu.addAction(reg.add("pipeline.render_overlay", "&Wireframe and Cones...",
                           lambda: open_dialog(window, "overlay"), "Plate with geometry and cones on 3D points"))
    return {"dialog": None, "menu": menu}
