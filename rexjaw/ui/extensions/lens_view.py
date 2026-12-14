"""Undistorted plate in the 2D viewport (GPU warp), distortion grid overlay,
and STMap export.

The undistorted view shows the plate through a warp map computed from the
active camera's lens at the current frame, over the automatic overscan box
(the whole undistorted plate, centred). Overlays and tools that work in plate
pixels should map points with window.viewport.plate_to_view / view_to_plate.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QWidget,
)

from rexjaw.core.lens.stmap import border_points, export_stmaps, overscan_box, view_warp
from rexjaw.ui.extensions.lens_editor import lens_state

log = logging.getLogger("rexjaw.lens")

GRID_DIVISIONS = (16, 9)


class LensView:
    def __init__(self, window):
        self.window = window
        self.undistorted = False
        self.show_grid = False
        self._key = None
        self._owns_warp = False
        self.box = None
        vp = window.viewport
        vp.overlays.append(self.draw_overlay)
        window.session.subscribe(self.update)
        window.playback.frame_changed.connect(lambda _f: self.update())
        window.active_camera_changed.connect(lambda _c: self.update())

    def _state(self):
        st = lens_state(self.window)
        if st is None or not st[2].params:
            return None
        return st

    def set_undistorted(self, on: bool) -> None:
        self.undistorted = bool(on)
        self._key = None
        self.update()

    def set_grid(self, on: bool) -> None:
        self.show_grid = bool(on)
        self.window.viewport.update()

    def update(self) -> None:
        vp = self.window.viewport
        st = self._state() if self.undistorted else None
        if st is None:
            if self._owns_warp:
                vp.set_warp(None)
                self._owns_warp = False
            self._key = None
            self.box = None
            vp.update()
            return
        _cam, _lens, model, p, ctx = st
        key = (model.name, tuple(sorted(p.items())), ctx)
        if key == self._key:
            return
        self._key = key
        self.box = overscan_box(model, p, ctx)
        step = 2 if ctx.width_px * ctx.height_px <= 2048 * 1200 else 4
        uv = view_warp(model, p, ctx, self.box, step)
        self._owns_warp = True
        vp.set_warp(uv, self.box,
                    plate_to_view=lambda xy, m=model, p=p, c=ctx: m.undistort(xy, p, c),
                    view_to_plate=lambda xy, m=model, p=p, c=ctx: m.distort(xy, p, c))

    # --------------------------------------------------------------- overlay
    def draw_overlay(self, painter, xf, frame) -> None:
        if not self.show_grid and not self.undistorted:
            return
        st = self._state()
        if st is None:
            return
        _cam, _lens, model, p, ctx = st
        w, h = ctx.width_px, ctx.height_px
        key = (repr(p), repr(getattr(ctx, "__dict__", ctx)), bool(self.undistorted), id(model))
        cached = getattr(self, "_grid_cache", None)
        if cached is not None and cached[0] == key:     # the lens did not change: reuse its grid
            mapped, border = cached[1], cached[2]
        else:
            mapped, border = self._grid(model, p, ctx, w, h)
            self._grid_cache = (key, mapped, border)
        self._paint_grid(painter, xf, mapped, border)

    def _grid(self, model, p, ctx, w, h):
        nx, ny = GRID_DIVISIONS
        lines = []
        for i in range(nx + 1):
            y = np.linspace(0, h, 64)
            lines.append(np.c_[np.full(64, w * i / nx), y])
        for j in range(ny + 1):
            x = np.linspace(0, w, 96)
            lines.append(np.c_[x, np.full(96, h * j / ny)])
        if self.undistorted:
            # how the plate's pixel grid lands in the undistorted image
            mapped = [model.undistort(ln, p, ctx) for ln in lines]
            border = model.undistort(border_points(w, h, 128), p, ctx)
        else:
            # where straight lines of the ideal image land on the plate
            mapped = [model.distort(ln, p, ctx) for ln in lines]
            border = None
        return mapped, border

    def _paint_grid(self, painter, xf, mapped, border) -> None:
        if self.show_grid:
            painter.setPen(QPen(QColor(255, 170, 60, 170), 1))
            for ln in mapped:
                painter.drawPath(_path(ln, xf))
        if self.undistorted and border is not None:
            painter.setPen(QPen(QColor(230, 230, 230, 200), 1, Qt.DashLine))
            n = len(border) // 4
            for k in range(4):
                painter.drawPath(_path(border[k * n:(k + 1) * n], xf))
            if self.box is not None:
                x0, y0, x1, y1 = self.box
                a, b = xf.image_to_widget(x0, y0), xf.image_to_widget(x1, y1)
                painter.setPen(QPen(QColor(120, 126, 133), 1, Qt.DotLine))
                painter.drawRect(QRectF(QPointF(*a), QPointF(*b)))


def _path(pts: np.ndarray, xf) -> QPainterPath:
    path = QPainterPath()
    pen_down = False
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    wpts = np.c_[xf.ww / 2 + (pts[:, 0] - xf.cx) * xf.sx, xf.wh / 2 + (pts[:, 1] - xf.cy) * xf.sy]
    for x, y in wpts.tolist():
        if not (x == x and y == y and abs(x) != float("inf") and abs(y) != float("inf")):
            pen_down = False
            continue
        q = QPointF(x, y)
        if pen_down:
            path.lineTo(q)
        else:
            path.moveTo(q)
            pen_down = True
    return path


# ------------------------------------------------------------- STMap export


class StmapDialog(QDialog):
    def __init__(self, parent, base: str):
        super().__init__(parent)
        self.setWindowTitle("Export Lens STMaps")
        form = QFormLayout(self)
        row = QHBoxLayout()
        self.folder = QLineEdit(str(Path.home()))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        host = QWidget()
        host.setLayout(row)
        form.addRow("Folder", host)
        self.base = QLineEdit(base)
        form.addRow("Base name", self.base)
        self.frames = QComboBox()
        self.frames.addItem("Current frame", "current")
        self.frames.addItem("Camera frame range", "range")
        form.addRow("Frames", self.frames)
        self.undist = QCheckBox("Undistort map")
        self.undist.setChecked(True)
        self.redist = QCheckBox("Redistort map")
        self.redist.setChecked(True)
        self.overscan = QCheckBox("Overscan (fit the whole undistorted plate)")
        self.overscan.setChecked(True)
        for cb in (self.undist, self.redist, self.overscan):
            form.addRow("", cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "STMap folder", self.folder.text())
        if d:
            self.folder.setText(d)


def export_dialog(window, view: LensView) -> None:
    st = view._state()
    if st is None:
        QMessageBox.information(window, "STMaps", "The active camera's lens has no distortion model.")
        return
    cam, lens = st[0], st[1]
    dlg = StmapDialog(window, f"{lens.name.replace(' ', '_')}")
    if dlg.exec() != QDialog.Accepted:
        return
    if dlg.frames.currentData() == "range" and cam is not None:
        frames = list(range(cam.first_frame, cam.last_frame + 1))
    else:
        frames = [int(window.playback.frame)]
    prog = QProgressDialog("Writing STMaps...", "Cancel", 0, len(frames), window)
    prog.setWindowModality(Qt.WindowModal)

    def progress(i, n):
        prog.setValue(i)
        return not prog.wasCanceled()

    try:
        paths, box = write_maps(window, frames, dlg.folder.text(), dlg.base.text() or "lens",
                                dlg.undist.isChecked(), dlg.redist.isChecked(), dlg.overscan.isChecked(), progress)
    except Exception as exc:
        log.exception("STMap export failed")
        QMessageBox.warning(window, "STMaps", f"Export failed: {exc}")
        return
    finally:
        prog.close()
    log.info("Wrote %d STMaps to %s (undistorted size %d x %d)", len(paths), dlg.folder.text(),
             box[2] - box[0], box[3] - box[1])


def write_maps(window, frames, folder, base, undistort=True, redistort=True, overscan=True, progress=None):
    """Write STMaps for the active camera's lens over `frames`."""
    items = []
    model = None
    for f in frames:
        st = lens_state(window, frame=f)
        if st is None:
            raise ValueError("no lens")
        model = st[2]
        items.append((f, st[3], st[4]))
    return export_stmaps(model, items, folder, base, undistort, redistort, overscan, progress)


def install(window):
    view = LensView(window)
    window.lens_view = view
    reg = window.reg
    def undistort_clicked() -> None:
        on = a_undist.isChecked()
        view.set_undistorted(on)
        mt = getattr(window, "manual_tracking", None)     # 3D Points follow (Without / With Distortion)
        if mt is not None and hasattr(mt, "undistort_toggled"):
            mt.undistort_toggled(on)

    a_undist = reg.add("view.lens_undistort", "Show Undistorted Plate", undistort_clicked, default="Shift+F7")
    a_undist.setCheckable(True)
    # Undistorted plate per environment: on by default in Lineup (F5), so the 2D
    # tracks and the solved 3D points are compared in undistorted pixels, as in
    # 3DE's lineup view; off elsewhere. A toggle is remembered for its environment.
    per_env = {"Lineup": True}
    current = {"env": getattr(window, "environment", "")}

    def env_changed(name: str) -> None:
        old = current["env"]
        if old:
            per_env[old] = a_undist.isChecked()
        current["env"] = name
        on = per_env.get(name, False)
        if on != a_undist.isChecked() or on != view.undistorted:
            a_undist.setChecked(on)
            view.set_undistorted(on)

    if hasattr(window, "environment_changed"):
        window.environment_changed.connect(env_changed)
    view.per_env = per_env
    a_grid = reg.add("view.lens_grid", "Show Distortion Grid", lambda: view.set_grid(a_grid.isChecked()),
                     default="Ctrl+F7")
    a_grid.setCheckable(True)
    a_export = reg.add("export.lens_stmaps", "Lens STMaps (EXR)...", lambda: export_dialog(window, view))
    for menu in (window.view_menu, window.lens_menu):
        menu.addSeparator()
        menu.addAction(a_undist)
        menu.addAction(a_grid)
    window.lens_menu.addAction(a_export)
    window.export_menu.addAction(a_export)
    return view


def overscan_bounding_box(window, frames=None):
    """Calc Lens Distortion Overscan Bounding Box: the box (x0, y0, x1, y1 in
    plate pixels) that holds the whole undistorted plate over the frames (all
    of the active camera's frames by default), or None without a lens."""
    from rexjaw.core.lens.stmap import overscan_box, union_box

    cam = window.active_camera()
    if frames is None:
        frames = range(cam.first_frame, cam.last_frame + 1) if cam is not None else [int(window.playback.frame)]
    boxes = []
    for f in frames:
        st = lens_state(window, frame=f)
        if st is None:
            return None
        boxes.append(overscan_box(st[2], st[3], st[4]))
    return union_box(boxes) if boxes else None


def show_overscan_box(window) -> None:
    box = overscan_bounding_box(window)
    if box is None:
        QMessageBox.information(window, "Overscan Bounding Box", "The active camera has no lens.")
        return
    x0, y0, x1, y1 = box
    w0, h0 = x1 + x0, y1 + y0          # the plate size (the box is centred on it)
    QMessageBox.information(
        window, "Overscan Bounding Box",
        f"Undistorted plate: {x1 - x0} x {y1 - y0} px\n"
        f"Box: x {x0} .. {x1}, y {y0} .. {y1}\n"
        f"Overscan: {(x1 - x0) / max(w0, 1):.4f} x {(y1 - y0) / max(h0, 1):.4f}")

