"""3DE's Distortion Grid window (F3): the plate view's own menus and
buttons, entry for entry as 3DEqualizer4 has them.

Header: the window's name (the control sets), Edit, View, Options, Calc and
Config. A matrix of points (rexjaw/core/lens/matrix.py) is placed over the
chart: Reset Distortion Grid lays it out, its points are dragged (Manual),
snapped onto the chart's corners (Snap, Auto Snap) and added or deleted a row
or column at a time. Reset Matrix starts small: a few squares in the middle of
the image, dragged inside to move it and at its four corners to fit it onto
squares of the chart; Ctrl+arrow then adds a row or column on that side and
Alt+arrow deletes it again. Calc Distortion/Camera Geometry calibrates the lens from
the placed points of every frame with a matrix (with no matrix, from the
corners the chart detection finds). In the view: click a matrix point to
select it (Shift adds), drag it to place it. RexJaw's straight-line
calibration and lens library stay at the bottom of the Edit and Calc
menus, under a separator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QTextDocumentFragment
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QMenu)

from rexjaw.core.lens import matrix as MX

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.extensions.track_window import MTOptions

ENV = "Lens"
SIDES = (("left", "Lefthand Column"), ("right", "Righthand Column"), ("top", "Top Row"), ("bottom", "Bottom Row"))


@dataclass
class DistortionOptions(MTOptions):
    infos: str = "none"
    tracking_boxes: bool = False
    show_matrix: bool = True
    show_disabled: bool = False
    snap_release: bool = True       # Options > Automatically Snap on Release
    snap_added: bool = True         # Options > Automatically Snap Added Points (Auto Snap: both)


def _values_dialog(parent, title: str, fields) -> dict | None:
    d = QDialog(parent)
    d.setWindowTitle(title)
    f = QFormLayout(d)
    boxes = {}
    for key, text, val in fields:
        b = QDoubleSpinBox()
        b.setRange(-1e6, 1e6)
        b.setDecimals(3)
        b.setValue(val)
        f.addRow(text, b)
        boxes[key] = b
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    f.addRow(bb)
    if d.exec() != QDialog.Accepted:
        return None
    return {k: b.value() for k, b in boxes.items()}


class MatrixTool:
    """Viewport tool of the Distortion Grid window: click a matrix point to
    select it (Shift adds), drag it to place it (Manual); with Automatically
    Snap on Release it snaps where it is dropped.

    The small start grid (Reset Matrix) is fitted first: drag inside it to move
    it, drag one of its four corners to pull the whole grid onto the chart. Once
    it has grown a corner is a point like any other; Ctrl+drag still moves or
    pulls the whole grid."""

    def __init__(self, win: "DistortionWindow"):
        self.win = win
        # ("point", index) | ("corner", which) | ("move", None), where pressed, where now
        self.drag: tuple[str, int | None, tuple[float, float], tuple[float, float]] | None = None

    def _plate(self, ix, iy) -> tuple[float, float] | None:
        """Where the mouse is on the plate (the view may show it undistorted)."""
        x, y = np.asarray(self.win.w.viewport.view_to_plate([[ix, iy]]), float)[0]
        return (float(x), float(y)) if np.isfinite(x) and np.isfinite(y) else None

    def _hit(self, at):
        m = self.win.matrix()
        if m is None:
            return None, None
        xf = self.win.w.viewport.xf
        r = 8.0 / max(abs(xf.sx), 1e-9)
        return m, MX.nearest(m, at, r)

    def press(self, e, ix, iy) -> bool:
        if e.button() != Qt.LeftButton:
            return False
        at = self._plate(ix, iy)
        m, i = self._hit(at) if at is not None else (None, None)
        if m is None:
            return False
        whole = (bool(m.get("fit")) or bool(e.modifiers() & Qt.ControlModifier)) \
            and not e.modifiers() & Qt.ShiftModifier
        if whole and i in MX.corners(m):
            self.drag = ("corner", MX.corners(m).index(i), at, at)
            return True
        if i is None:
            if not e.modifiers() & Qt.ShiftModifier:
                self.win.selected = set()
                self.win.w.viewport.update()
            if whole and MX.inside(m, at):
                self.drag = ("move", None, at, at)
            return True
        if e.modifiers() & Qt.ShiftModifier:
            self.win.selected ^= {i}
        elif i not in self.win.selected:
            self.win.selected = {i}
        self.drag = ("point", i, at, at)
        return True

    def move(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        at = self._plate(ix, iy)
        if at is not None:
            self.drag = self.drag[:3] + (at,)
        self.win.w.viewport.update()
        return True

    def shown(self, m: dict) -> dict:
        """The matrix as it looks with the drag in progress."""
        if self.drag is None:
            return m
        kind, k, a, b = self.drag
        if np.hypot(b[0] - a[0], b[1] - a[1]) < 0.25:
            return m
        if kind == "corner":
            return MX.set_corner(m, k, b)
        if kind == "move":
            return MX.shift(m, b[0] - a[0], b[1] - a[1])
        return MX.move(m, k, b) if k < len(m["pts"]) else m

    def release(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        m = self.win.matrix()
        new = self.shown(m) if m is not None else None
        kind, k, _a, _b = self.drag
        self.drag = None
        self.win.w.viewport.update()
        if new is None or new is m:
            return True
        if self.win.o.snap_release:
            img = self.win._image()
            if img is not None:
                new, _n = MX.snap(new, img, [k] if kind == "point" else None, float(self.win._cam().snap_noise))
        self.win._store(new, {"point": "Move matrix point", "corner": "Fit matrix corner",
                              "move": "Move matrix"}[kind])
        return True


class DistortionWindow(ControlWindow):
    title = "Distortion Grid"

    def __init__(self, window, mt):
        super().__init__(window, DistortionOptions())
        self.mt = mt
        self.panel = window.extensions.get("lens_calibrate")
        self._register()
        self._menus = None
        mt.windows[ENV] = self

    def message(self, text: str, ms: int = 6000) -> None:
        self.w.statusBar().showMessage(text, ms)

    def _register(self) -> None:
        s = dict(script=True)
        pan = self.panel
        self.tool = MatrixTool(self)
        self.selected: set[int] = set()
        self._add("dg.reset_grid", "Reset Distortion Grid", self.reset_grid)
        for k, text in SIDES:
            arrow = {"left": "Left", "right": "Right", "top": "Up", "bottom": "Down"}[k]
            self._add(f"dg.add.{k}", text, lambda k=k: self._side_key(k, True), key=f"Ctrl+{arrow}",
                      tip=f"Add a {'row' if k in ('top', 'bottom') else 'column'} on this side of the matrix")
            self._add(f"dg.delete.{k}", text, lambda k=k: self._side_key(k, False), key=f"Alt+{arrow}",
                      tip=f"Delete the outer {'row' if k in ('top', 'bottom') else 'column'} on this side")
        for k, text in (("released", "Released"), ("manual", "Manually Snapped"), ("auto", "Automatically Snapped")):
            self._add(f"dg.status.{k}", text, lambda k=k: self.set_status(k))
        self._add("dg.enable", "Enable Matrix Points", lambda: self.set_enabled(True))
        self._add("dg.disable", "Disable Matrix Points", lambda: self.set_enabled(False))
        self._add("dg.enable_btn", "Enable Points", lambda: self.set_enabled(True))
        self._add("dg.disable_btn", "Disable Points", lambda: self.set_enabled(False))
        self._add("dg.reset_matrix", "Reset Matrix", self.reset_matrix if pan is not None else None)
        for aid, text, slot in (("dg.stmap_matrix", "Convert stMap Image File to Matrix...", self.stmap_matrix),
                                ("dg.regular_points", "Create Regular Points from Matrix", self.regular_points),
                                ("dg.lookup", "Distortion 2D Lookup Table Tool...", self.lookup_table),
                                ("dg.animate", "Distortion Animation Tool...", self.animate),
                                ("dg.conversion", "Distortion Conversion...", self.conversion),
                                ("dg.flatten_rot", "Flatten Lens Rotation...", self.flatten_rotation),
                                ("dg.image_warp", "Image Warp", self.image_warp),
                                ("dg.squeeze", "Normalize Squeeze X/Y for Focus Driven Anamorphic", self.squeeze),
                                ("dg.smart_reset", "Smart Reset Matrix...", self.smart_reset),
                                ("dg.transform", "Transform Matrix Points...", self.transform_points)):
            self._add(aid, text, slot, **s)
        self._add("dg.overscan_box", "Calc Lens Distortion Overscan Bounding Box", self.overscan_box, **s)
        self._toggle("dg.show_fov", "Show FOV", "show_fov")
        self._toggle("dg.show_matrix", "Show Matrix", "show_matrix", self._apply)
        self._toggle("dg.show_disabled", "Show Disabled Matrix Points", "show_disabled", self._apply)
        self._add("dg.remove_rshutter", "Remove Rolling Shutter",
                  lambda: getattr(self.w, "rs_view", None) and self.w.rs_view.toggle("dg.remove_rshutter"),
                  checkable=True)
        self._toggle("dg.snap_release", "Automatically Snap on Release", "snap_release")
        self._toggle("dg.snap_added", "Automatically Snap Added Points", "snap_added")
        self.auto_snap = self._add("dg.auto_snap", "Auto Snap", self._auto_snap, checkable=True,
                                   tip="Matrix points snap onto the chart's corners when they are dropped or added")
        self.auto_snap.setChecked(self.o.snap_release and self.o.snap_added)
        self._add("dg.calc", "Calc Distortion/Camera Geometry...", self.calc if pan is not None else None)
        self._add("dg.snap", "Snap", self.snap if pan is not None else None)
        self._toggle("dg.full_frame", "Full Frame", "full_frame", self.mt._full_frame_changed)
        self.w.viewport.overlays.append(self.draw_matrix)
        changed = getattr(self.w, "environment_changed", None)
        if changed is not None:
            changed.connect(self._environment_changed)

    def _environment_changed(self, name: str) -> None:
        """The matrix takes the mouse in its own window only."""
        vp, pan = self.w.viewport, self.panel
        if name == ENV:
            self.take_mouse()
            return
        mine = vp.tool is self.tool or (pan is not None and vp.tool is pan.tool)
        if pan is not None:
            pan.set_drawing(False)
        if mine:
            ctl = getattr(self.w, "track", None)
            vp.set_tool(getattr(ctl, "point_tool", None))

    def take_mouse(self) -> None:
        """The mouse works on the grid, when this window shows one."""
        pan = self.panel
        if getattr(self.w, "environment", "") == ENV and (pan is None or pan.method == "grid") \
                and self.matrix() is not None:
            self.w.viewport.set_tool(self.tool)

    # --------------------------------------------------------------- matrix

    def _cam(self):
        return self.w.active_camera()

    def _frame(self) -> int:
        return int(self.w.playback.frame)

    def matrix(self) -> dict | None:
        cam = self._cam()
        return None if cam is None else MX.matrix(self.w.session.project, cam.id, self._frame())

    def _store(self, m: dict | None, label: str) -> None:
        cam = self._cam()
        if cam is None:
            return
        self.w.session.batch(label, [MX.set_cmd(self.w.session.project, cam.id, self._frame(), m, label)])
        self.w.viewport.update()

    def _sel(self, m: dict) -> list[int]:
        return sorted(i for i in self.selected if i < len(m["pts"])) or list(range(len(m["pts"])))

    def _image(self):
        cam = self._cam()
        if cam is None or not cam.footage:
            return None
        return self.w.plates.frame_blocking(cam, self._frame(), 1)

    def reset_grid(self) -> None:
        """Reset Distortion Grid: a regular matrix of the camera's Number of
        Columns x Rows (Attribute Editor) over the image."""
        cam = self._cam()
        if cam is None:
            self.message("No camera.")
            return
        w, h = cam.width or 1920, cam.height or 1080
        self.selected = set()
        self._store(MX.regular(int(cam.grid_columns), int(cam.grid_rows), w, h), "Reset distortion grid")
        self.w.viewport.set_tool(self.tool)

    def _need(self) -> dict | None:
        m = self.matrix()
        if m is None:
            self.message("No matrix on this frame: press Reset Matrix first.")
        return m

    def _auto_snap(self) -> None:
        """Auto Snap: both "Automatically Snap" options at once."""
        self.o.snap_release = self.o.snap_added = self.auto_snap.isChecked()
        self._sync_checks()

    def _side_key(self, side: str, add: bool) -> None:
        if getattr(self.w, "environment", "") != ENV:
            self.message("Ctrl+arrow and Alt+arrow work on the matrix of the Distortion Grid window (F3).")
            return
        self.edit_sides(side, add)

    def edit_sides(self, side: str, add: bool) -> None:
        m = self._need()
        if m is None:
            return
        n0 = len(m["pts"])
        m2 = MX.add_side(m, side) if add else MX.delete_side(m, side)
        if len(m2["pts"]) == n0:
            self.message("A matrix keeps two rows and two columns.")
            return
        if self.w.viewport.tool is not self.tool:
            self.w.viewport.set_tool(self.tool)
        if add and self.o.snap_added:
            img = self._image()
            if img is not None:
                m2 = MX.settle(m2, img.shape[1], img.shape[0])       # (also outside the image)
                new = [i for i in range(len(m2["pts"])) if m2["status"][i] == "released"]
                m2, _n = MX.snap(m2, img, new, float(self._cam().snap_noise))
        self.selected = set()
        self._store(m2, ("Add" if add else "Delete") + f" matrix {side} points ({n0} -> {len(m2['pts'])})")

    def set_status(self, status: str) -> None:
        m = self._need()
        if m is not None:
            self._store(MX.set_status(m, self._sel(m), status), f"Set matrix points {status}")

    def set_enabled(self, on: bool) -> None:
        m = self._need()
        if m is not None:
            self._store(MX.set_enabled(m, self._sel(m), on), "Enable matrix points" if on else
                        "Disable matrix points")

    def transform_points(self) -> None:
        m = self._need()
        if m is None:
            return
        v = _values_dialog(self.w, "Transform Matrix Points", (("dx", "Offset X (px)", 0.0), ("dy", "Offset Y (px)", 0.0),
                                                               ("s", "Scale", 1.0), ("r", "Rotation (deg)", 0.0)))
        if v is not None:
            self._store(MX.transform(m, sorted(self.selected), **v), "Transform matrix points")

    def smart_reset(self) -> None:
        """Smart Reset Matrix: on a found chart the matrix takes its corners;
        otherwise the matrix is laid out through the lens's current distortion."""
        cam = self._cam()
        if cam is None:
            return
        img = self._image()
        found = MX.find(img, float(cam.snap_noise)) if img is not None else None
        if found is not None:
            self._store(found, "Smart reset matrix (chart)")
            self.take_mouse()
            return
        st = self._lens()
        m = self.matrix() or MX.regular(int(cam.grid_columns), int(cam.grid_rows), cam.width or 1920,
                                        cam.height or 1080)
        if st is None:
            self._store(m, "Smart reset matrix")
            return
        _c, _l, model, params, ctx = st
        self._store(MX.distorted_regular(m, model, params, ctx), "Smart reset matrix (lens)")

    def snap(self) -> int:
        """Snap: matrix points onto the chart's corners (Auto); with no
        matrix, the chart detection finds the corners (3DE: snap the matrix)."""
        m = self.matrix()
        if m is not None:
            img = self._image()
            if img is None:
                self.message("Snap: no image on this frame.")
                return 0
            sel = sorted(self.selected) or None
            m2, n = MX.snap(m, img, sel, float(self._cam().snap_noise))
            self._store(m2, "Snap matrix points")
            self.message(f"Snap: {n} matrix point(s) snapped")
            return n
        return self.panel.find_chart()

    def calc(self):
        """Calc Distortion/Camera Geometry: from the straight lines when the guide
        is on them, else from the grids (with none, the chart is looked for)."""
        pan = self.panel
        if pan.method == "lines" and pan.lines():
            res, label = pan.straighten(), pan.line_label
        else:
            if not pan.detections:
                self.snap()
            res, label = pan.calibrate(), pan.grid_label
        if res is None:
            self.message(QTextDocumentFragment.fromHtml(label.text()).toPlainText())
        elif label is pan.line_label:
            self.message(f"Lines straightened: {res.rms_px:.3f} px RMS")
        else:
            self.message(f"Distortion calibration: {res.rms_px:.3f} px RMS ({res.max_px:.3f} px max)")
        return res

    def regular_points(self) -> None:
        m = self._need()
        cam = self._cam()
        ctl = getattr(self.w, "track", None)
        if m is None or cam is None or ctl is None:
            return
        g = ctl.target_group()
        if g is None:
            self.message("No point group.")
            return
        cmds, made = MX.to_points_cmds(self.w.session.project, cam, g, m, self._frame())
        if cmds:
            self.w.session.batch("Create regular points from matrix", cmds)
        self.message(f"{len(made)} point(s) created from the matrix")

    def stmap_matrix(self, path: str | None = None) -> None:
        cam = self._cam()
        if cam is None:
            return
        if path is None:
            path, _f = QFileDialog.getOpenFileName(self.w, "Convert stMap Image File to Matrix", "",
                                                   "STMap (*.exr *.tif *.tiff);;All files (*)")
            if not path:
                return
        from rexjaw.core.lens.stmap import read_stmap

        st = read_stmap(path)
        self._store(MX.from_stmap(st, int(cam.grid_columns), int(cam.grid_rows)), "Matrix from stMap")

    def _lens(self):
        from rexjaw.ui.extensions.lens_editor import lens_state

        return lens_state(self.w)

    def _lens_cmds(self, params: dict, label: str, model_name: str | None = None) -> None:
        """Write lens parameters (after switching the model, when given)."""
        from rexjaw.core.lens import editing

        st = self._lens()
        cam, lens = st[0], st[1]
        if model_name and model_name != lens.model:
            self.w.session.batch(label + " (model)", editing.set_model_commands(lens, model_name))
            lens = self.w.session.project.find(lens.id)
        self.w.session.batch(label, editing.apply_values_commands(lens, params, self._frame(), cam))

    def lookup_table(self, path: str | None = None) -> None:
        from rexjaw.core.lens import tools as LT

        st = self._lens()
        if st is None:
            self.message("No lens.")
            return
        if path is None:
            path, _f = QFileDialog.getSaveFileName(self.w, "Distortion 2D Lookup Table", "distortion_lut.csv",
                                                   "CSV (*.csv)")
            if not path:
                return
        _c, lens, model, params, ctx = st
        LT.write_lookup_table(path, LT.lookup_table(model, params, ctx),
                              f"{lens.name} {model.name} frame {self._frame()} {ctx.width_px}x{ctx.height_px}")
        self.message(f"Lookup table written: {path}")

    def animate(self) -> None:
        """Distortion Animation Tool: key every distortion parameter (and the
        focal length) at this frame, so the lens animates between keys."""
        from rexjaw.core.lens import editing

        st = self._lens()
        if st is None:
            self.message("No lens.")
            return
        cam, lens, model, params, _ctx = st
        f = self._frame()
        cmds = []
        for p in model.params:
            if editing.param_mode(lens, p.name) != "animated":
                cmds += editing.set_mode_commands(lens, p.name, "animated", f, cam)
        cmds += editing.apply_values_commands(lens, params, f, cam)
        self.w.session.batch("Key distortion at frame", cmds)
        self.message(f"Distortion keyed at frame {f}")

    def conversion(self, dst: str | None = None) -> float | None:
        from rexjaw.core.lens import MODELS, get_model

        get_model("none")                    # registers the models
        model_names = lambda: sorted(MODELS)  # noqa: E731
        from rexjaw.core.lens import tools as LT

        st = self._lens()
        if st is None:
            self.message("No lens.")
            return None
        _c, lens, model, params, ctx = st
        if dst is None:
            d = QDialog(self.w)
            d.setWindowTitle("Distortion Conversion")
            f = QFormLayout(d)
            box = QComboBox()
            for n in model_names():
                if n not in ("none", model.name):
                    box.addItem(n)
            f.addRow("Convert to model", box)
            bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            bb.accepted.connect(d.accept)
            bb.rejected.connect(d.reject)
            f.addRow(bb)
            if d.exec() != QDialog.Accepted:
                return None
            dst = box.currentText()
        new, rms = LT.convert(model, params, get_model(dst), ctx)
        self._lens_cmds(new, f"Distortion conversion to {dst}", dst)
        self.message(f"Converted to {dst}: {rms:.3f} px RMS difference")
        return rms

    def flatten_rotation(self) -> float | None:
        from rexjaw.core.lens import tools as LT

        st = self._lens()
        if st is None:
            return None
        _c, _lens, model, params, ctx = st
        try:
            new, rms = LT.flatten_rotation(model, params, ctx)
        except ValueError as exc:
            self.message(f"Flatten Lens Rotation: {exc}")
            return None
        self._lens_cmds(new, "Flatten lens rotation")
        self.message(f"Lens rotation flattened: {rms:.3f} px RMS difference")
        return rms

    def squeeze(self) -> None:
        from rexjaw.core.lens import tools as LT

        st = self._lens()
        if st is None:
            return
        try:
            new = LT.normalize_squeeze(st[3])
        except ValueError as exc:
            self.message(f"Normalize Squeeze: {exc}")
            return
        self._lens_cmds(new, "Normalize squeeze X/Y")

    def image_warp(self, path: str | None = None) -> None:
        """Image Warp: the current frame undistorted through the lens, saved."""
        from rexjaw.core import image_io
        from rexjaw.core.lens import tools as LT

        st = self._lens()
        img = self._image()
        if st is None or img is None:
            self.message("Image Warp: needs a lens and an image.")
            return
        if path is None:
            path, _f = QFileDialog.getSaveFileName(self.w, "Image Warp (undistorted frame)",
                                                   f"undistorted.{self._frame():04d}.exr", "Images (*.exr *.png *.tif)")
            if not path:
                return
        _c, _l, model, params, ctx = st
        out = LT.warp_image(np.asarray(img, np.float32), model, params, ctx)
        writer = getattr(image_io, "write", None)
        if writer is not None:
            writer(path, out)
        else:
            import OpenImageIO as oiio

            o = oiio.ImageOutput.create(path)
            o.open(path, oiio.ImageSpec(out.shape[1], out.shape[0], out.shape[2], "half"))
            o.write_image(out)
            o.close()
        self.message(f"Undistorted frame written: {path}")

    # --------------------------------------------------------------- drawing

    def draw_matrix(self, p, xf, frame) -> None:
        if getattr(self.w, "environment", "") != ENV or not self.o.show_matrix:
            return
        cam = self._cam()
        if cam is None:
            return
        m = MX.matrix(self.w.session.project, cam.id, int(frame))
        if m is None:
            return
        m = self.tool.shown(m)
        handles = set(MX.corners(m)) if m.get("fit") else set()
        P = np.asarray(m["pts"], float)
        V = np.nan_to_num(np.asarray(self.w.viewport.plate_to_view(P), float), nan=-1e5, posinf=-1e5, neginf=-1e5)
        W = np.array([xf.image_to_widget(*q) for q in V])       # (undistorted: the grid goes with the plate)
        G = W.reshape(m["rows"], m["cols"], 2)
        en = np.asarray(m["enabled"], bool).reshape(m["rows"], m["cols"])
        col = {"white": (235, 235, 235), "red": (255, 80, 80), "green": (80, 230, 110), "blue": (90, 150, 255),
               "yellow": (250, 220, 70), "black": (20, 20, 20)}.get(cam.grid_color, (235, 235, 235))
        p.save()
        lines = []
        for j in range(m["rows"]):
            for i in range(m["cols"]):
                if not en[j, i] and not self.o.show_disabled:
                    continue
                if i + 1 < m["cols"] and (en[j, i + 1] or self.o.show_disabled):
                    lines.append(QLineF(*G[j, i], *G[j, i + 1]))
                if j + 1 < m["rows"] and (en[j + 1, i] or self.o.show_disabled):
                    lines.append(QLineF(*G[j, i], *G[j + 1, i]))
        # dark round light: a chart is black and white, and the grid shows on both
        edge = QColor(235, 235, 235, 150) if cam.grid_color == "black" else QColor(0, 0, 0, 150)
        for pen in (QPen(edge, 3), QPen(QColor(*col, 220), 1)):
            p.setPen(pen)
            p.drawLines(lines)
        stc = {"released": QColor(200, 200, 200), "manual": QColor(255, 70, 60), "auto": QColor(80, 230, 110)}
        for k, (q, s_, e) in enumerate(zip(W, m["status"], m["enabled"])):
            if not e and not self.o.show_disabled:
                continue
            c = QColor(stc.get(s_, QColor(200, 200, 200)))
            if not e:
                c.setAlpha(90)
            wide = 2 if k in self.selected else 1
            r = 4 if k in self.selected else 3
            for pen in (QPen(QColor(0, 0, 0, 150 if e else 60), wide + 2), QPen(c, wide)):
                p.setPen(pen)
                p.drawRect(QRectF(q[0] - r, q[1] - r, 2 * r, 2 * r))
                if k in handles:                       # pulled to fit the start grid
                    p.drawEllipse(QPointF(*q), 8, 8)
        p.restore()

    def overscan_box(self) -> None:
        from rexjaw.ui.extensions.lens_view import show_overscan_box

        show_overscan_box(self.w)

    def _apply(self) -> None:
        if self.panel is not None:
            self.panel.show_matrix = self.o.show_matrix

    def _sync_checks(self) -> None:
        super()._sync_checks()
        if hasattr(self, "auto_snap"):
            self.auto_snap.setChecked(self.o.snap_release and self.o.snap_added)
        ff = self.reg.actions.get("dg.full_frame")
        if ff is not None and ff.isChecked() != self.o.full_frame:
            ff.setChecked(self.o.full_frame)

    def _build(self) -> None:
        P = self._proxy
        edit = self._menu("Edit", [
            "dg.reset_grid", ("Add Points", [f"dg.add.{k}" for k, _t in SIDES]),
            ("Delete Points", [f"dg.delete.{k}" for k, _t in SIDES]),
            ("Set Matrix Point Status to", ["dg.status.released", "dg.status.manual", "dg.status.auto"]),
            "dg.enable", "dg.disable", "dg.reset_matrix", None,
            "dg.stmap_matrix", "dg.regular_points", "mt.distortion_values", "dg.lookup", "dg.animate",
            "dg.conversion", "dg.flatten_rot", "dg.image_warp", "dg.squeeze", "dg.smart_reset", "dg.transform", None,
            "lens.line_tool", "lens.library_load", "lens.library_save", "lens.file_import", "lens.file_export"])
        view = self._menu("View", [
            "dg.show_fov", P("Show Distortion Grid", "view.lens_grid"), "dg.show_matrix", "dg.show_disabled",
            P("Undistort Footage", "view.lens_undistort"), "dg.remove_rshutter"])
        options = self._menu("Options", ["dg.auto_snap", "dg.snap_release", "dg.snap_added",
                                         P("Enable Image Controls", "view.image_controls")])
        calc = self._menu("Calc", ["dg.calc", "dg.overscan_box", None, "lens.calibration", "lens.editor",
                                   "export.lens_stmaps"])
        self._menus = (edit, view, options, calc)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Calc  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
        return list(self._menus) + ([cfg] if cfg else [])

    # ----------------------------------------------------------- functions

    def reset_matrix(self) -> None:
        cam = self._cam()
        pan = self.panel
        pan.grid_result = None
        pan.grid_label.clear()
        pan.set_method("grid")
        self.selected = set()
        if cam is not None:
            w, h = cam.width or 1920, cam.height or 1080
            pan.show_matrix = self.o.show_matrix = True
            self._store(MX.small(w, h), "Reset matrix")
            self.w.viewport.set_tool(self.tool)
            self._sync_checks()
            self.message("Drag the grid's corners onto corners of the chart, then press Grow to Fill. "
                         "(Ctrl+arrow adds and Alt+arrow deletes a row or column on that side.)", 20000)
        else:
            self.message("Reset Matrix: no camera.")
        self.w.viewport.update()


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = DistortionWindow(window, mt)
    window.distortion_window = win
    return win
