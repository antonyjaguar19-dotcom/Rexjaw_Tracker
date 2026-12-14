"""Orientation tools (Scene menu and 3D pane menu) and the scene manipulator.

All of them re-express the solved scene in one undo step without changing
reprojection (rexjaw.core.geometry.orient). Points come from the selection
(Object Browser or a click in a 3D pane), at the current frame.

The scene manipulator cycles move -> rotate -> scale -> off.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QInputDialog, QMessageBox, QWidget)

from rexjaw.core.geometry import orient, xform
from rexjaw.ui.view3d.context import get_context
from rexjaw.ui.view3d.manipulator import MODES, SceneManipulator

log = logging.getLogger("rexjaw.view3d")


class Orient:
    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)

    def _points(self, n_min: int, what: str):
        ids = self.ctx.selected_point_ids()
        p = self.ctx.project
        out = []
        for pid in ids:
            pt = p.find(pid)
            out.append(xform.point_world(p, pt, self.ctx.frame))
        if len(out) < n_min:
            QMessageBox.information(self.w, what, f"Select at least {n_min} point{'s' if n_min > 1 else ''} first.")
            return None
        return np.array(out)

    def _run(self, S, label):
        try:
            notes = orient.apply_scene_transform(self.ctx.session, S, label)
        except ValueError as exc:
            QMessageBox.warning(self.w, label, str(exc))
            return
        self.w.statusBar().showMessage(label + ("; " + "; ".join(notes) if notes else ""), 5000)

    def set_origin(self):
        P = self._points(1, "Set origin")
        if P is not None:
            self._run(orient.origin_at(P.mean(0)), "Set origin")

    def set_axis(self, axis: str):
        P = self._points(2, "Set axis")
        if P is not None:
            try:
                self._run(orient.axis_through(P[0], P[1], axis), f"Set {axis.upper()} axis")
            except ValueError as exc:
                QMessageBox.warning(self.w, "Set axis", str(exc))

    def ground(self):
        P = self._points(3, "Ground plane")
        if P is None:
            return
        cams = [xform.camera_to_world(c, self.ctx.frame)[:3, 3] for c in self.ctx.project.cameras
                if xform.has_motion(c)]
        try:
            self._run(orient.ground_plane(P, cams or None), "Ground plane")
        except ValueError as exc:
            QMessageBox.warning(self.w, "Ground plane", str(exc))

    def scale(self, distance: float | None = None):
        P = self._points(2, "Set scale")
        if P is None:
            return
        cur = float(np.linalg.norm(P[1] - P[0]))
        if distance is None:
            units = self.ctx.project.units
            distance, ok = QInputDialog.getDouble(self.w, "Set scale", f"Distance between the two points ({units}):",
                                                  cur, 1e-6, 1e9, 4)
            if not ok:
                return
        try:
            self._run(orient.scale_from_distance(P[0], P[1], distance), "Set scale")
        except ValueError as exc:
            QMessageBox.warning(self.w, "Set scale", str(exc))

    def transform_dialog(self):
        d = QDialog(self.w)
        d.setWindowTitle("Transform scene")
        f = QFormLayout(d)

        def trip(default=0.0, lo=-1e9, hi=1e9):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            boxes = []
            for _ in range(3):
                b = QDoubleSpinBox()
                b.setRange(lo, hi)
                b.setDecimals(4)
                b.setValue(default)
                h.addWidget(b)
                boxes.append(b)
            return row, boxes

        r1, tb = trip()
        r2, rb = trip(0.0, -360, 360)
        sc = QDoubleSpinBox()
        sc.setRange(1e-6, 1e6)
        sc.setDecimals(6)
        sc.setValue(1.0)
        r3, pb = trip()
        f.addRow("Move", r1)
        f.addRow("Rotate (deg, XYZ)", r2)
        f.addRow("Uniform scale", sc)
        f.addRow("About point", r3)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if not d.exec():
            return
        R = xform.euler_to_matrix([b.value() for b in rb], "XYZ")
        S = orient.about(orient.similarity(sc.value(), R), [b.value() for b in pb])
        S[:3, 3] += [b.value() for b in tb]
        self._run(S, "Transform scene")

    def cycle_manipulator(self):
        tool = getattr(self.ctx, "tool3d", None)
        if isinstance(tool, SceneManipulator):
            i = MODES.index(tool.mode) + 1
            self.ctx.tool3d = SceneManipulator(self.ctx, MODES[i]) if i < len(MODES) else None
        else:
            self.ctx.tool3d = SceneManipulator(self.ctx, "move")
        t = self.ctx.tool3d
        self.w.statusBar().showMessage(t.label if t is not None else "Scene manipulator off", 3000)
        self.ctx.changed.emit()


def install(window):
    ctx = get_context(window)
    o = Orient(window)
    reg = window.reg
    m = window.scene_menu
    em = window.edit_menu         # 3D Orientation: Edit > Move / Align
    em.addSeparator()
    em.addAction(reg.add("view3d.set_origin", "Move 1 Point to Origin", o.set_origin,
                        "Move the scene so the selected point (or their centre) is the origin"))
    ax = em.addMenu("Align 2 Points to")
    for a in ("x", "y", "z", "-x", "-y", "-z"):
        ax.addAction(reg.add(f"view3d.set_axis_{a.replace('-', 'neg')}", f"{a.upper()} Axis",
                             lambda a=a: o.set_axis(a)))
    em.addAction(reg.add("view3d.ground", "Align 3 Points to XZ Plane", o.ground,
                        "Make the best plane through 3+ selected points the ground (y = 0)"))
    em.addAction(reg.add("view3d.scale", "Set Scale From Distance...", o.scale,
                        "Scale the scene so two selected points are a known distance apart"))
    em.addAction(reg.add("view3d.transform", "Transform Scene...", o.transform_dialog))
    m.addAction(reg.add("view3d.manipulator", "Scene manipulator", o.cycle_manipulator,
                        "Move, rotate or scale the whole scene in a 3D view (cycles)"))
    sm = m.addMenu("Scene manipulator tool")
    scene_acts = {}
    for mode, label, key in (("move", "Move Scene", "W"), ("rotate", "Rotate Scene", "E"),
                             ("scale", "Scale Scene", "R")):
        a = reg.add(f"view3d.scene_{mode}", label,
                    lambda mode=mode: ctx.set_scene_tool(None if ctx.scene_tool_mode() == mode else mode),
                    f"{label} with the handles in a 3D view ({key} over a 3D view in 3D Orientation; Q: off)")
        a.setCheckable(True)
        scene_acts[mode] = a
        sm.addAction(a)

    def sync_scene_acts():
        cur = ctx.scene_tool_mode()
        for mode, a in scene_acts.items():
            a.setChecked(cur == mode)

    ctx.changed.connect(sync_scene_acts)
    window.view3d_orient = o
    mm = m.addMenu("Model tool")
    for mode, label, key in (("select", "Select", "Q"), ("move", "Move", "W"), ("rotate", "Rotate", "E"),
                             ("scale", "Scale", "R")):
        mm.addAction(reg.add(f"model.{mode}", f"{label} Model", lambda mode=mode: ctx.set_mesh_tool(mode),
                             f"{label} models in a 3D view ({key} with the mouse over the view)"))
    def dup_models():
        n = ctx.duplicate_meshes()
        window.statusBar().showMessage(
            f"Duplicated {n} 3D model(s)" if n else "Duplicate Model: select 3D models first.", 5000)

    def show_hidden():
        n = ctx.show_hidden_meshes()
        window.statusBar().showMessage(
            f"Showed {n} hidden 3D model(s)" if n else "Show Hidden Models: all 3D models are visible.", 5000)

    mm.addAction(reg.add("model.duplicate", "Duplicate Model", dup_models,
                         "Copy the selected models (Ctrl+D over a 3D view)"))
    mm.addAction(reg.add("model.show_hidden", "Show Hidden Models", show_hidden,
                         "Shift+H over a 3D view"))
    reg.add("view3d.select_all", "Select All", ctx.select_all,
            "Select all visible points, 3D models, geo and constraints allowed in 3D view", default="Ctrl+A")
    reg.add("view3d.deselect_all", "Deselect All", ctx.deselect_all,
            "Clear selection in 3D view", default="Ctrl+Shift+A")
    reg.add("view3d.invert_selection", "Invert Selection", ctx.invert_selection,
            "Invert selection in 3D view", default="Ctrl+I")
    window.browser.selection_changed.connect(ctx.browser_selected)

    def section(menu, widget):
        sub = menu.addMenu("Orient scene")
        for aid in ("view3d.set_origin", "view3d.ground", "view3d.scale", "view3d.transform",
                    "view3d.manipulator"):
            sub.addAction(reg[aid])
        sub.addMenu(ax)

    ctx.menu_sections.append(section)
    return o
