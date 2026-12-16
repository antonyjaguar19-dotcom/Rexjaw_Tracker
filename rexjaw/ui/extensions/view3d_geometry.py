"""Geometry panel and actions: primitives, file import, meshes from points, snapping.

Panel "Geometry": the scene's meshes (click to select, double-click to rename),
an Add menu button (plane, cube, cylinder, sphere, file, from selected points),
Remove, and the selected mesh's display, colour, transform, attachment and
primitive sizes. Every edit is one undo step through the Session.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QInputDialog, QLabel, QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPushButton, QToolButton, QVBoxLayout, QWidget)

from rexjaw.core.geometry import build, snap
from rexjaw.core.geometry.loader import FILE_TYPES, load_file
from rexjaw.core.geometry.mesh import INT_PARAMS, PRIMITIVE_PARAMS, PRIMITIVES
from rexjaw.ui.view3d.context import get_context

log = logging.getLogger("rexjaw.view3d")

UNIT_CM = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54, "ft": 30.48}
FILE_UNITS = ("cm", "mm", "m", "in", "ft")
_FILTER = ("Geometry and scans (*.obj *.abc *.fbx *.ply *.xyz *.pts);;OBJ (*.obj);;Alembic (*.abc);;FBX (*.fbx);;"
           "PLY scan (*.ply);;XYZ / PTS point cloud (*.xyz *.pts)")


class GeometryPanel(QWidget):
    def __init__(self, window):
        super().__init__()
        self.w = window
        self.ctx = get_context(window)
        self._building = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._list_selected)
        self.list.itemChanged.connect(self._renamed)
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.add_btn = QToolButton()
        self.add_btn.setText("Add")
        self.add_btn.setPopupMode(QToolButton.InstantPopup)
        self.add_menu = QMenu(self)
        self.add_btn.setMenu(self.add_menu)
        rm = QPushButton("Remove")
        rm.clicked.connect(self.remove_selected)
        row.addWidget(self.add_btn)
        self.add_btn.hide()     # the panel's own Add menu (rexjaw.ui.pane_menus) has the same entries
        row.addWidget(rm)
        row.addStretch(1)
        lay.addLayout(row)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 4, 0, 0)
        lay.addWidget(self.form_host)
        self._dirty = False
        self.ctx.changed.connect(self._changed)
        window.session.subscribe(self.refresh)
        self.refresh()

    def _changed(self) -> None:
        """View changes (hovers, selection, lineup drag previews) rebuild the panel
        only while it is on screen; a hidden panel catches up when it is shown.
        It used to rebuild its whole form on every one of them, shown or not."""
        if self.isVisible():
            self.refresh()
        else:
            self._dirty = True

    def showEvent(self, e) -> None:
        if self._dirty:
            self._dirty = False
            self.refresh()
        super().showEvent(e)

    # --------------------------------------------------------------- list

    def refresh(self) -> None:
        if self._building:
            return
        self._building = True
        p = self.ctx.project
        self.list.blockSignals(True)
        self.list.clear()
        for m in p.meshes:
            it = QListWidgetItem(m.name)
            it.setData(Qt.UserRole, m.id)
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            it.setForeground(QColor(m.color))
            it.setToolTip(m.source)
            self.list.addItem(it)
            if m.id in self.ctx.mesh_selection:
                it.setSelected(True)
        self.list.blockSignals(False)
        self._build_form()
        self._building = False

    def _list_selected(self) -> None:
        ids = [it.data(Qt.UserRole) for it in self.list.selectedItems()]
        self.ctx.select_meshes(ids)

    def _renamed(self, it) -> None:
        mid = it.data(Qt.UserRole)
        name = it.text().strip()
        m = self.ctx.project.try_find(mid)
        if m is not None and name and name != m.name:
            self.ctx.session.set_attr(mid, "name", name)

    def remove_selected(self) -> None:
        ids = list(self.ctx.mesh_selection)
        if ids:
            self.ctx.mesh_selection = []
            self.ctx.session.remove(ids)

    # --------------------------------------------------------------- form

    def _build_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        sel = self.ctx.selected_meshes()
        if len(sel) != 1:
            self.form.addRow(QLabel("Select one mesh to edit it." if self.ctx.project.meshes
                                    else "Add a primitive or import a mesh."))
            return
        m = sel[0]
        s = self.ctx.session
        show = QWidget()
        row = QHBoxLayout(show)
        row.setContentsMargins(0, 0, 0, 0)
        for attr, text in (("visible", "Model"), ("show_lines", "Lines"), ("show_polygons", "Polygons")):
            box = QCheckBox(text)
            box.setChecked(bool(getattr(m, attr)))
            box.toggled.connect(lambda on, a=attr: s.set_attr(m.id, a, bool(on)))
            row.addWidget(box)
        row.addStretch(1)
        self.form.addRow("Show", show)
        col = QPushButton(m.color)
        col.setStyleSheet(f"background: {m.color}; color: #0e0f0e;")

        def pick_color():
            c = QColorDialog.getColor(QColor(m.color), self, "Mesh colour")
            if c.isValid():
                s.set_attr(m.id, "color", c.name())
        col.clicked.connect(pick_color)
        self.form.addRow("Colour", col)
        for attr, label, dec in (("translate", "Translate", 3), ("rotate", "Rotate", 3), ("scale", "Scale", 4)):
            self.form.addRow(label, self._vec3(m, attr, dec))
        grp = QComboBox()
        grp.addItem("(world)", "")
        for g in self.ctx.project.groups:
            if g.kind == "object":
                grp.addItem(g.name, g.id)
        grp.setCurrentIndex(max(0, grp.findData(m.group_id)))
        grp.activated.connect(lambda _i: s.set_attr(m.id, "group_id", grp.currentData() or ""))
        self.form.addRow("Attached to", grp)
        if m.source.startswith("primitive:"):
            kind = m.source.split(":", 1)[1]
            for key, default in PRIMITIVE_PARAMS.get(kind, {}).items():
                b = QDoubleSpinBox()
                b.setRange(1 if key in INT_PARAMS else 1e-6, 1e4 if key in INT_PARAMS else 1e9)
                b.setDecimals(0 if key in INT_PARAMS else 3)
                b.setValue(float(m.params.get(key, default)))
                b.setKeyboardTracking(False)
                b.valueChanged.connect(lambda v, key=key: self._set_param(m.id, key, v))
                self.form.addRow(key.replace("_", " ").capitalize(), b)
        else:
            self.form.addRow("Source", QLabel(Path(m.source).name if not m.source.startswith("points:")
                                              else "built from points"))

    def _vec3(self, m, attr, dec) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        boxes = []
        for i in range(3):
            b = QDoubleSpinBox()
            b.setRange(-1e9, 1e9)
            b.setDecimals(dec)
            b.setButtonSymbols(QDoubleSpinBox.NoButtons)
            b.setMinimumWidth(56)      # three fit the panel
            b.setValue(float(getattr(m, attr)[i]))
            b.setKeyboardTracking(False)
            boxes.append(b)
            h.addWidget(b)
        for i, b in enumerate(boxes):
            b.valueChanged.connect(lambda v, i=i: self._set_part(m.id, attr, i, v))
        return row

    def _set_part(self, mid, attr, i, v) -> None:
        """One number of three; the other two keep the decimals their boxes do not show."""
        now = getattr(self.ctx.project.find(mid), attr)
        self.ctx.session.set_attr(mid, attr, tuple(float(v) if k == i else x for k, x in enumerate(now)))

    def _set_param(self, mid, key, v) -> None:
        m = self.ctx.project.find(mid)
        params = dict(m.params)
        params[key] = float(v)
        self.ctx.session.set_data(mid, "params", params, label=f"Set {key}")


class Geometry:
    def __init__(self, window, panel: GeometryPanel):
        self.w = window
        self.ctx = get_context(window)
        self.panel = panel

    def add_primitive(self, kind: str) -> None:
        cam = self.ctx.camera()
        attrs = {}
        if cam is not None:
            # put it in front of the camera, 10 sizes away, sitting where the camera looks
            v = self.ctx.camera_view(cam)
            fwd = -v.cam2world[:3, 2]
            pts = self.ctx.project
            from rexjaw.core.geometry import xform

            _p, xyz = xform.solved_points_world(pts, self.ctx.frame)
            if len(xyz):
                import numpy as np

                d = float(np.median((xyz - v.center) @ fwd))
                if d > 0:
                    attrs["translate"] = tuple(float(x) for x in v.center + fwd * d)
                    s = float(f"{d * 0.15 / 100.0:.2g}")       # primitives are 100 units: about 1/7 of the depth
                    attrs["scale"] = (s, s, s)
        m = self.ctx.session.add_mesh(f"primitive:{kind}", **attrs)      # 3DE's look: lines over a faint fill
        self.ctx.select_meshes([m.id])
        if self.ctx.tool3d is None:
            self.ctx.set_mesh_tool("move")      # ready to be placed

    def import_file(self, path: str | None = None, unit: str | None = None):
        if not path:
            from rexjaw.ui.start_dirs import start

            path, _ = QFileDialog.getOpenFileName(self.w, "Import geometry", start("objs"), _FILTER)
            if not path:
                return None
        if Path(path).suffix.lower() not in FILE_TYPES:
            QMessageBox.warning(self.w, "Import geometry", "Choose an OBJ, Alembic, FBX, PLY, XYZ or PTS file.")
            return None
        from PySide6.QtWidgets import QApplication

        self.w.statusBar().showMessage(f"Reading {Path(path).name}...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            md = load_file(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self.w, "Import geometry", f"Could not read {Path(path).name}:\n{exc}")
            log.error("Geometry import failed: %s", exc)
            return None
        QApplication.restoreOverrideCursor()
        from rexjaw.core.geometry import heavy

        if heavy.is_heavy(md):
            heavy.warm_in_background(md)
            self.w.statusBar().showMessage(
                f"{Path(path).name}: {len(md.vertices):,} vertices, {len(md.tris):,} triangles. Drawn lighter over "
                f"the plate (Preferences > System > Heavy Model Display); picking uses the whole scan.", 10000)
        if unit is None:
            default = "cm" if Path(path).suffix.lower() == ".fbx" else self.ctx.project.units
            unit, ok = QInputDialog.getItem(self.w, "Import geometry", "File units:", list(FILE_UNITS),
                                            FILE_UNITS.index(default) if default in FILE_UNITS else 0, False)
            if not ok:
                return None
        scale = UNIT_CM.get(unit, 1.0) / UNIT_CM.get(self.ctx.project.units, 1.0)
        params = {} if abs(scale - 1.0) < 1e-12 else {"unit_scale": scale}
        from rexjaw.core.commands import AddNode
        from rexjaw.core.scene import Mesh

        from rexjaw.api import TDE_MODEL_LOOK

        attrs: dict = {**TDE_MODEL_LOOK, "params": params}      # 3DE: lines over a faint fill
        if md.materials:
            import numpy as np

            mat = next((mt for mt in md.materials if mt.map_kd), md.materials[0])
            r, g, b = (int(round(float(np.clip(c, 0.0, 1.0)) * 255)) for c in mat.kd)
            if mat.map_kd and (r, g, b) == (0, 0, 0):
                r, g, b = 255, 255, 255
            attrs["color"] = f"#{r:02x}{g:02x}{b:02x}"
            # the material colours show in 3DE's faint fill; a material that is itself
            # see-through keeps its own alpha. Alpha 1 gives solid faces.
            if len(md.materials) > 1:
                all_trans = all(mt.alpha < 0.999 for mt in md.materials)
                attrs["alpha"] = float(np.clip(mat.alpha, 0.0, 1.0)) if all_trans else TDE_MODEL_LOOK["alpha"]
            else:
                a = float(np.clip(mat.alpha, 0.0, 1.0))
                attrs["alpha"] = a if a < 0.999 else TDE_MODEL_LOOK["alpha"]
            if mat.map_kd:
                attrs["uv_map"] = mat.map_kd
                if md.uv is not None and len(md.uv) == len(md.vertices):
                    attrs["texture_mapping"] = "uv"
        if md.colors is not None and len(md.colors) == len(md.vertices):
            attrs["vertex_colors"] = True
        m = Mesh(source=str(path), name=self.ctx.project.unique_name("mesh", Path(path).stem), **attrs)
        self.ctx.session.batch(f"Import {Path(path).name}", [AddNode(m)])
        log.info("Imported %s: %d vertices, %d triangles", Path(path).name, len(md.vertices), len(md.tris))
        self.ctx.select_meshes([m.id])
        return m

    def import_sequence(self, path: str | None = None, unit: str | None = None):
        """Import OBJ Sequence...: pick one file of a numbered sequence; the
        model shows the file of the current frame (the number in the name)."""
        import re

        if not path:
            from rexjaw.ui.start_dirs import start

            path, _ = QFileDialog.getOpenFileName(self.w, "Import OBJ Sequence", start("objs"), "OBJ (*.obj)")
            if not path:
                return None
        p = Path(path)
        m = re.search(r"(\d+)(?!.*\d)", p.stem)
        if m is None:
            QMessageBox.warning(self.w, "Import OBJ Sequence", "The file name has no frame number.")
            return None
        pattern = str(p.with_name(p.stem[:m.start()] + "#" * len(m.group(1)) + p.stem[m.end():] + p.suffix))
        mesh = self.import_file(path, unit)
        if mesh is None:
            return None
        from rexjaw.core.commands import SetAttr

        self.ctx.session.batch("Import OBJ sequence", [SetAttr(mesh.id, "source", pattern)])
        return mesh

    def from_points(self):
        ids = self.ctx.selected_point_ids()
        if len(ids) < 3:
            QMessageBox.information(self.w, "Mesh from points", "Select three or more solved points first.")
            return None
        p = self.ctx.project
        gid = build.common_group(p, ids)
        from rexjaw.core.commands import AddNode
        from rexjaw.core.scene import Mesh

        m = Mesh(source=build.source_for(ids), name=p.unique_name("mesh", "Points mesh"),
                 group_id=gid, color="#8fd18f")
        self.ctx.session.batch("Mesh from points", [AddNode(m)])
        self.ctx.select_meshes([m.id])
        return m

    def snap(self, mode: str) -> None:
        ids = self.ctx.selected_point_ids()
        meshes = self.ctx.selected_meshes()
        if not ids or len(meshes) != 1:
            QMessageBox.information(self.w, "Snap to mesh", "Select points (Object Browser or 3D view) and one mesh.")
            return
        if getattr(meshes[0], "reference_only", False):
            QMessageBox.information(self.w, "Snap to mesh", f"{meshes[0].name} is reference only: points are "
                                    "not snapped to it (Attribute Editor > 3D Model > Is Reference Only).")
            return
        cam = self.ctx.camera()
        w, h = self.ctx.plate_size(cam)
        try:
            cmds, missed = snap.snap_commands(self.ctx.project, ids, meshes[0], self.ctx.frame, mode, cam, w, h)
        except ValueError as exc:
            QMessageBox.warning(self.w, "Snap to mesh", str(exc))
            return
        if cmds:
            self.ctx.session.batch("Snap points to mesh", cmds)
        if missed:
            self.w.statusBar().showMessage(f"{len(missed)} point(s) not snapped (no track this frame or no hit)", 5000)


def install(window):
    ctx = get_context(window)
    panel = GeometryPanel(window)
    geo = Geometry(window, panel)
    window.add_dock(panel, "Geometry", "dock.view3d_geometry", Qt.RightDockWidgetArea, layouts=())   # 3DE's Lineup shows no extra panel: Windows > Panels
    reg = window.reg
    m = window.scene_menu.addMenu("Geometry")
    for kind in PRIMITIVES:
        a = reg.add(f"view3d.add_{kind}", kind.capitalize(), lambda k=kind: geo.add_primitive(k),
                    f"Add a {kind} primitive")
        m.addAction(a)
        panel.add_menu.addAction(a)
    m.addSeparator()
    panel.add_menu.addSeparator()
    imp = reg.add("view3d.import_geometry", "Geometry (OBJ, Alembic, FBX, PLY, Points)...", geo.import_file)
    window.import_menu.addAction(imp)
    panel.add_menu.addAction(imp)
    reg.add("view3d.import_obj_sequence", "OBJ Sequence...", geo.import_sequence,
            "An animated model: one OBJ file per frame (frame number in the file name)")
    fp = reg.add("view3d.mesh_from_points", "Mesh from selected points", geo.from_points,
                 "Build a rough mesh through the selected 3D points")
    m.addAction(fp)
    panel.add_menu.addAction(fp)
    m.addSeparator()
    sc = reg.add("view3d.snap_closest", "Snap points to mesh surface", lambda: geo.snap("closest"))
    sr = reg.add("view3d.snap_ray", "Snap points to mesh along camera ray", lambda: geo.snap("ray"),
                 "Keep each point on its track in this frame, at the depth where the ray meets the mesh")
    m.addAction(sc)
    m.addAction(sr)
    window.view3d_geometry = geo

    def section(menu, widget):
        sub = menu.addMenu("Geometry")
        for a in panel.add_menu.actions():
            sub.addAction(a)
        sub.addSeparator()
        sub.addAction(sc)
        sub.addAction(sr)

    ctx.menu_sections.append(section)
    return geo
