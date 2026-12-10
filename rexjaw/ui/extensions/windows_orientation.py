"""3DE's 3D Orientation window (F6): the 3D view's own menus, button
columns and display options, entry for entry as 3DEqualizer4 has them.

Header: the window's name (the control sets), Edit, 3D Models, Geo,
Constraints, View, Options and Config. The orange entries are the ones 3DE
runs as bundled Python scripts; RexJaw does them in its own code, and an entry
RexJaw cannot do yet stays in its place, greyed out ("Not in RexJaw yet").

What the 3D views draw while this window is shown (points, cameras, paths,
3D models of all or the current point group) comes from ``o`` through
``View3DContext.display_filter`` (scene_draw.build_scene reads it). RexJaw's own
orientation tools (Set Scale From Distance, Transform Scene, the model tool)
stay at the bottom of the Edit and 3D Models menus, under a separator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox

from rexjaw.core.commands import SetAttr
from rexjaw.core.geometry import model_tools as MT
from rexjaw.core.geometry import orient, xform
from rexjaw.core.solve import transforms as T
from rexjaw.ui.control_window import ControlWindow

ENV = "Orientation"
VIEW_KINDS = ("perspective", "top", "front", "side", "camera")
PLANES = (("xy", "XY Plane"), ("xz", "XZ Plane"), ("yz", "YZ Plane"))
MANIP = (("none", "None"), ("translate", "Translate"), ("rotate", "Rotate"), ("scale", "Scale"))
_TOOL = {"translate": "move", "rotate": "rotate", "scale": "scale"}


@dataclass
class OrientationOptions:
    """The 3D Orientation window's toggles (View and Options menus, buttons)."""

    grid: bool = True
    all_cameras: bool = False          # View > Show All Cameras
    cameras: str = "all"               # Show Cameras: current | ref | seq | all
    camera_paths: str = "all"          # Show Camera Paths: none | current | all
    imageplanes: str = "none"
    pgroups: str = "all"
    pg_paths: str = "all"              # Show Point Groups Paths
    points: str = "all"                # Show Points: none | current | all
    names: bool = False                # Show Point Names
    mocap: str = "none"
    models: str = "all"                # Show 3D Models
    geo: str = "all"
    constraints: bool = False
    center_view: str = "none"          # Center View: none | selected | parent
    manip: str = "none"                # 3D Manipulator: none | translate | rotate | scale
    manip_size: float = 1.0
    local: bool = False


class OrientationWindow(ControlWindow):
    """State, actions and menus of the 3D Orientation window."""

    title = "3D Orientation"
    kinds = VIEW_KINDS

    def __init__(self, window, mt):
        super().__init__(window, OrientationOptions())
        self.mt = mt
        self.ctx = getattr(window, "view3d", None)
        self.tools = getattr(window, "view3d_orient", None)
        self._register()
        self._menus = None
        mt.windows[ENV] = self
        if self.ctx is not None:
            prev = getattr(self.ctx, "display_filter", None)
            self.ctx.display_filter = lambda: self._filter() or (prev() if prev is not None else None)
            self.ctx.changed.connect(self._from_context)
        window.playback.frame_changed.connect(self._keep_centered)

    # ------------------------------------------------------------- context

    @property
    def project(self):
        return self.w.session.project

    def _changed(self) -> None:
        if self.ctx is not None:
            self.ctx.changed.emit()

    def message(self, text: str, ms: int = 6000) -> None:
        self.w.statusBar().showMessage(text, ms)

    def _filter(self):
        if getattr(self.w, "environment", "") != ENV:
            return None
        return self.o, self.mt.ctl.target_group(), getattr(self.mt.ctl.camera(), "id", None)

    def _from_context(self) -> None:
        """The manipulator buttons show the tool that is really on."""
        if self.ctx is None:
            return
        mode = self.ctx.scene_tool_mode()
        tool = getattr(self.ctx, "tool3d", None)
        if mode is None and tool is not None and getattr(tool, "mode", None) in ("move", "rotate", "scale"):
            mode = tool.mode
        want = next((k for k, v in _TOOL.items() if v == mode), "none")
        if want != self.o.manip:
            self.o.manip = want
            self._sync_checks()

    def _views(self) -> list:
        views = getattr(self.ctx, "views", None)
        return views.targets() if views is not None else []

    def _pane(self):
        area = self.w.view_area
        p = area.active_pane()
        if p.kind in VIEW_KINDS:
            return p
        return next((q for q in area.panes if q.kind in VIEW_KINDS), p)

    def _world_points(self, n: int, what: str):
        P = self.tools._points(n, what) if self.tools is not None else None
        return P

    def _cams(self):
        f = self.ctx.frame if self.ctx is not None else 0
        return [xform.camera_to_world(c, f)[:3, 3] for c in self.project.cameras if xform.has_motion(c)] or None

    # ------------------------------------------------------------- actions

    def _register(self) -> None:
        s = dict(script=True)
        # Edit
        self._add("or.reset_transforms", "Reset Transformations", self.reset_transforms)
        for k, text in PLANES:
            self._add(f"or.move1.{k}", text, lambda k=k: self.move_onto_plane(k))
            self._add(f"or.align3.{k}", text, lambda k=k: self.align_plane(k, 3))
            self._add(f"or.alignm.{k}", text, lambda k=k: self.align_plane(k, 3), **s)
        for k, text in MANIP:
            act = self._add(f"or.manip.{k}", text, lambda k=k: self.set_manip(k), checkable=True)
            act.setChecked(self.o.manip == k)
        self._add("or.manip_bigger", "Increase", lambda: self.manip_size(1.25))
        self._add("or.manip_smaller", "Decrease", lambda: self.manip_size(0.8))
        self._add("or.manip_reset", "Reset", lambda: self.manip_size(0.0))
        self._add("or.bake_scene", "Bake Scene", **s)
        self._add("or.to_surveyed", "Convert To Surveyed", self.convert_to_surveyed, **s)
        self._add("or.copy_mocap", "Copy Mocap Animation Data...", **s)
        self._add("or.distance", "Display Distance", self.display_distance, **s)
        self._add("or.dup_survey", "Duplicate Survey Points", self.duplicate_survey, **s)
        self._add("or.mocap_motion", "Extract Overall Motion of Mocap PGroup", **s)
        self._add("or.transform_survey", "Transform Survey Points...", **s)
        # 3D Models
        self._add("or.cone", "Cone")
        self._add("or.skinning", "Advanced Skinning...")
        self._add("or.blocking", "Blocking Objects...")
        self._add("or.delete_models", "Delete...", self.delete_models)
        self._add("or.snap_to_point", "Snap To Point", self.snap_to_point)
        self._add("or.align_global", "Align To Global Space", self.align_global)
        self._add("or.setup_uv", "Setup UV Coordinates...")
        self._add("or.lambertizer", "Lambertizer...")
        self._add("or.refine", "Refine Polygons...")
        self._add("or.uv_map", "Generate UV Texture Map...")
        for aid, text in (("or.align_model_model", "Align 3D Model to 3D Model..."),
                          ("or.align_model_points", "Align Model to Points"),
                          ("or.attach_pair", "Attach 3D Model to Point Pair"),
                          ("or.decimate", "Decimate 3D Model..."), ("or.merge_models", "Merge 3D Models"),
                          ("or.pivot_origin", "Move 3D Model Pivot to Origin"),
                          ("or.pivot_point", "Move 3D Model Pivot to Point"), ("or.subdivide", "Subdivide Point Mesh")):
            self._add(aid, text, **s)
        self._add("or.export_obj", "Export 3D Models as OBJ...", self.export_obj, **s)
        self._add("or.reload_models", "Reload 3D Models...", self.reload_models, **s)
        # Geo
        for aid, text in (("or.geo_strip", "Line Strip"), ("or.geo_loop", "Line Loop"), ("or.geo_locators", "Locators"),
                          ("or.geo_delete", "Delete..."), ("or.geo_select_all", "Select All")):
            self._add(aid, text)
        for aid, text in (("or.geo_to_model", "Convert To 3D Model..."), ("or.geo_export", "Export OBJ..."),
                          ("or.geo_attrs", "Geo Line Attributes..."), ("or.geo_down", "Scale Down Locators..."),
                          ("or.geo_up", "Scale Up Locators..."), ("or.geo_cross", "Cross Locators...")):
            self._add(aid, text, **s)
        # Constraints
        self._add("or.constr_delete", "Delete...", self.delete_constraints)
        self._add("or.constr_select_all", "Select All", self.select_constraints)
        self._add("or.constr_distance", "Create Distance Constraint...", lambda: self.create_constraint("distance"))
        self._add("or.constr_plane", "Create Plane Constraint...", lambda: self.create_constraint("plane"))
        self._add("or.plane_add", "Add Points to Plane Constraint", lambda: self.plane_points(True), **s)
        self._add("or.plane_align", "Align Plane Constraint to Selected Points", **s)
        self._add("or.constr_attrs", "Constraint Attributes...", **s)
        self._add("or.plane_remove", "Remove Points from Plane Constraint", lambda: self.plane_points(False), **s)
        self._add("or.select_linked", "Select Linked Points", self.select_linked, **s)
        # View
        self._add("or.reset_view", "Reset View", self.reset_view)
        self._add("or.center_origin", "Center On Origin", self.center_origin)
        self._add("or.center_selected", "Center On Selected Objects", self.center_selected)
        self._choice("or.center_view.", "center_view", (("none", "None"),
                                                        ("selected", "Keep Centered On Selected Objects"),
                                                        ("parent", "Parent To Current Object Point Group", False)),
                     self._keep_centered)
        for k, text in (("camera", "Look Through Current Camera"), ("front", "Front View"), ("side", "Side View"),
                        ("top", "Top View"), ("perspective", "Perspective View")):
            self._add(f"or.view.{k}", text, lambda k=k: self.set_view(k))
        self._toggle("or.show_grid", "Show Grid", "grid")
        self._toggle("or.all_cameras", "Show All Cameras", "all_cameras")
        self._choice("or.cameras.", "cameras", (("current", "Current Camera Only"), ("ref", "Reference Cameras Only"),
                                                ("seq", "Sequence Cameras Only"), ("all", "All Cameras")))
        three = (("none", "None"), ("current", "Current Camera Only"), ("all", "All"))
        self._choice("or.cpaths.", "camera_paths", three)
        self._choice("or.iplanes.", "imageplanes", [(k, t, False) for k, t in three])
        groups = (("none", "None"), ("current", "Current Point Group Only"), ("all", "All"))
        self._choice("or.pgroups.", "pgroups", groups)
        self._choice("or.pgpaths.", "pg_paths", groups)
        self._choice("or.points.", "points", groups)
        self._toggle("or.names", "Show Point Names", "names")
        self._choice("or.mocap.", "mocap", [(k, t, False) for k, t in (("none", "None"),
                                                                        ("selected", "Selected Points Only"),
                                                                        ("all", "All"))])
        self._choice("or.models.", "models", groups)
        self._choice("or.geo.", "geo", [(k, t, False) for k, t in groups])
        self._toggle("or.constraints", "Show Constraints", "constraints")
        self._add("or.remove_rshutter", "Remove Rolling Shutter", checkable=True)
        # Options
        self._add("or.allow_geo", "Allow Selection of Geo Objects", checkable=True)
        self._add("or.allow_constr", "Allow Selection of Constraints", checkable=True)
        # buttons
        self._add("or.remove_poly", "Remove Poly", checkable=True)
        self._add("or.local", "Local", checkable=True)

    # --------------------------------------------------------------- menus

    def _build(self) -> None:
        P = self._proxy
        edit = self._menu("Edit", [
            "or.reset_transforms", None,
            ("Move 1 Point To", [P("Origin", "view3d.set_origin")] + [f"or.move1.{k}" for k, _t in PLANES]),
            ("Align 2 Points To", [P(f"{a} Axis", f"view3d.set_axis_{a.lower()}") for a in "XYZ"]),
            ("Align 3 Points To", [f"or.align3.{k}" for k, _t in PLANES]), None,
            ("3D Manipulator", [f"or.manip.{k}" for k, _t in MANIP]),
            ("Manipulator Size", ["or.manip_bigger", "or.manip_smaller", "or.manip_reset"]), None,
            "or.bake_scene", "or.to_surveyed", "or.copy_mocap", "or.distance", "or.dup_survey", "or.mocap_motion",
            "lu.objectpg_z", "mt.push_points", "or.transform_survey",
            ("Align Multiple Points", [f"or.alignm.{k}" for k, _t in PLANES], True), None,
            "view3d.scale", "view3d.transform",
            ("Align 2 Points To Negative Axis", ["view3d.set_axis_negx", "view3d.set_axis_negy",
                                                 "view3d.set_axis_negz"])])
        plane = P("Plane", "view3d.add_plane")
        lidar = P("Import Raw LIDAR Scan...", "view3d.import_geometry")
        for a in (plane, lidar):
            if a is not None:
                a.setProperty("orange", True)
        models = self._menu("3D Models", [
            ("Create", [P("Import Obj File...", "view3d.import_geometry"), "view3d.add_cube", "or.cone",
                        "view3d.add_cylinder", "view3d.add_sphere", lidar, plane]),
            ("Mesh From Points", [P("Legacy...", "view3d.mesh_from_points"), "or.skinning", "or.blocking"]),
            "or.delete_models", P("Duplicate", "model.duplicate"), "or.snap_to_point", "or.align_global",
            "or.setup_uv", "or.lambertizer", "or.refine", "or.uv_map", None,
            "or.align_model_model", "or.align_model_points", "or.attach_pair", "or.decimate", "or.export_obj",
            "or.merge_models", "or.pivot_origin", "or.pivot_point", "or.reload_models", "or.subdivide",
            "lu.toggle_survey", None,
            ("Model Tool", ["model.select", "model.move", "model.rotate", "model.scale", "model.show_hidden"]),
            ("Snap Points", ["view3d.snap_closest", "view3d.snap_ray"])])
        geo = self._menu("Geo", [
            ("Create", ["or.geo_strip", "or.geo_loop", "or.geo_locators", "or.geo_cross"]),
            "or.geo_delete", "or.geo_select_all", None,
            "or.geo_to_model", "or.geo_export", "or.geo_attrs", "or.geo_down", "or.geo_up"])
        constraints = self._menu("Constraints", [
            "or.constr_delete", "or.constr_select_all",
            ("Create", ["or.constr_distance", "or.constr_plane"]), None,
            "or.plane_add", "or.plane_align", "or.constr_attrs", "or.plane_remove", "or.select_linked"])
        view = self._menu("View", [
            "or.reset_view", "or.center_origin", "or.center_selected",
            ("Center View", ["or.center_view.none", "or.center_view.selected", "or.center_view.parent"]),
            "or.view.camera", "or.view.front", "or.view.side", "or.view.top", None,
            "or.show_grid", "or.all_cameras",
            ("Show Cameras", ["or.cameras.current", "or.cameras.ref", "or.cameras.seq", "or.cameras.all"]),
            ("Show Camera Paths", ["or.cpaths.none", "or.cpaths.current", "or.cpaths.all"]),
            ("Show Imageplanes", ["or.iplanes.none", "or.iplanes.current", "or.iplanes.all"]),
            ("Footage", [P("Undistort", "view.lens_undistort"), "or.remove_rshutter"]),
            ("Show Point Groups", ["or.pgroups.none", "or.pgroups.current", "or.pgroups.all"]),
            ("Show Point Groups Paths", ["or.pgpaths.none", "or.pgpaths.current", "or.pgpaths.all"]),
            ("Show Points", ["or.points.none", "or.points.current", "or.points.all"]),
            "or.names",
            ("Show Mocap Point Trajectories", ["or.mocap.none", "or.mocap.selected", "or.mocap.all"]),
            ("Show 3D Models", ["or.models.none", "or.models.current", "or.models.all"]),
            ("Show Geo", ["or.geo.none", "or.geo.current", "or.geo.all"]),
            "or.constraints", None,
            "mt.hide_selected", "mt.unhide_all", "mt.unhide_selected"])
        options = self._menu("Options", [
            P("Allow Selection of Points", "view3d.select_tracks"),
            P("Allow Selection of 3D Models", "view3d.select_geo"), "or.allow_geo", "or.allow_constr"])
        self._menus = (edit, models, geo, constraints, view, options)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  3D Models  Geo  Constraints  View  Options  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "config_menu", None)
        return list(self._menus) + ([cfg] if cfg else [])

    # ----------------------------------------------------------- functions

    def _run(self, S, label: str) -> None:
        if self.tools is not None:
            self.tools._run(S, label)

    def move_onto_plane(self, plane: str) -> None:
        P = self._world_points(1, "Move 1 Point To")
        if P is not None:
            self._run(orient.onto_plane(P[0], plane), f"Move point to {plane.upper()} plane")

    def align_plane(self, plane: str, n: int = 3) -> None:
        P = self._world_points(n, "Align Points To Plane")
        if P is None:
            return
        try:
            self._run(orient.align_plane(P, plane, self._cams()), f"Align points to {plane.upper()} plane")
        except ValueError as exc:
            QMessageBox.warning(self.w, "Align Points To Plane", str(exc))

    def set_manip(self, mode: str) -> None:
        if self.o.manip == mode and mode != "none":       # the button that is on: off again
            mode = "none"
        self.o.manip = mode
        if self.ctx is not None:
            tool = _TOOL.get(mode)
            if tool is not None and self.ctx.selected_meshes():
                self.ctx.set_mesh_tool(tool)               # selected 3D models: move them
            else:
                self.ctx.set_scene_tool(tool)              # else the whole scene (point group orientation)
        self._sync_checks()

    def manip_size(self, factor: float) -> None:
        self.o.manip_size = 1.0 if factor == 0.0 else float(np.clip(self.o.manip_size * factor, 0.1, 10.0))
        if self.ctx is not None:
            self.ctx.manip_size = self.o.manip_size
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None and hasattr(tool, "size"):
                tool.size = self.o.manip_size
            self.ctx.changed.emit()

    def _selected_points(self):
        p = self.project
        return [q for q in (p.try_find(i) for i in self.ctx.selected_point_ids()) if q is not None] \
            if self.ctx is not None else []

    def convert_to_surveyed(self) -> None:
        pts = [q for q in self._selected_points() if getattr(q, "solved", False)]
        if not pts:
            self.message("Convert To Surveyed: select calculated points first.")
            return
        cmds = []
        for q in pts:
            cmds += [SetAttr(q.id, "survey_pos", tuple(float(v) for v in q.pos)), SetAttr(q.id, "survey", "exact")]
        self.w.session.batch("Convert to surveyed", cmds)
        self.message(f"{len(pts)} point(s) are exact survey points at their calculated positions")

    def display_distance(self) -> float | None:
        P = self._world_points(2, "Display Distance")
        if P is None:
            return None
        d = float(np.linalg.norm(P[1] - P[0]))
        QMessageBox.information(self.w, "Display Distance",
                                f"Distance between the two points: {d:.4f} {self.project.units}")
        return d

    def _selected_meshes(self):
        return list(self.ctx.selected_meshes()) if self.ctx is not None else []

    def delete_models(self, ask: bool = True) -> None:
        ms = self._selected_meshes()
        if not ms:
            self.message("Delete 3D Models: select 3D models first.")
            return
        if ask and QMessageBox.question(self.w, "Delete 3D Models",
                                        f"Delete {len(ms)} 3D model(s)?") != QMessageBox.Yes:
            return
        self.ctx.mesh_selection = []
        self.w.session.remove([m.id for m in ms])

    def snap_to_point(self) -> None:
        ms = self._selected_meshes()
        P = self._world_points(1, "Snap To Point")
        if P is None or not ms:
            if not ms:
                self.message("Snap To Point: select a 3D model and a point.")
            return
        cmds = []
        for m in ms:
            X = P[0]
            g = self.project.try_find(m.group_id) if m.group_id else None
            if g is not None:
                X = xform.apply(np.linalg.inv(T.group_to_world(self.project, g, float(self.ctx.frame))),
                                X.reshape(1, 3))[0]
            cmds.append(SetAttr(m.id, "translate", tuple(float(v) for v in X)))
        self.w.session.batch("Snap 3D model to point", cmds)

    def align_global(self) -> None:
        ms = self._selected_meshes()
        if not ms:
            self.message("Align To Global Space: select 3D models first.")
            return
        self.w.session.batch("Align 3D model to global space", [SetAttr(m.id, "rotate", (0.0, 0.0, 0.0)) for m in ms])

    def reload_models(self) -> None:
        if self.ctx is not None:
            self.ctx._mesh_cache.clear()
            self.ctx.changed.emit()
            self.message(f"Reloaded {len(self.project.meshes)} 3D model(s)")

    def reset_transforms(self) -> None:
        ms = self._selected_meshes()
        if not ms:
            self.message("Reset Transformations: select 3D models first.")
            return
        cmds = MT.reset_transform_cmds(ms)
        if cmds:
            self.w.session.batch("Reset 3D model transformations", cmds)

    def export_obj(self, path: str | None = None) -> int:
        """Export 3D Models as OBJ...: the selected models (or all) in world space."""
        ms = self._selected_meshes() or list(self.project.meshes)
        if not ms:
            self.message("Export 3D Models as OBJ: there are no 3D models.")
            return 0
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self.w, "Export 3D Models as OBJ", "models.obj", "OBJ (*.obj)")
            if not path:
                return 0
        n = MT.export_obj(self.project, ms, path, float(self.ctx.frame) if self.ctx is not None else 0.0)
        self.message(f"Exported {n} 3D model(s) to {path}")
        return n

    def duplicate_survey(self) -> None:
        cmds, new = MT.duplicate_survey_points(self.project, [q.id for q in self._selected_points()])
        if not cmds:
            self.message("Duplicate Survey Points: select surveyed points first.")
            return
        self.w.session.batch("Duplicate survey points", cmds)
        self.w.browser.select([q.id for q in new])

    def _selected_constraints(self):
        sel = set(self.w.browser.selected_ids())
        return [c for c in self.project.constraints if c.id in sel]

    def plane_points(self, add: bool) -> None:
        planes = [c for c in self._selected_constraints() if c.kind == "plane"]
        pts = [q.id for q in self._selected_points()]
        if len(planes) != 1 or not pts:
            self.message("Select one plane constraint and the points in the Object Browser.")
            return
        cmds = MT.plane_points_cmds(planes[0], pts, add)
        if cmds:
            self.w.session.batch("Plane constraint points", cmds)

    def select_linked(self) -> None:
        cons = self._selected_constraints() or list(self.project.constraints)
        ids = MT.linked_points(cons)
        if ids:
            self.w.browser.select(ids)

    def _constraint_ids(self) -> list[str]:
        return [c.id for c in getattr(self.project, "constraints", [])]

    def delete_constraints(self, ask: bool = True) -> None:
        sel = set(self.w.browser.selected_ids()) if hasattr(self.w.browser, "selected_ids") else set()
        ids = [i for i in self._constraint_ids() if i in sel] or []
        if not ids:
            self.message("Delete Constraints: select constraints in the Object Browser first.")
            return
        if ask and QMessageBox.question(self.w, "Delete Constraints", f"Delete {len(ids)} constraint(s)?") != \
                QMessageBox.Yes:
            return
        self.w.session.remove(ids)

    def select_constraints(self) -> None:
        ids = self._constraint_ids()
        if ids:
            self.w.browser.select(ids)

    def create_constraint(self, kind: str) -> None:
        act = self.reg.actions.get("solve.add_constraint")
        before = set(self._constraint_ids())
        if act is not None:
            act.trigger()
        new = [c for c in self.project.constraints if c.id not in before]
        for c in new:
            if c.kind != kind:
                self.w.session.batch("Constraint type", [SetAttr(c.id, "kind", kind)])

    # ---------------------------------------------------------------- view

    def set_view(self, kind: str) -> None:
        p = self._pane()
        self.w.view_area.set_pane_type(p.index, kind)

    def reset_view(self) -> None:
        for v in self._views():
            v.vc.target, v.vc.distance, v.vc.yaw, v.vc.pitch = np.zeros(3), 1000.0, 35.0, -25.0
            v.frame_all()

    def center_origin(self) -> None:
        for v in self._views():
            v.vc.target = np.zeros(3)
            v.update()

    def center_selected(self) -> None:
        for v in self._views():
            pts = v._selection_points()
            if len(pts):
                v.vc.target = np.asarray(pts, np.float64).reshape(-1, 3).mean(0)
                v.update()

    def _keep_centered(self, *_a) -> None:
        if self.o.center_view == "selected" and getattr(self.w, "environment", "") == ENV:
            self.center_selected()


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = OrientationWindow(window, mt)
    window.orientation_window = win
    return win
