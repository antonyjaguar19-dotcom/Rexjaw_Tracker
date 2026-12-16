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

from rexjaw.core.commands import SetAttr, SetData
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
    allow_geo: bool = True             # Options > Allow Selection of Geo Objects
    allow_constraints: bool = True     # Options > Allow Selection of Constraints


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
            self._apply_selection()
        window.playback.frame_changed.connect(self._keep_centered)
        if hasattr(window, "view_area") and window.view_area is not None:
            window.view_area.pane_changed.connect(lambda *_a: self._sync_persp())
            window.view_area.layout_changed.connect(lambda *_a: self._sync_persp())
            self._sync_persp()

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
        self._add("or.bake_scene", "Bake Scene", self.bake_scene, **s)
        self._add("or.to_surveyed", "Convert To Surveyed", self.convert_to_surveyed, key="Alt+Q", **s)
        self._add("or.copy_mocap", "Copy Mocap Animation Data...", self.copy_mocap, **s)
        self._add("or.distance", "Display Distance", self.display_distance, **s)
        self._add("or.dup_survey", "Duplicate Survey Points", self.duplicate_survey, **s)
        self._add("or.mocap_motion", "Extract Overall Motion of Mocap PGroup", self.mocap_motion, **s)
        self._add("or.transform_survey", "Transform Survey Points...", self.transform_survey, **s)
        # 3D Models
        self._add("or.cone", "Cone", lambda: self.reg["view3d.add_cone"].trigger())
        self._add("or.skinning", "Advanced Skinning...", self.skinning)
        self._add("or.blocking", "Blocking Objects...", self.blocking)
        self._add("or.delete_models", "Delete...", self.delete_models, key="Delete")
        self._add("or.snap_to_point", "Snap To Point", self.snap_to_point)
        self._add("or.align_global", "Align To Global Space", self.align_global)
        self._add("or.setup_uv", "Setup UV Coordinates...", self.setup_uv)
        self._add("or.lambertizer", "Lambertizer...", self.lambertizer)
        self._add("or.refine", "Refine Polygons...", self.refine)
        self._add("or.uv_map", "Generate UV Texture Map...", self.uv_texture_map)
        for aid, text, slot in (("or.align_model_model", "Align 3D Model to 3D Model...", self.align_model_model),
                                ("or.align_model_points", "Align Model to Points", self.align_model_points),
                                ("or.attach_pair", "Attach 3D Model to Point Pair", self.attach_pair),
                                ("or.decimate", "Decimate 3D Model...", self.decimate),
                                ("or.merge_models", "Merge 3D Models", self.merge_models),
                                ("or.pivot_origin", "Move 3D Model Pivot to Origin", self.pivot_origin),
                                ("or.pivot_point", "Move 3D Model Pivot to Point", self.pivot_point),
                                ("or.subdivide", "Subdivide Point Mesh", self.subdivide)):
            self._add(aid, text, slot, **s)
        self._add("or.export_obj", "Export 3D Models as OBJ...", self.export_obj, **s)
        self._add("or.reload_models", "Reload 3D Models...", self.reload_models, **s)
        # Geo
        self._add("or.geo_strip", "Line Strip", lambda: self.create_geo("strip"))
        self._add("or.geo_loop", "Line Loop", lambda: self.create_geo("loop"))
        self._add("or.geo_locators", "Locators", lambda: self.create_geo("locators"))
        self._add("or.geo_delete", "Delete...", self.delete_geo)
        self._add("or.geo_select_all", "Select All", self.select_all_geo)
        self._add("or.geo_to_model", "Convert To 3D Model...", self.geo_to_model, **s)
        self._add("or.geo_export", "Export OBJ...", self.geo_export, **s)
        self._add("or.geo_attrs", "Geo Line Attributes...", self.geo_attrs, **s)
        self._add("or.geo_down", "Scale Down Locators...", lambda: self.scale_locators(None, False), **s)
        self._add("or.geo_up", "Scale Up Locators...", lambda: self.scale_locators(None, True), **s)
        self._add("or.geo_cross", "Cross Locators...", self.cross_locators, **s)
        # Constraints
        self._add("or.constr_delete", "Delete...", self.delete_constraints)
        self._add("or.constr_select_all", "Select All", self.select_constraints)
        self._add("or.constr_distance", "Create Distance Constraint...", lambda: self.create_constraint("distance"))
        self._add("or.constr_plane", "Create Plane Constraint...", lambda: self.create_constraint("plane"))
        self._add("or.plane_add", "Add Points to Plane Constraint", lambda: self.plane_points(True), **s)
        self._add("or.plane_align", "Align Plane Constraint to Selected Points", self.align_plane_constraint, **s)
        self._add("or.constr_attrs", "Constraint Attributes...", self.constraint_attrs, **s)
        self._add("or.plane_remove", "Remove Points from Plane Constraint", lambda: self.plane_points(False), **s)
        self._add("or.select_linked", "Select Linked Points", self.select_linked, **s)
        # View
        self._add("or.reset_view", "Reset View", self.reset_view)
        self._add("or.center_origin", "Center On Origin", self.center_origin)
        self._add("or.center_selected", "Center On Selected Objects", self.center_selected)
        self._choice("or.center_view.", "center_view", (("none", "None"),
                                                        ("selected", "Keep Centered On Selected Objects"),
                                                        ("parent", "Parent To Current Object Point Group")),
                     self._keep_centered)
        for k, text in (("camera", "Look Through Current Camera"), ("front", "Front View"), ("side", "Side View"),
                        ("top", "Top View"), ("perspective", "Perspective View")):
            self._add(f"or.view.{k}", text, lambda k=k: self.set_view(k))
        self._add("or.view.persp", "Persp", self.toggle_persp,
                  tip="Toggle perspective and orthogonal projection on the 3D view", checkable=True).setChecked(True)
        self._toggle("or.show_grid", "Show Grid", "grid")
        self._toggle("or.all_cameras", "Show All Cameras", "all_cameras")
        self._choice("or.cameras.", "cameras", (("current", "Current Camera Only"), ("ref", "Reference Cameras Only"),
                                                ("seq", "Sequence Cameras Only"), ("all", "All Cameras")))
        three = (("none", "None"), ("current", "Current Camera Only"), ("all", "All"))
        self._choice("or.cpaths.", "camera_paths", three)
        self._choice("or.iplanes.", "imageplanes", three)
        groups = (("none", "None"), ("current", "Current Point Group Only"), ("all", "All"))
        self._choice("or.pgroups.", "pgroups", groups)
        self._choice("or.pgpaths.", "pg_paths", groups)
        self._choice("or.points.", "points", groups)
        self._toggle("or.names", "Show Point Names", "names")
        self._choice("or.mocap.", "mocap", [("none", "None"), ("selected", "Selected Points Only"), ("all", "All")])
        self._choice("or.models.", "models", groups)
        self._choice("or.geo.", "geo", groups)
        self._toggle("or.constraints", "Show Constraints", "constraints")
        self._add("or.remove_rshutter", "Remove Rolling Shutter",
                  lambda: getattr(self.w, "rs_view", None) and self.w.rs_view.toggle("or.remove_rshutter"),
                  checkable=True)
        # Options
        self._toggle("or.allow_geo", "Allow Selection of Geo Objects", "allow_geo", self._apply_selection)
        self._toggle("or.allow_constr", "Allow Selection of Constraints", "allow_constraints", self._apply_selection)
        # buttons
        self._add("or.remove_poly", "Remove Poly", self.remove_poly_mode, checkable=True)
        self._toggle("or.local", "Local", "local", self._apply_local)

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
                                                 "view3d.set_axis_negz"]),
            None, P("Select All", "view3d.select_all"), P("Deselect All", "view3d.deselect_all"),
            P("Invert Selection", "view3d.invert_selection"), None,
            "view3d.ground", "view3d.manipulator",
            ("Scene manipulator tool", ["view3d.scene_move", "view3d.scene_rotate", "view3d.scene_scale"])])
        from rexjaw.ui.menu_look import orange

        plane = P("Plane", "view3d.add_plane")
        lidar = P("Import Raw LIDAR Scan...", "view3d.import_geometry")
        for a in (plane, lidar):
            if a is not None:
                orange(a)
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
            ("Snap Points", ["view3d.snap_closest", "view3d.snap_ray"]),
            ("Project 2D Points", ["lineup.project", "lineup.project_survey", "lineup.show_projected"]),
            ("Extract", ["lineup.extract_vertex", "lineup.extract_edge", "lineup.extract_face"]),
            ("Lineup and projection", ["view3d.lineup", "view3d.lineup_align", "view3d.lineup_align_scale",
                                       "view3d.lineup_undo_point", "view3d.lineup_clear", "view3d.project_plate",
                                       "view3d.overlay_cycle", "view3d.compare_cycle", "view3d.flicker",
                                       "view3d.ref_frame"])])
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
            "or.view.camera", "or.view.front", "or.view.side", "or.view.top", "or.view.perspective",
            "or.view.persp", None,
            "or.show_grid", "lineup.show_projected", "or.all_cameras",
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
            "mt.hide_selected", "mt.unhide_all", "mt.unhide_selected", None,
            "view3d.frame_selected", "view3d.frame_all"])
        views = getattr(getattr(self.w, "view3d", None), "views", None)
        if views is not None:
            split_m = view.addMenu("Split and display")
            def _fill_or_split():
                split_m.clear()
                views.fill_view_menu(split_m)
            split_m.aboutToShow.connect(_fill_or_split)
            _fill_or_split()
        options = self._menu("Options", [
            P("Allow Selection of Points", "view3d.select_tracks"),
            P("Allow Selection of 3D Models", "view3d.select_geo"), "or.allow_geo", "or.allow_constr"])
        self._menus = (edit, models, geo, constraints, view, options)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  3D Models  Geo  Constraints  View  Options  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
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

    def remove_poly_mode(self) -> None:
        """Remove Poly: while on, a click on a face of a points mesh removes it."""
        from rexjaw.ui.view3d.remove_poly import RemovePolyTool

        on = self.reg["or.remove_poly"].isChecked()
        if self.ctx is None:
            return
        if on:
            self.ctx.tool3d = RemovePolyTool(self.ctx)
        elif isinstance(getattr(self.ctx, "tool3d", None), RemovePolyTool):
            self.ctx.tool3d = None
        self.ctx.changed.emit()

    def _apply_selection(self) -> None:
        if self.ctx is not None:
            self.ctx.allow_geo = bool(self.o.allow_geo)
            self.ctx.allow_constraints = bool(self.o.allow_constraints)

    def _apply_local(self) -> None:
        """Local: the move handles follow the model's own axes."""
        if self.ctx is not None:
            self.ctx.manip_local = bool(self.o.local)
            self.ctx.changed.emit()

    def manip_size(self, factor: float) -> None:
        self.o.manip_size = 1.0 if factor == 0.0 else float(np.clip(self.o.manip_size * factor, 0.1, 10.0))
        if self.ctx is not None:
            self.ctx.manip_size = self.o.manip_size
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None and hasattr(tool, "size"):
                tool.size = self.o.manip_size
            self.ctx.changed.emit()
        self.message("Manipulator size reset to 1.0x" if factor == 0.0
                     else f"Manipulator size: {self.o.manip_size:.2f}x")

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

    # ------------------------------------------------- 3D model tools

    def _batch(self, label: str, cmds) -> bool:
        if cmds:
            self.w.session.batch(label, cmds)
        return bool(cmds)

    def _frame(self) -> float:
        return float(self.ctx.frame) if self.ctx is not None else 0.0

    def _one_model(self, what: str):
        ms = self._selected_meshes()
        if len(ms) != 1:
            self.message(f"{what}: select one 3D model.")
            return None
        return ms[0]

    def _ask(self, title: str, rows):
        return self.mt._form(title, rows) if hasattr(self.mt, "_form") else None

    def _try(self, title: str, fn) -> bool:
        try:
            return bool(fn())
        except ValueError as e:
            QMessageBox.information(self.w, title, str(e))
            return False

    def bake_scene(self) -> bool:
        cmds = MT.bake_scene_cmds(self.project)
        if not cmds:
            self.message("Bake Scene: solve points first (nothing to bake).")
            return False
        ok = self._batch("Bake scene", cmds)
        if ok:
            self.message("Baked solved scene into exact survey points and 3D models")
        return ok

    def transform_survey(self, values: dict | None = None) -> bool:
        pts = [q for q in self._selected_points() if q.survey != "free"]
        if not pts:
            self.message("Transform Survey Points: select surveyed points.")
            return False
        if values is None:
            u = self.project.units
            values = self._ask("Transform Survey Points", (
                ("scale", "Scale Factor X/Y/Z", "text", "1.0 1.0 1.0", None),
                ("rotate", "Rotation X/Y/Z (degree)", "text", "0.0 0.0 0.0", None),
                ("pivot", f"Pivot X/Y/Z ({u})", "text", "0.0 0.0 0.0", None),
                ("offset", f"Offset X/Y/Z ({u})", "text", "0.0 0.0 0.0", None)))
            if values is None:
                return False

        def vec(v, d):
            try:
                x = [float(t) for t in str(v).replace(",", " ").split()]
                return tuple(x[:3]) if len(x) >= 3 else d
            except ValueError:
                return d
        return self._batch("Transform survey points", MT.transform_survey_cmds(
            self.project, pts, vec(values.get("scale"), (1, 1, 1)), vec(values.get("rotate"), (0, 0, 0)),
            vec(values.get("pivot"), (0, 0, 0)), vec(values.get("offset"), (0, 0, 0))))

    def align_model_points(self) -> bool:
        m = self._one_model("Align Model to Points")
        return m is not None and self._try("Align Model to Points", lambda: self._batch(
            "Align model to points", MT.align_model_to_points_cmds(self.project, m, self._selected_points(),
                                                                   self._frame())))

    def attach_pair(self) -> bool:
        m = self._one_model("Attach 3D Model to Point Pair")
        pts = [q for q in self._selected_points() if q.solved]
        if m is None or len(pts) != 2:
            self.message("Attach 3D Model to Point Pair: select one 3D model and two calculated points.")
            return False
        return self._try("Attach 3D Model to Point Pair", lambda: self._batch(
            "Attach model to point pair", MT.attach_to_point_pair_cmds(self.project, m, pts[0], pts[1],
                                                                       self._frame())))

    def align_model_model(self, values: dict | None = None) -> bool:
        ms = self._selected_meshes()
        if len(ms) != 2:
            self.message("Align 3D Model to 3D Model: select two 3D models (the first one is moved).")
            return False
        if values is None:
            values = self._ask("Align 3D Model to 3D Model", (
                ("scale", "Allow Scaling", "bool", False, None), ("rotate", "Allow Rotation", "bool", True, None),
                ("translate", "Allow Translation", "bool", True, None)))
            if values is None:
                return False
        return self._try("Align 3D Model to 3D Model", lambda: self._batch(
            "Align model to model", MT.align_model_to_model_cmds(
                self.project, ms[0], ms[1], self._frame(), values.get("scale", False),
                values.get("rotate", True), values.get("translate", True))))

    def pivot_origin(self) -> bool:
        m = self._one_model("Move 3D Model Pivot to Origin")
        return m is not None and self._batch("Move 3D model pivot to origin", MT.bake_cmds(
            self.project, m, label="Move 3D model pivot to origin"))

    def pivot_point(self) -> bool:
        m = self._one_model("Move 3D Model Pivot to Point")
        pts = [q for q in self._selected_points() if q.solved]
        if m is None or len(pts) != 1:
            self.message("Move 3D Model Pivot to Point: select one 3D model and one calculated point.")
            return False
        return self._batch("Move 3D model pivot to point",
                           MT.pivot_to_point_cmds(self.project, m, pts[0], self._frame()))

    # ------------------------------------------------- mocap

    def _mocap_group(self):
        pts = self._selected_points()
        g = self.project.group_of(pts[0].id) if pts else None
        if g is None:
            g = next((q for q in self.project.groups if q.kind == "mocap"), None)
        return g if g is not None and g.kind == "mocap" else None

    def mocap_motion(self) -> bool:
        from rexjaw.core.geometry import mocap as MC

        g = self._mocap_group()
        if g is None:
            self.message("Extract Overall Motion: no mocap point group.")
            return False
        cmds, info = MC.overall_motion_cmds(self.project, g, int(self.w.playback.frame))
        if not cmds:
            self.message(f"Extract Overall Motion: {info}.")
            return False
        self.message(f"Extracted the {info}")
        return self._batch("Extract overall motion of mocap group", cmds)

    def copy_mocap(self, keep_offset: bool | None = None) -> bool:
        """Copy Mocap Animation Data: the first selected point's motion onto
        the other selected points."""
        from rexjaw.core.geometry import mocap as MC

        pts = self._selected_points()
        if len(pts) < 2 or not MC.animated(pts[0]):
            self.message("Copy Mocap Animation Data: select an animated mocap point, then the points to copy to.")
            return False
        if keep_offset is None:
            v = self._ask("Copy Mocap Animation Data", (("off", "Keep each point's own position", "bool", True,
                                                         None),))
            if v is None:
                return False
            keep_offset = bool(v["off"])
        return self._batch("Copy mocap animation data", MC.copy_cmds(pts[0], pts[1:], keep_offset))

    # ------------------------------------------------- skinning / blocking

    def _point_positions(self, what: str):
        pts = self._selected_points()
        if len(pts) < 3:
            self.message(f"{what}: select 3 or more calculated points.")
            return None
        f = self.w.playback.frame
        return np.array([xform.point_world(self.project, q, f) for q in pts])

    def _add_mesh(self, data, name: str, M=None) -> bool:
        from rexjaw.core.commands import AddNode
        from rexjaw.core.geometry.loader import geometry_of
        from rexjaw.core.scene import Mesh

        from rexjaw.api import TDE_MODEL_LOOK

        m = Mesh(name=self.project.unique_name("mesh", name), source="inline:", geometry=geometry_of(data),
                 **TDE_MODEL_LOOK)
        if M is not None:
            m.translate = tuple(float(v) for v in M[:3, 3])
            m.rotate = tuple(float(v) for v in T.matrix_to_euler(M[:3, :3], "ZXY"))
        ok = self._batch(f"Add {name}", [AddNode(m)])
        if ok and self.ctx is not None:
            self.ctx.select_meshes([m.id])
        return ok

    def skinning(self, mode: str | None = None, max_edge: float | None = None) -> bool:
        from rexjaw.core.geometry import uvtools as UV

        P = self._point_positions("Advanced Skinning")
        if P is None:
            return False
        if mode is None:
            v = self._ask("Advanced Skinning", (("mode", "Surface", "choice", "plane",
                                                 [("plane", "Over the points' plane"), ("hull", "Closed hull")]),
                                                ("edge", "Max Edge Length (0: any)", "float", 0.0, (0.0, 1e6))))
            if v is None:
                return False
            mode = v["mode"]
            max_edge = v["edge"]
        return self._try("Advanced Skinning",
                         lambda: self._add_mesh(UV.skin(P, mode, float(max_edge or 0.0)), "Skin"))

    def blocking(self, kind: str | None = None) -> bool:
        from rexjaw.core.geometry import uvtools as UV

        P = self._point_positions("Blocking Objects")
        if P is None:
            return False
        if kind is None:
            v = self._ask("Blocking Objects", (("kind", "Object", "choice", "box",
                                                [(k, k.title()) for k in UV.BLOCKS]),))
            if v is None:
                return False
            kind = v["kind"]

        def run():
            md, M = UV.block(P, kind)
            return self._add_mesh(md, f"Block {kind}", M)
        return self._try("Blocking Objects", run)

    # ------------------------------------------------- UV / textures

    def _camera_view(self):
        cam = self.w.active_camera()
        return None if cam is None or self.ctx is None else self.ctx.camera_view(cam, self.w.playback.frame)

    def setup_uv(self, method: str | None = None) -> bool:
        from rexjaw.core.geometry import uvtools as UV

        m = self._one_model("Setup UV Coordinates")
        if m is None:
            return False
        if method is None:
            v = self._ask("Setup UV Coordinates", (("m", "Projection", "choice", "camera",
                                                    [(k, k.replace("_", " ").title()) for k in UV.UV_METHODS]),))
            if v is None:
                return False
            method = v["m"]
        W = xform.mesh_to_world(self.project, m, self.w.playback.frame)
        view = self._camera_view()

        def cam_uv(V):
            if view is None:
                raise ValueError("camera projection needs a camera")
            px, _front = view.project(xform.apply(W, V))
            return np.stack([px[:, 0] / view.width, 1.0 - px[:, 1] / view.height], 1)

        def run():
            return self._batch("Setup UV coordinates", MT.geometry_edit_cmds(
                self.project, m, lambda d: UV.setup_uv(d, method, cam_uv), "Setup UV coordinates"))
        return self._try("Setup UV Coordinates", run)

    def uv_texture_map(self, path: str | None = None, size: int | None = None) -> bool:
        """Generate UV Texture Map: the current frame painted into the model's UVs."""
        from rexjaw.core import image_io
        from rexjaw.core.geometry import uvtools as UV
        from rexjaw.core.geometry.loader import mesh_data

        m = self._one_model("Generate UV Texture Map")
        view = self._camera_view()
        cam = self.w.active_camera()
        if m is None or view is None or cam is None or not cam.footage:
            if m is not None:
                self.message("Generate UV Texture Map: needs a camera with footage.")
            return False
        if size is None or path is None:
            v = self._ask("Generate UV Texture Map", (("size", "Texture Size (px)", "int", 1024, (64, 8192)),))
            if v is None:
                return False
            size = int(v["size"])
            path, _f = QFileDialog.getSaveFileName(self.w, "Generate UV Texture Map", f"{m.name}_uv.exr",
                                                   "Images (*.exr *.png *.tif)")
            if not path:
                return False
        img = self.w.plates.frame_blocking(cam, int(self.w.playback.frame), 1)
        if img is None:
            self.message("Generate UV Texture Map: no image on this frame.")
            return False
        md = mesh_data(self.project, m)
        Wm = xform.mesh_to_world(self.project, m, self.w.playback.frame)
        WV = xform.apply(Wm, md.vertices)

        def run():
            tex, cov = UV.texture_map(md, WV, lambda X: view.project(X)[0], img, int(size))
            rgba = np.concatenate([tex[..., :3] if tex.shape[2] >= 3 else np.repeat(tex[..., :1], 3, 2),
                                   cov[..., None].astype(np.float32)], 2)
            image_io.write(path, rgba)
            self._batch("Generate UV texture map", [SetAttr(m.id, "uv_map", str(path)),
                                                    SetAttr(m.id, "texture_mapping", "uv")])
            self.message(f"UV texture map written: {path}")
            return True
        return self._try("Generate UV Texture Map", run)

    def lambertizer(self, strength: float | None = None) -> bool:
        """Lambertizer: the shading of light from the camera divided out of
        the model's UV texture map (written next to it, then used)."""
        from pathlib import Path

        from rexjaw.core import image_io
        from rexjaw.core.geometry import uvtools as UV
        from rexjaw.core.geometry.loader import mesh_data

        m = self._one_model("Lambertizer")
        view = self._camera_view()
        if m is None:
            return False
        if not m.uv_map or not Path(m.uv_map).is_file() or view is None:
            self.message("Lambertizer: generate the model's UV texture map first.")
            return False
        if strength is None:
            v = self._ask("Lambertizer", (("s", "Strength", "float", 1.0, (0.0, 1.0)),))
            if v is None:
                return False
            strength = v["s"]
        tex = np.asarray(image_io.read(m.uv_map), np.float32)
        md = mesh_data(self.project, m)
        WV = xform.apply(xform.mesh_to_world(self.project, m, self.w.playback.frame), md.vertices)

        def run():
            term = UV.lambert_term(md, WV, view.center, tex.shape[0])
            if term.shape != tex.shape[:2]:
                import cv2

                term = cv2.resize(term, (tex.shape[1], tex.shape[0]))
            out = tex.copy()
            out[..., :3] = UV.lambertize(tex[..., :3], term, strength=float(strength))
            p = Path(m.uv_map)
            dst = p.with_name(p.stem + "_lambert" + p.suffix)
            image_io.write(str(dst), out if out.shape[2] == 4 else
                           np.concatenate([out, np.ones(out.shape[:2] + (1,), np.float32)], 2))
            self._batch("Lambertizer", [SetAttr(m.id, "uv_map", str(dst))])
            self.message(f"Lambertized texture written: {dst}")
            return True
        return self._try("Lambertizer", run)

    def merge_models(self) -> bool:
        ms = self._selected_meshes()
        if len(ms) < 2:
            self.message("Merge 3D Models: select two or more 3D models.")
            return False
        cmds, new = MT.merge_cmds(self.project, ms, self.project.unique_name("mesh", "Merged Model"))
        self.ctx.mesh_selection = []
        self._batch("Merge 3D models", cmds)
        self.ctx.select_meshes([new.id])
        return True

    def decimate(self, keep: float | None = None) -> bool:
        m = self._one_model("Decimate 3D Model")
        if m is None:
            return False
        if keep is None:
            v = self._ask("Decimate 3D Model", (("keep", "Decimation (part of the vertices kept)", "float", 0.5,
                                                  (0.001, 1.0)),))
            if v is None:
                return False
            keep = v["keep"]
        return self._batch("Decimate 3D model", MT.geometry_edit_cmds(
            self.project, m, lambda d: MT.decimate(d, keep), "Decimate 3D model"))

    def refine(self, times: int | None = None) -> bool:
        m = self._one_model("Refine Polygons")
        if m is None:
            return False
        if times is None:
            v = self._ask("Refine Polygons", (("times", "Subdivisions", "int", 1, (1, 4)),))
            if v is None:
                return False
            times = v["times"]
        return self._batch("Refine polygons", MT.geometry_edit_cmds(
            self.project, m, lambda d: MT.refine(d, times), "Refine polygons"))

    def subdivide(self) -> bool:
        from rexjaw.core.geometry import build

        m = self._one_model("Subdivide Point Mesh")
        pts = self._selected_points()
        if m is None or not m.source.startswith(build.PREFIX) or len(pts) != 2:
            self.message("Subdivide Point Mesh: select one points mesh and two of its points.")
            return False

        def run():
            cmds, q = MT.subdivide_points_mesh_cmds(self.project, m, pts[0], pts[1])
            return self._batch("Subdivide point mesh", cmds)
        return self._try("Subdivide Point Mesh", run)

    # ------------------------------------------------- constraints

    def align_plane_constraint(self) -> bool:
        planes = [c for c in self._selected_constraints() if c.kind == "plane"]
        pts = [q.id for q in self._selected_points()]
        if len(planes) != 1 or len(pts) < 3:
            self.message("Align Plane Constraint: select one plane constraint and three or more points.")
            return False
        return self._batch("Align plane constraint", MT.align_plane_cmds(planes[0], pts))

    def constraint_attrs(self, values: dict | None = None) -> bool:
        """Constraint Attributes...: name, distance and active state of the selected constraints."""
        cons = self._selected_constraints()
        if not cons:
            self.message("Constraint Attributes: select constraints in the Object Browser.")
            return False
        one = cons[0] if len(cons) == 1 else None
        if values is None:
            rows = [("enabled", "Constraint Active", "bool", all(c.enabled for c in cons), None)]
            if one is not None:
                rows.insert(0, ("name", "Name", "text", one.name, None))
            if all(c.kind == "distance" for c in cons):
                d = f"{one.value:.4f}" if one is not None else "as is"
                rows.append(("value", f"Distance ({self.project.units})", "text", d, None))
            values = self._ask("Constraint Attributes", rows)
            if values is None:
                return False
        cmds = []
        for c in cons:
            if one is not None and values.get("name") and values["name"] != c.name:
                cmds.append(SetAttr(c.id, "name", str(values["name"])))
            if "enabled" in values and bool(values["enabled"]) != c.enabled:
                cmds.append(SetAttr(c.id, "enabled", bool(values["enabled"])))
            if c.kind == "distance" and "value" in values:
                try:
                    v = float(values["value"])
                except (TypeError, ValueError):
                    v = None
                if v is not None and v != c.value:
                    cmds.append(SetAttr(c.id, "value", v))
        return self._batch("Constraint attributes", cmds)

    # ------------------------------------------------- geo

    def _geo_meshes(self, selected: bool = True):
        from rexjaw.core.geometry.geo import is_geo

        ms = self._selected_meshes() if selected else list(self.project.meshes)
        return [m for m in ms if is_geo(m)]

    def create_geo(self, kind: str, size: float | None = None):
        """Line Strip / Line Loop / Locators through the selected points."""
        from rexjaw.core.commands import AddNode
        from rexjaw.core.geometry import build, geo
        from rexjaw.core.scene import Mesh

        ids = [q.id for q in self._selected_points()]
        need = 1 if kind == "locators" else 2
        if len(ids) < need:
            self.message(f"Geo: select {need} or more points.")
            return None
        names = {"strip": "Line Strip", "loop": "Line Loop", "locators": "Locators"}
        params = {"size": float(size if size is not None else 0.01 * self._scene_size())} if kind == "locators" else {}
        m = Mesh(name=self.project.unique_name("mesh", names[kind]), source=geo.source_for(kind, ids),
                 show_polygons=False, color="#ffd84a", group_id=build.common_group(self.project, ids), params=params)
        self._batch(f"Geo {names[kind]}", [AddNode(m)])
        return m

    def _scene_size(self) -> float:
        _p, xyz = xform.solved_points_world(self.project, self._frame())
        if len(xyz) < 2:
            return 100.0
        return float(np.linalg.norm(np.ptp(np.asarray(xyz), 0))) or 100.0

    def cross_locators(self, size: float | None = None):
        if size is None:
            v = self._ask("Cross Locators", (("size", f"Size ({self.project.units})", "float",
                                              round(0.01 * self._scene_size(), 3), (1e-6, 1e9)),))
            if v is None:
                return None
            size = v["size"]
        return self.create_geo("locators", size)

    def scale_locators(self, factor: float | None, up: bool) -> bool:
        from rexjaw.core.geometry.geo import parse

        ms = [m for m in (self._geo_meshes() or self._geo_meshes(False)) if parse(m.source)[0] == "locators"]
        if not ms:
            self.message("Scale Locators: there are no locators.")
            return False
        if factor is None:
            v = self._ask("Scale Up Locators" if up else "Scale Down Locators",
                          (("f", "Factor", "float", 2.0, (1.0001, 1000.0)),))
            if v is None:
                return False
            factor = v["f"]
        k = factor if up else 1.0 / factor
        return self._batch("Scale locators", [SetData(m.id, "params", {**m.params, "size": m.params.get("size", 5.0) * k})
                                              for m in ms])

    def delete_geo(self, ask: bool = True) -> bool:
        ms = self._geo_meshes() or self._geo_meshes(False)
        if not ms:
            self.message("Delete Geo: there are no geo objects.")
            return False
        if ask and QMessageBox.question(self.w, "Delete Geo", f"Delete {len(ms)} geo object(s)?") != QMessageBox.Yes:
            return False
        self.ctx.mesh_selection = []
        self.w.session.remove([m.id for m in ms])
        return True

    def select_all_geo(self) -> None:
        self.ctx.select_meshes([m.id for m in self._geo_meshes(False)])

    def geo_to_model(self) -> bool:
        """Convert To 3D Model...: the selected geo objects become 3D models
        (lines, vertices kept in the project) that no longer follow the points."""
        from rexjaw.core.geometry.loader import geometry_of, mesh_data

        ms = self._geo_meshes()
        if not ms:
            self.message("Convert To 3D Model: select geo objects.")
            return False
        cmds = []
        for m in ms:
            cmds += [SetData(m.id, "geometry", geometry_of(mesh_data(self.project, m, self._frame()))),
                     SetAttr(m.id, "source", "inline:")]
        return self._batch("Convert geo to 3D model", cmds)

    def geo_export(self, path: str | None = None) -> int:
        ms = self._geo_meshes() or self._geo_meshes(False)
        if not ms:
            self.message("Export OBJ: there are no geo objects.")
            return 0
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self.w, "Export Geo as OBJ", "geo.obj", "OBJ (*.obj)")
            if not path:
                return 0
        return MT.export_obj(self.project, ms, path, self._frame())

    def geo_attrs(self, color: str | None = None) -> bool:
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog

        ms = self._geo_meshes()
        if not ms:
            self.message("Geo Line Attributes: select geo objects.")
            return False
        if color is None:
            c = QColorDialog.getColor(QColor(ms[0].color), self.w, "Geo Line Colour")
            if not c.isValid():
                return False
            color = c.name()
        return self._batch("Geo line attributes", [SetAttr(m.id, "color", color) for m in ms if m.color != color])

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
            self.message(f"Selected {len(ids)} linked point(s)")
        else:
            self.message("Select Linked Points: no constraint points to select.")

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
            self.message(f"Selected {len(ids)} constraint(s)")
        else:
            self.message("Select All Constraints: no constraints in project.")

    def create_constraint(self, kind: str, values: dict | None = None):
        pts = [q.id for q in self._selected_points()]
        if kind == "distance" and len(pts) != 2:
            self.message("Create Distance Constraint: select exactly two points.")
            return None
        if kind == "plane" and len(pts) < 3:
            self.message("Create Plane Constraint: select three or more points.")
            return None
        if kind == "line" and len(pts) < 2:
            self.message("Create Line Constraint: select two or more points.")
            return None
        dist = 100.0
        if kind == "distance":
            a, b = (self.project.find(i) for i in pts)
            if a.solved and b.solved:
                dist = float(np.linalg.norm(np.subtract(a.pos, b.pos)))
        if values is None:
            if kind == "distance":
                values = self._ask("Create Distance Constraint", (
                    ("name", "Name", "text", self.project.unique_name("constraint", "Distance"), None),
                    ("value", f"Distance ({self.project.units})", "float", dist, (1e-4, 1e9)),
                    ("weight", "Weight", "float", 1.0, (0.001, 1e6))))
            else:
                label = "Plane Constraint" if kind == "plane" else f"{kind.title()} Constraint"
                values = self._ask(f"Create {label}", (
                    ("name", "Name", "text", self.project.unique_name("constraint", kind.title()), None),
                    ("weight", "Weight", "float", 1.0, (0.001, 1e6))))
            if values is None:
                return None
        val = float(values.get("value", dist if kind == "distance" else 0.0))
        wt = float(values.get("weight", 1.0))
        c = self.w.session.add_constraint(kind, pts, name=str(values.get("name", "")), value=val, weight=wt)
        self.message(f"Created {kind} constraint '{c.name}'")
        return c

    # ---------------------------------------------------------------- view

    def _sync_persp(self) -> None:
        act = self.reg.actions.get("or.view.persp")
        if act is None:
            return
        p = self._pane()
        v = p.content if p is not None and hasattr(p.content, "vc") else None
        if v is None:
            vs = self._views()
            v = vs[0] if vs else None
        persp = True if v is None else (False if v.vc.kind != "camera" and v.vc.is_ortho else True)
        if act.isChecked() != persp:
            act.blockSignals(True)
            act.setChecked(persp)
            act.blockSignals(False)

    def toggle_persp(self) -> None:
        p = self._pane()
        v = p.content if p is not None and hasattr(p.content, "vc") else None
        if v is None:
            vs = [w for w in self._views() if w.vc.kind != "camera"]
            v = vs[0] if vs else None
        if v is None:
            self.message("Persp: switch a pane to a 3D view first.")
            return
        if v.vc.kind == "camera":
            self.w.view_area.set_pane_type(p.index, "perspective")
            v = p.content
            if hasattr(v, "vc"):
                v.vc.set_ortho(False)
                v.update()
            self._sync_persp()
            self.message("Switched to 3D perspective projection")
            return
        v.vc.set_ortho(not v.vc.is_ortho)
        v.update()
        self._sync_persp()
        self.message(f"3D projection: {'Orthographic' if v.vc.is_ortho else 'Perspective'}")

    def set_view(self, kind: str) -> None:
        p = self._pane()
        self.w.view_area.set_pane_type(p.index, kind)
        v = p.content if hasattr(p.content, "vc") else None
        if v is not None:
            v.vc.ortho = False if kind == "perspective" else None
            v.update()
        self._sync_persp()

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
        if getattr(self.w, "environment", "") != ENV:
            return
        if self.o.center_view == "selected":
            self.center_selected()
        elif self.o.center_view == "parent":
            self.center_parent()

    def center_parent(self) -> bool:
        """Parent To Current Object Point Group: the view follows the object's pivot."""
        g = self.mt.ctl.target_group()
        if g is None or g.kind != "object" or self.ctx is None:
            return False
        c = xform.pivot_world(self.project, g, float(self.ctx.frame))[:3, 3]
        for v in self._views():
            v.vc.target = np.asarray(c, np.float64)
            v.update()
        return True


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = OrientationWindow(window, mt)
    window.orientation_window = win
    return win
