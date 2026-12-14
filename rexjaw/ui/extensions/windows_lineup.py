"""3DE's Lineup window (F5): the plate view's own menus, button columns and
display options, entry for entry as 3DEqualizer4 has them.

Header: the window's name (the control sets, shared with the Manual Tracking
window), Edit, View, Options, Config and the orange Calc menu. The mouse
lineup (Shift drags, point drags), Store / Recall Pose and Survey Lineup are
in view3d_lineup_nav.py; this module puts them under 3DE's names (Match Frame,
Rotate Camera Around Target Point / Nodal, ...) and adds the rest.

RexJaw's own lineup options that 3DE does not have (Move Object, Whole Shot,
Respect Locks, Respect Survey, the geometry overlay and the Lineup display
look) stay at the bottom of the Options and View menus, under a separator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import QMenu, QMessageBox

from rexjaw.core.commands import SetResult
from rexjaw.core.geometry import lineup_pose as LP
from rexjaw.core.geometry import xform
from rexjaw.core.solve import transforms as T
from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.extensions.track_window import MTOptions

ENV = "Lineup"
EDIT_MODES = (("regular", "Regular", ""), ("vertex", "Extract Survey From Vertex", "vertex"),
              ("line", "Extract Survey From Line", "edge"), ("polygon", "Extract Survey From Polygon", "face"))


@dataclass
class LineupOptions(MTOptions):
    """The Lineup window's toggles. The fields it shares with the Manual
    Tracking window mean the same (the overlays read either)."""

    curves: str = "none"
    infos: str = "selected"            # View > Show Point Names: all | selected | none
    info_deviation: bool = False
    tracking_boxes: bool = False
    points3d: str = "undistorted"
    show_2d: bool = True               # View > Show 2D Points At All
    show_fov: bool = True              # View > Show FOV: 3DE's lineup view shows its FOV lines and text
    models: str = "all"                # View > Show 3D Models: none | current | all
    geo: str = "all"                   # View > Show Geo
    cameras: bool = False
    mblur: bool = False                # View > Render Motion Blur (the models over the plate)
    edit_mode: str = "regular"         # Edit > Edit Mode
    rotate: str = "target"             # Options > Rotate Camera: target (around the selected point) | nodal
    translate: str = "keep"            # Options > Translate Camera
    focal_mode: str = "keep"           # Options > Modify Focal Length/Distortion
    auto_match: bool = False
    lineup_only: bool = False


class LineupWindow(ControlWindow):
    """State, actions and menus of the Lineup window."""

    title = "Lineup"

    def __init__(self, window, mt):
        super().__init__(window, LineupOptions())
        self.mt = mt
        self.nav = getattr(window, "lineup_nav", None)
        self.ctx = getattr(window, "view3d", None)
        self.models = getattr(self.ctx, "models", None)
        self.overlay = getattr(self.ctx, "plate_overlay", None)
        self._register()
        self._menus = None
        mt.windows[ENV] = self
        if self.overlay is not None:
            self.overlay.mesh_filter = self._mesh_shown
            self.overlay.rs_hook = lambda: bool(getattr(getattr(self.mt.active, "o", None), "rshutter", False))
            self.overlay.mblur_hook = lambda: bool(getattr(getattr(self.mt.active, "o", None), "mblur", False))
            self.overlay.cameras_hook = lambda: (getattr(window, "environment", "") == ENV and self.o.cameras)
        if self.ctx is not None:
            self.ctx.changed.connect(self._from_context)
        self._apply_nav()

    # ------------------------------------------------------------- context

    @property
    def project(self):
        return self.w.session.project

    def _changed(self) -> None:
        self.w.viewport.update()
        self.mt.ctl.state_changed.emit()

    def message(self, text: str, ms: int = 6000) -> None:
        self.w.statusBar().showMessage(text, ms)

    def camera(self):
        return self.mt.ctl.camera()

    def frame(self) -> int:
        return int(self.mt.ctl.frame)

    def _apply_nav(self) -> None:
        nav, o = self.nav, self.o
        if nav is None:
            return
        nav.pivot_on = o.rotate == "target"
        nav.auto_match = o.auto_match
        nav.survey_kinds = ("lineup",) if o.lineup_only else LP.SURVEY_KINDS
        piv = self.reg.actions.get("lineup.pivot")
        if piv is not None and piv.isChecked() != nav.pivot_on:
            piv.setChecked(nav.pivot_on)

    def _from_context(self) -> None:
        """Keep the toggles in step with settings changed elsewhere."""
        a = self.reg.actions
        hz = a.get("lu.horizon")
        if hz is not None and self.ctx is not None and hz.isChecked() != self.ctx.settings.horizon:
            hz.setChecked(self.ctx.settings.horizon)
        if self.models is not None:
            mode = next((k for k, _t, kind in EDIT_MODES if kind == self.models.kind), "regular")
            if mode != self.o.edit_mode:
                self.o.edit_mode = mode
                self._sync_checks()

    # ------------------------------------------------------------- actions

    def _register(self) -> None:
        s = dict(script=True)
        # Edit
        self._add("lu.reset_camera", "Reset Camera", self.reset_camera)
        self._add("lu.center_models", "Center Camera On 3D Models", self.center_models)
        self._add("lu.remove_all_poses", "Remove All Stored 3D Poses", self.remove_all_poses)
        self._add("lu.remove_pose", "Remove Pose", self.remove_pose)
        self._add("lu.project_multi", "Project Points on 3D Models using multiple Frames", self.project_multi)
        self._choice("lu.mode.", "edit_mode", [(k, t) for k, t, _kind in EDIT_MODES], self._apply_edit_mode)
        self._add("lu.objectpg_z", "Object PGroup Z Distance Tool...", self.object_z_distance, **s)
        self._add("lu.remove_calc_status", "Remove Point Calc Status", self.remove_calc_status, **s)
        self._add("lu.rotomation", "Rotomation Editor...", self.rotomation, **s)
        self._add("lu.toggle_survey", "Toggle 3D Model Survey Mode...", self.toggle_survey, **s)
        self._add("lu.trans_poses", "Transform 3D Camera/Object Move to Poses...", self.move_to_poses, **s)
        # View
        self._toggle("lu.show_fov", "Show FOV", "show_fov")
        self._toggle("lu.show_fov_mask", "Show FOV Crop Mask", "show_fov_mask")
        self._toggle("lu.show_2d", "Show 2D Points At All", "show_2d")
        self._choice("lu.names.", "infos", (("all", "All"), ("selected", "Selected"), ("none", "None")))
        self._choice("lu.points.", "show_points", (("all_groups", "Of All Pointgroups"),
                                                   ("current", "Of Current Pointgroup"),
                                                   ("selected", "Selected Points Only")))
        self._toggle("lu.motion_vectors", "Show Motion Vectors", "motion_vectors")
        self._toggle("lu.rshutter", "Show Rolling Shutter/Time Shift", "rshutter", self._models_changed)
        self._choice("lu.p3d.", "points3d", (("none", "Not At All"), ("undistorted", "Without Distortion"),
                                             ("distorted", "With Distortion")))
        self._toggle("lu.p3d_perspective", "Show 3D Points Perspectively", "perspective3d")
        self._toggle("lu.p3d_tracked_only", "Show Tracked 3D Points Only", "tracked3d_only")
        self._choice("lu.models.", "models", (("none", "None"), ("current", "Current Point Group Only"),
                                              ("all", "All")), self._models_changed)
        self._choice("lu.geo.", "geo", (("none", "None"), ("current", "Current Point Group Only"), ("all", "All")),
                     self._models_changed)
        self._toggle("lu.cameras", "Show Cameras", "cameras", self._models_changed)
        hz = self._add("lu.horizon", "Show Horizon Line", lambda: self._set_ctx(horizon=hz.isChecked()), checkable=True)
        hz.setChecked(bool(self.ctx is None or self.ctx.settings.horizon))
        self._toggle("lu.mblur", "Render Motion Blur", "mblur", self._models_changed)
        self._add("lu.remove_rshutter", "Remove Rolling Shutter",
                  lambda: getattr(self.w, "rs_view", None) and self.w.rs_view.toggle("lu.remove_rshutter"),
                  checkable=True)
        # Options
        self._choice("lu.rot.", "rotate", (("target", "Around Target Point"), ("nodal", "Nodal")), self._apply_nav)
        self._choice("lu.trans.", "translate", (("keep", "Keep Rotations & Focal Length"),
                                                ("rot", "Make Rotations Consistent"),
                                                ("rotz", "Make Rotations & Translate Z Consistent"),
                                                ("focal", "Make Rotations & Focal Length Consistent")))
        self._choice("lu.focal.", "focal_mode", (("keep", "Keep Position & Rotations"),
                                                 ("rot", "Make Rotations Consistent"),
                                                 ("rotpos", "Make Position & Rotations Consistent")))
        self._toggle("lu.auto_match", "Auto Match Frame", "auto_match", self._apply_nav)
        self._toggle("lu.lineup_only", "Match Frame Lineup Points Only", "lineup_only", self._apply_nav)
        self._choice("lu.center.", "auto_center", (("off", "Off"), ("2d", "2D Tracking Point"), ("3d", "3D Point")),
                     self.mt._center_changed)
        self._toggle("lu.force_center_3d", "Force Center 3D if 2D Invisible", "force_center_3d", self.mt._center)
        # Calc (orange)
        self._add("lu.match_all", "Match Frame All...", self.match_all, **s)
        # buttons
        m = self._add("lu.models_toggle", "3D Models", lambda: self._set(
            "models", "all" if self.reg.actions["lu.models_toggle"].isChecked() else "none", self._models_changed),
            checkable=True)
        m.setChecked(self.o.models != "none")
        g = self._add("lu.geo_toggle", "Geo", lambda: self._set(
            "geo", "all" if self.reg.actions["lu.geo_toggle"].isChecked() else "none", self._models_changed),
            checkable=True)
        g.setChecked(self.o.geo != "none")
        self._toggle("lu.mblur_toggle", "Motion Blur", "mblur", self._models_changed)
        self._toggle("lu.full_frame", "Full Frame", "full_frame", self.mt._full_frame_changed)

    def _sync_checks(self) -> None:
        super()._sync_checks()
        a = self.reg.actions
        m = a.get("lu.models_toggle")
        if m is not None and m.isChecked() != (self.o.models != "none"):
            m.setChecked(self.o.models != "none")
        g = a.get("lu.geo_toggle")
        if g is not None and g.isChecked() != (self.o.geo != "none"):
            g.setChecked(self.o.geo != "none")
        ff = a.get("lu.full_frame")
        if ff is not None and ff.isChecked() != self.o.full_frame:
            ff.setChecked(self.o.full_frame)

    def _set_ctx(self, **kw) -> None:
        if self.ctx is not None:
            self.ctx.set(**kw)

    # --------------------------------------------------------------- menus

    def _build(self) -> None:
        P = self._proxy
        edit = self._menu("Edit", [
            P("Undo Point Editing", "edit.undo"), P("Redo Point Editing", "edit.redo"), None,
            "lu.reset_camera", "lu.center_models", P("Match Current Frame", "lineup.from_survey"),
            "lu.remove_all_poses", P("Project Points on 3D Models", "lineup.project"), "lu.project_multi",
            ("Edit Mode", [f"lu.mode.{k}" for k, _t, _kind in EDIT_MODES]), None,
            P("Remove Keyframe", "track.delete_key"), P("Toggle Endframe", "track.end_here"), None,
            "mt.point_defaults", "mt.distortion_values", "mt.edit_tracks", "lu.objectpg_z", "mt.reel_in_frame",
            "mt.reel_in", "lu.remove_calc_status", "mt.reverse_reel", "lu.rotomation", "mt.set_fov_mask",
            "mt.set_fov", "lu.toggle_survey", "lu.trans_poses", ("Nudge Tool", ["mt.nudge_settings"], True),
            None, P("Match Current Frame + Focal Length", "lineup.from_survey_focal"),
            None, "mt.select_all", "mt.deselect_all", "mt.invert_selection"])
        geo_over = ("Geometry Over Plate", ["view3d.overlay_cycle", "view3d.compare_cycle", "view3d.flicker",
                                            "view3d.wipe_left", "view3d.wipe_right", "view3d.ref_frame"])
        view = self._menu("View", [
            "lu.show_fov", "lu.show_fov_mask", "lu.show_2d",
            ("Show Point Names", ["lu.names.all", "lu.names.selected", "lu.names.none"]),
            ("Show Points", ["lu.points.all_groups", "lu.points.current", "lu.points.selected"]),
            "lu.motion_vectors", "lu.rshutter",
            ("Show 3D Points", ["lu.p3d.none", "lu.p3d.undistorted", "lu.p3d.distorted"]),
            "lu.p3d_perspective", "lu.p3d_tracked_only",
            ("Show 3D Models", ["lu.models.none", "lu.models.current", "lu.models.all"]),
            ("Show Geo", ["lu.geo.none", "lu.geo.current", "lu.geo.all"]),
            "lu.cameras", "lu.horizon", "mt.images_dragging", P("Undistort Footage", "view.lens_undistort"),
            "lu.mblur", "lu.remove_rshutter", None,
            "mt.hide_selected", "mt.unhide_all", "mt.unhide_selected", None, geo_over])
        display = QMenu("Lineup Display", view)
        try:
            from rexjaw.ui.extensions.viewport_view_menu import build_menu

            display.aboutToShow.connect(lambda: build_menu(self.w, display))
            view.addMenu(display)
        except ImportError:
            pass
        options = self._menu("Options", [
            ("Rotate Camera", ["lu.rot.target", "lu.rot.nodal"]),
            ("Translate Camera", ["lu.trans.keep", "lu.trans.rot", "lu.trans.rotz", "lu.trans.focal"]),
            ("Modify Focal Length/Distortion", ["lu.focal.keep", "lu.focal.rot", "lu.focal.rotpos"]),
            "lu.auto_match", "lu.lineup_only",
            ("Auto Center", ["lu.center.off", "lu.center.2d", "lu.center.3d"]),
            "lu.force_center_3d", P("Enable Image Controls", "view.image_controls"), None,
            "lineup.target_object", "lineup.whole_shot", "lineup.respect_locks", "lineup.respect_survey"])
        calc = self._menu("Calc", ["lu.match_all", None, "view3d.lineup_align", "view3d.lineup_align_scale",
                                   "lineup.project_survey", "lineup.show_projected"], script=True)
        self._menus = (edit, view, options, calc)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Config  Calc (orange)."""
        if self._menus is None:
            self._build()
        edit, view, options, calc = self._menus
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
        return [edit, view, options] + ([cfg] if cfg else []) + [calc]

    # ----------------------------------------------------------- functions

    def _set(self, field, value, slot=None) -> None:
        # Extract Vertex / Line / Polygon are toggles in 3DE: clicking the lit
        # one again goes back to Regular (an exclusive Qt group alone would
        # keep it on and leave only Esc to get out)
        if field == "edit_mode" and value != "regular" and self.models is not None:
            kind = dict((k, kd) for k, _t, kd in EDIT_MODES)[value]
            if kind and self.models.kind == kind:
                value = "regular"
        super()._set(field, value, slot)

    def _apply_edit_mode(self) -> None:
        m = self.models
        if m is None:
            return
        want = dict((k, kind) for k, _t, kind in EDIT_MODES)[self.o.edit_mode]
        if want != m.kind:
            m.set_kind(want or m.kind)          # set_kind of the tool that is on turns it off
        self._from_context()

    def _mesh_shown(self, mesh) -> bool:
        """Show 3D Models / Show Geo of the plate window shown (Lineup, Overview)."""
        from rexjaw.core.geometry.geo import is_geo

        win = self.mt.active
        models = getattr(getattr(win, "o", None), "geo" if is_geo(mesh) else "models", None)
        if models is None:
            # as in 3DE: only the Lineup and Overview windows draw models over the
            # plate; Manual Tracking, Autotracking and Distortion Grid do not
            return False
        if models == "all":
            return True
        if models == "none":
            return False
        if models == "current":
            g = self.mt.ctl.target_group()
            if g is None:
                return True
            return mesh.group_id == g.id or (g.kind == "camera" and not mesh.group_id)
        return True

    def _models_changed(self) -> None:
        if self.ctx is not None:
            self.ctx.changed.emit()

    def _key_pose(self, M, label: str) -> None:
        nav, cam = self.nav, self.camera()
        if nav is None or cam is None:
            return
        cmds = nav._filter(LP.camera_commands(cam, self.frame(), M, nav.whole_shot))
        if cmds:
            self.w.session.batch(label, cmds)

    def reset_camera(self) -> None:
        """Camera at the world origin looking down -Z, at this frame."""
        self._key_pose(np.eye(4), "Reset camera")

    def center_models(self) -> None:
        """Keep the camera's direction, move it so the shown models fill the view."""
        cam = self.camera()
        meshes = [m for m in self.project.meshes if m.display != "hidden" and self._mesh_shown(m)]
        if cam is None or not meshes or self.ctx is None:
            self.message("Center Camera On 3D Models: add a camera and a 3D model first.")
            return
        f = self.frame()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for m in meshes:
            md = self.ctx.mesh_data(m)
            V = np.asarray(getattr(md, "vertices", np.zeros((0, 3))), np.float64).reshape(-1, 3)
            if not len(V):
                continue
            W = xform.apply(xform.mesh_to_world(self.project, m, f), V)
            lo, hi = np.minimum(lo, W.min(0)), np.maximum(hi, W.max(0))
        if not np.all(np.isfinite(lo)):
            self.message("Center Camera On 3D Models: the models have no vertices.")
            return
        c, r = (lo + hi) / 2.0, max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-6)
        try:
            fb = float(cam.filmback[0])
            hfov = 2.0 * math.atan(fb / (2.0 * max(float(xform.focal_mm(cam, xform.lens_of(self.project, cam), f)),
                                                   1e-3)))
        except Exception:  # noqa: BLE001
            hfov = math.radians(40.0)
        M = T.camera_to_world(cam, f).copy()
        back = M[:3, 2] / max(np.linalg.norm(M[:3, 2]), 1e-12)       # the camera looks down its -Z
        M[:3, 3] = c + back * (r / math.tan(hfov / 2.0)) * 1.1
        self._key_pose(M, "Center camera on 3D models")

    def _pose_node(self):
        return self.nav._pose_node() if self.nav is not None else (None, "")

    def remove_pose(self) -> None:
        node, _kind = self._pose_node()
        if node is not None and self.nav.poses.pop(node.id, None) is not None:
            self.nav.pose_frames.pop(node.id, None)
            if getattr(self.w, "playback_bar", None) is not None:
                self.w.playback_bar.strip.reload()
            self.message(f"Removed the stored pose of {node.name}")
        else:
            self.message("Remove Pose: no pose stored for this camera / object")

    def remove_all_poses(self) -> None:
        if self.nav is not None:
            n = len(self.nav.poses)
            self.nav.poses.clear()
            self.nav.pose_frames.clear()
            if getattr(self.w, "playback_bar", None) is not None:
                self.w.playback_bar.strip.reload()
            self.message(f"Removed {n} stored pose{'s' if n != 1 else ''}")

    def rotomation(self) -> "RotomationEditor":
        ed = getattr(self, "_roto", None)
        if ed is None:
            ed = self._roto = RotomationEditor(self)
        else:
            ed.fill()
        ed.d.show()
        ed.d.raise_()
        return ed

    def remove_calc_status(self) -> None:
        pts = [p for p in self.mt.ctl.selected_points() if p.solved]
        if not pts:
            self.message("Remove Point Calc Status: select calculated points first.")
            return
        self.w.session.batch("Remove point calc status", [SetResult(p.id, "solved", False) for p in pts])

    def project_multi(self, survey: bool = True) -> int:
        """Project Points on 3D Models using multiple Frames: the hits of each
        point's camera ray on every tracked frame, averaged."""
        from rexjaw.core.geometry import point_project

        models = self.models
        cam = self.camera()
        if models is None or cam is None or not xform.has_motion(cam):
            self.message("Project Points (multiple frames): calc the camera first.")
            return 0
        ids, meshes = models.targets()
        if not ids or not meshes:
            self.message("Project Points (multiple frames): needs tracked points and a 3D model.")
            return 0
        cmds, missed = point_project.project_multi_commands(self.project, cam, meshes, ids, survey,
                                                            *self.ctx.plate_size(cam))
        n = len(ids) - len(missed)
        if cmds:
            self.w.session.batch("Project points on 3D models (multiple frames)", cmds)
        self.message(f"Projected {n} of {len(ids)} points over their tracked frames"
                     + (f"; {len(missed)} never hit a model." if missed else "."))
        return n

    def object_z_distance(self, distance: float | None = None) -> bool:
        """Object PGroup Z Distance Tool: set how far the current object point
        group is from the camera at this frame. The group is scaled about the
        camera, so it looks the same through it on every frame."""
        g, cam = self.mt.ctl.target_group(), self.camera()
        if g is None or g.kind != "object" or cam is None or not xform.has_motion(cam):
            self.message("Object PGroup Z Distance: make an object point group current, and calc the camera.")
            return False
        f = self.mt.ctl.frame()
        z = LP.object_z_distance(self.project, cam, g, f)
        if distance is None:
            vals = self.mt._form("Object PGroup Z Distance",
                                 [("z", "Z Distance", "float", round(z, 4), (1e-4, 1e9))])
            if vals is None:
                return False
            distance = float(vals["z"])
        if z <= 1e-9 or distance <= 0:
            self.message("Object PGroup Z Distance: the group must be in front of the camera.")
            return False
        cmds = LP.object_z_scale_commands(self.project, cam, g, distance / z)
        if cmds:
            self.w.session.batch("Object point group z distance", cmds)
        return bool(cmds)

    def toggle_survey(self) -> int:
        from rexjaw.core.geometry.model_tools import toggle_survey_cmds

        meshes = self.ctx.selected_meshes() if self.ctx is not None else []
        if not meshes:
            self.message("Toggle 3D Model Survey Mode: select 3D models first.")
            return 0
        self.w.session.batch("Toggle 3D model survey mode", toggle_survey_cmds(self.project, meshes))
        on = sum(1 for m in meshes if m.survey)
        self.message(f"{on} of {len(meshes)} model(s) now contain survey data")
        return len(meshes)

    def move_to_poses(self) -> int:
        """Transform 3D Camera/Object Move to Poses: the current camera's and
        every object point group's pose at this frame are stored (Recall Pose
        puts them back)."""
        cam, nav = self.camera(), self.nav
        if cam is None or nav is None:
            return 0
        f = nav.frame()
        nav.poses[cam.id] = T.camera_to_world(cam, f)
        n = 1
        for g in self.project.groups:
            if g.kind == "object":
                nav.poses[g.id] = T.group_to_world(self.project, g, f)
                n += 1
        self.message(f"Stored {n} pose{'s' if n != 1 else ''} (frame {f})")
        return n

    def match_all(self, ask: bool = True, lineup_only: bool | None = None) -> int:
        """Match Frame on every frame of the camera that has surveyed points
        tracked (each frame keyed on its own). Returns the frames matched."""
        cam, nav = self.camera(), self.nav
        if cam is None or nav is None:
            return 0
        frames = range(int(cam.first_frame), int(cam.last_frame) + 1)
        prev_kinds = nav.survey_kinds
        if ask:
            box = QMessageBox(QMessageBox.Question, "Match Frame All",
                              f"Line the camera up on its surveyed points at each of its {len(frames)} frames?",
                              QMessageBox.NoButton, self.w)
            b_all = box.addButton("All Points", QMessageBox.YesRole)
            b_lin = box.addButton("Lineup Points Only", QMessageBox.ApplyRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(b_all)
            box.exec()
            clicked = box.clickedButton()
            if clicked not in (b_all, b_lin):
                return 0
            if lineup_only is None:
                lineup_only = clicked is b_lin
        if lineup_only is None:
            lineup_only = bool(self.o.lineup_only)
        try:
            if lineup_only:
                nav.survey_kinds = ("lineup",)
            cmds, n = [], 0
            for f in frames:
                r = nav.match_commands(f, False, whole_shot=False)
                if r is not None and r[0]:
                    cmds += r[0]
                    n += 1
        finally:
            nav.survey_kinds = prev_kinds
        if cmds:
            self.w.session.batch("Match frame all", cmds)
        self.message(f"Match Frame All: {n} of {len(frames)} frames matched")
        return n




ROTO_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")


def roto_key_cmds(group, frame: int, values) -> list:
    """Key a group's motion channels at a frame (Rotomation Editor: Set Key)."""
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.scene import Curve

    out = []
    for ch, v in zip(ROTO_CHANNELS, values):
        c = group.curves.get(ch)
        d = dict(zip((int(f) for f in c.frames), (float(x) for x in c.values))) if c is not None else {}
        d[int(frame)] = float(v)
        ks = sorted(d)
        out.append(SetCurve(group.id, ch, Curve(np.array(ks), np.array([d[k] for k in ks]))))
    return out


def roto_delete_cmds(group, frame: int) -> list:
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.scene import Curve

    out = []
    for ch in ROTO_CHANNELS:
        c = group.curves.get(ch)
        if c is None or int(frame) not in {int(f) for f in c.frames}:
            continue
        keep = [i for i, f in enumerate(c.frames) if int(f) != int(frame)]
        out.append(SetCurve(group.id, ch, Curve(np.asarray(c.frames)[keep], np.asarray(c.values)[keep])
                            if keep else None))
    return out


class RotomationEditor:
    """Rotomation Editor: an object point group's position and rotation at
    the current frame, typed in and keyed; previous / next key."""

    def __init__(self, win: "LineupWindow"):
        from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                                       QPushButton)

        self.win = win
        self.d = d = QDialog(win.w)
        d.setWindowTitle("Rotomation Editor")
        f = QFormLayout(d)
        self.group = QComboBox()
        f.addRow("Point Group", self.group)
        self.boxes = []
        for ch, text in zip(ROTO_CHANNELS, ("Position X", "Position Y", "Position Z", "Rotation X", "Rotation Y",
                                            "Rotation Z")):
            b = QDoubleSpinBox()
            b.setRange(-1e7, 1e7)
            b.setDecimals(4)
            f.addRow(text, b)
            self.boxes.append(b)
        row = QHBoxLayout()
        for text, slot in (("<< Key", lambda: self.jump(-1)), ("Set Key", self.set_key),
                           ("Delete Key", self.delete_key), ("Key >>", lambda: self.jump(1))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        f.addRow(row)
        self.group.currentIndexChanged.connect(lambda _i: self.load())
        win.w.playback.frame_changed.connect(lambda _f: self.load() if d.isVisible() else None)
        self.fill()

    def fill(self) -> None:
        self.group.blockSignals(True)
        self.group.clear()
        for g in self.win.w.session.project.groups:
            if g.kind == "object":
                self.group.addItem(g.name, g.id)
        self.group.blockSignals(False)
        self.load()

    def current(self):
        gid = self.group.currentData()
        return self.win.w.session.project.try_find(gid) if gid else None

    def load(self) -> None:
        g = self.current()
        f = float(self.win.w.playback.frame)
        for ch, b in zip(ROTO_CHANNELS, self.boxes):
            b.setValue(float(g.value(ch, f, 0.0)) if g is not None else 0.0)

    def set_key(self) -> None:
        g = self.current()
        if g is not None:
            self.win.w.session.batch("Rotomation key", roto_key_cmds(g, int(self.win.w.playback.frame),
                                                                     [b.value() for b in self.boxes]))

    def delete_key(self) -> None:
        g = self.current()
        cmds = roto_delete_cmds(g, int(self.win.w.playback.frame)) if g is not None else []
        if cmds:
            self.win.w.session.batch("Delete rotomation key", cmds)
            self.load()

    def jump(self, d: int) -> None:
        g = self.current()
        if g is None:
            return
        keys = sorted({int(k) for ch in ROTO_CHANNELS if g.curves.get(ch) is not None for k in g.curves[ch].frames})
        f = int(self.win.w.playback.frame)
        nxt = [k for k in keys if (k > f if d > 0 else k < f)]
        if nxt:
            self.win.w.playback.seek(nxt[0] if d > 0 else nxt[-1])


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    lu = LineupWindow(window, mt)
    window.lineup_window = lu
    return lu
