"""3DE's Manual Tracking window (F2): the plate view's own menus, button
columns and display options, entry for entry as 3DEqualizer4 has them.

The plate view's header in the tracking environments (Default, Basic,
Tracking Only, Timeline) holds exactly 3DE's menus: the window's name (its
control sets), Edit, View, Options, Config and the orange Tracking menu. The
orange entries are the ones 3DE runs as bundled Python scripts; RexJaw does
them in its own code. An entry RexJaw cannot do yet stays in its place,
greyed out, with "Not in RexJaw yet" as its tooltip (``PENDING``), so the
menus and buttons keep 3DE's layout.

Display options live in ``ManualTracking.o`` (``MTOptions``); the point overlay
(track_overlay.py) reads them, and ``draw`` adds the FOV, the crop mask, the
overlay grid, back-projected 3D points and motion vectors.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QActionGroup, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QInputDialog, QLineEdit, QMenu, QMessageBox, QVBoxLayout)

from rexjaw.core.commands import AddNode, RemoveNode, SetAttr, SetLocked
from rexjaw.core.scene import Point, Track2D, point_color
from rexjaw.core.track import data as D
from rexjaw.ui import theme
from rexjaw.ui.control_window import NOT_YET, ControlWindow  # noqa: F401  (NOT_YET: used by tests)

TRACKING_ENVS = ("Default", "Tracking", "Tracking Only", "Timeline")

# the window name's menu: 3DE's control sets of the main display window
CONTROL_SETS = (("overview", "Overview Controls", "env.overview"),
                ("manual_tracking", "Manual Tracking Controls", "env.tracking"),
                ("distortion_grid", "Distortion Grid Controls", "env.lens"),
                ("autotracking", "Autotracking Controls", "env.autotracking"),
                ("lineup", "Lineup Controls", "env.lineup"),
                ("orientation", "3D Orientation Controls", "env.orientation"))
ENV_CONTROL_SET = {"Overview": "overview", "Lens": "distortion_grid", "Lineup": "lineup", "Autotracking": "autotracking",
                   "Orientation": "orientation", **{e: "manual_tracking" for e in TRACKING_ENVS}}

GRID_COLORS = (("red", "Red", (225, 55, 45)), ("green", "Green", (60, 200, 80)), ("blue", "Blue", (70, 120, 240)),
               ("yellow", "Yellow", (235, 210, 60)), ("black", "Black", (0, 0, 0)),
               ("gray", "Gray", (150, 150, 150)), ("purple", "Purple", (170, 80, 200)),
               ("cyan", "Cyan", (60, 210, 220)), ("light_red", "Light Red", (255, 140, 130)),
               ("light_green", "Light Green", (150, 240, 150)), ("light_blue", "Light Blue", (150, 190, 255)))
NUDGE = (("north", "North", (0, -1)), ("south", "South", (0, 1)), ("east", "East", (1, 0)), ("west", "West", (-1, 0)),
         ("north_east", "North East", (1, -1)), ("north_west", "North West", (-1, -1)),
         ("south_east", "South East", (1, 1)), ("south_west", "South West", (-1, 1)))
# the number pad, laid out like the directions (8 up, 2 down, ...); the second
# key is the same pad key with Num Lock off
NUDGE_KEYS = {"north": ("Num+8", "Num+Up"), "south": ("Num+2", "Num+Down"), "east": ("Num+6", "Num+Right"),
              "west": ("Num+4", "Num+Left"), "north_east": ("Num+9", "Num+PgUp"),
              "north_west": ("Num+7", "Num+Home"), "south_east": ("Num+3", "Num+PgDown"),
              "south_west": ("Num+1", "Num+End")}
GRID_STEP_DEG = 2.0       # Rotate / Shear Grid: one press


def fov_label(project, cam, frame, width: int, height: int) -> str:
    """3DE's text on the FOV lines: size, [CAMERA], focal length."""
    from rexjaw.core.geometry import xform

    try:
        focal = xform.focal_mm(cam, xform.lens_of(project, cam), float(frame))
    except Exception:       # no lens yet
        focal = None
    tail = f", {focal:.2f} mm" if focal else ""
    return f"{int(width)} x {int(height)}, [{cam.name.upper()}]{tail}"


@dataclass
class MTOptions:
    """The Manual Tracking window's toggles (View and Options menus, side buttons)."""

    show_fov: bool = False
    rshutter: bool = False             # View > Show Rolling Shutter/Time Shift
    ictrl_boxes: bool = False          # Options > Apply ICtrls to Tracking Boxes Only
    show_fov_mask: bool = False
    curves: str = "short"              # Show Tracking Curves: none | short (+/- 10 frames) | long
    motion_vectors: bool = False
    invalid_points: bool = False
    infos: str = "selected"            # Show Point Infos: all | selected | none
    info_deviation: bool = True        # Configure Point Infos
    info_names: bool = True
    info_keyframe: bool = False
    info_survey: bool = False
    info_weight: bool = False
    visualize_tracking: bool = False
    points3d: str = "none"             # Show 3D Points: none | undistorted | distorted
    perspective3d: bool = False
    tracked3d_only: bool = False
    tracking_boxes: bool = True
    show_points: str = "current"       # Show Points: all_groups | current | selected
    grid: bool = False                 # Overlay Grid
    circle: bool = False
    snap_grid: bool = False
    aim_grid: bool = False
    aim_point: str = ""
    grid_lines: int = 4                # lines either side of the centre
    grid_rot: float = 0.0              # degrees
    grid_shear: float = 0.0            # degrees
    grid_color: str = "yellow"
    auto_center: str = "off"           # off | 2d | 3d | box
    force_center_3d: bool = False
    track_points: str = "selected"     # Track Points: obsolete (All Obsolete Ones) | selected
    extrapolate: str = "current"       # Extrapolate Tracking Position: current | neighbors
    gauge_auto: bool = False           # Gauge Markers Automatically (marker / corner points snap when put down)
    images_dragging: bool = True       # View > Show Images While Dragging
    fast: bool = False
    full_frame: bool = False
    nudge_px: float = 1.0


def obsolete_frames(project, point_id: str, camera_id: str) -> set[int]:
    """Frames of a point's 2D curve declared obsolete (Edit > Set Curve > Obsolete)."""
    return {int(f) for f in D.track_extra(project).get("obsolete", {}).get(point_id, {}).get(camera_id, [])}


def _set_obsolete_cmd(project, point_id: str, camera_id: str, frames) -> D.SetTrackExtra:
    cur = dict(D.track_extra(project).get("obsolete", {}).get(point_id, {}))
    if len(frames):
        cur[camera_id] = sorted(int(f) for f in frames)
    else:
        cur.pop(camera_id, None)
    return D.SetTrackExtra(("obsolete", point_id), cur or None, "Set curve")


def merged_track(tracks: list[Track2D]) -> Track2D:
    """One curve from several (Merge Points): a keyed position wins, else the
    mean of the valid ones; frames nobody has valid stay invalid."""
    frames = np.unique(np.concatenate([t.frames for t in tracks])) if tracks else np.zeros(0, np.int32)
    xy = np.zeros((len(frames), 2))
    valid = np.zeros(len(frames), bool)
    keyed = np.zeros(len(frames), bool)
    for i, f in enumerate(frames):
        rows = []
        for t in tracks:
            j = int(np.searchsorted(t.frames, f))
            if j < len(t.frames) and t.frames[j] == f:
                rows.append((t.xy[j], bool(t.valid[j]), bool(t.keyed[j])))
        key = [r for r in rows if r[2]]
        ok = [r for r in rows if r[1]]
        if key:
            xy[i], valid[i], keyed[i] = key[0][0], True, True
        elif ok:
            xy[i], valid[i] = np.mean([r[0] for r in ok], 0), True
        else:
            xy[i] = rows[0][0]
    return Track2D(frames, xy, valid, keyed)


class ManualTracking(ControlWindow):
    """State, actions, menus and overlay of the Manual Tracking window.

    It also draws the overlays shared by 3DE's other plate windows (Lineup:
    FOV, 3D points, motion vectors, Auto Center, Full Frame): ``windows`` maps
    an environment to the window shown there, ``opts`` is its options."""

    title = "Manual Tracking"

    def __init__(self, window, ctl):
        super().__init__(window, MTOptions())
        self.ctl = ctl
        self.windows: dict[str, ControlWindow] = {e: self for e in TRACKING_ENVS}
        self._fitting = False
        ctl.mt = self
        ctl.center_hook = self._center
        self._register()
        self.menus = self._build_menus()
        self.title_menu = self._build_title_menu()
        window.viewport.overlays.append(self.draw)
        window.viewport.installEventFilter(self)
        ctl.run_finished.connect(self._run_finished)
        window.environment_changed.connect(self._environment_changed)
        self._apply_curves()

    # ---------------------------------------------------------------- context

    @property
    def project(self):
        return self.w.session.project

    @property
    def active(self) -> ControlWindow | None:
        """The 3DE plate window of the current environment (None: none there)."""
        return self.windows.get(getattr(self.w, "environment", ""))

    @property
    def opts(self):
        """Options of the active plate window."""
        win = self.active
        return win.o if win is not None and isinstance(win.o, MTOptions) else None

    def _points(self) -> list[Point]:
        return self.ctl.selected_points()

    def _need(self, n: int, what: str) -> list[Point] | None:
        pts = self.ctl.editable(self._points())
        if len(pts) < n:
            self.ctl.message(f"{what}: select {'a point' if n == 1 else f'{n} points'} first.")
            return None
        return pts

    def _changed(self) -> None:
        self.w.viewport.update()
        self.ctl.state_changed.emit()

    # -------------------------------------------------------------- actions

    def _sync_checks(self) -> None:
        super()._sync_checks()
        o, a = self.o, self.reg.actions
        tc = a.get("track.center_2d")
        if tc is not None and tc.isChecked() != (o.auto_center == "2d"):
            tc.blockSignals(True)
            tc.setChecked(o.auto_center == "2d")
            tc.blockSignals(False)
        ff = a.get("mt.full_frame")
        if ff is not None and ff.isChecked() != o.full_frame:
            ff.setChecked(o.full_frame)

    def _register(self) -> None:
        ctl, o = self.ctl, self.o
        self.controls = QActionGroup(self)
        for key, text, env in CONTROL_SETS:
            act = self._add(f"mt.controls.{key}", text,
                            lambda _=False, k=key, e=env: self._activate_control(k, e),
                            checkable=True)
            self.controls.addAction(act)
        self.reg.actions["mt.controls.manual_tracking"].setChecked(True)

        # Edit
        self._add("mt.set_obsolete", "Obsolete", lambda: self.set_curve(True))
        self._add("mt.set_tracked", "Tracked", lambda: self.set_curve(False))
        self._add("mt.merge_points", "Merge Points", self.merge_points)
        self._add("mt.swap_curves", "Swap Curves", self.swap_curves)
        self._add("mt.sync_areas", "Synchronize Tracking Areas", self.sync_areas)
        self._add("mt.default_area", "Set Default Tracking Area Size", self.default_area)
        self._add("mt.reset_fov", "Reset FOV", self.reset_fov)
        s = dict(script=True)
        self._add("mt.lens_distortion", "Apply/Remove Lens Distortion", self.lens_distortion, **s)
        self._add("mt.llc_to_regular", "Convert Long-Lat Conversion to Regular", lambda: self.llc_convert(True), **s)
        self._add("mt.regular_to_llc", "Convert Regular to Long-Lat Conversion", lambda: self.llc_convert(False),
                  **s)
        for k, text in (("auto_extend", "Auto Extend"), ("buffer", "Buffer Track"), ("create_key", "Create Key"),
                        ("deform", "Deform Track"), ("import_keys", "Import Keys"), ("remove_key", "Remove Key"),
                        ("restore", "Restore Track")):
            self._add(f"mt.deform.{k}", text, lambda k=k: self.deform_track(k), **s)
        self._add("mt.deform_tool", "Deform Track Tool...", self.deform_tool, **s)
        self._add("mt.point_defaults", "Define Point Defaults...", self.point_defaults, **s)
        self._add("mt.distortion_values", "Display Distortion Values...", self.distortion_values, **s)
        self._add("mt.edit_tracks", "Edit 2D Tracks Tool...", self.edit_tracks, **s)
        self._add("mt.anim_img_ctrls", "Image Controls Animation Tool...", self.anim_img_ctrls, **s)
        self._add("mt.insert_track", "Insert Track", self.insert_track, **s)
        self._add("mt.toggle_lock", "Toggle Lock Selected Points Only", self.toggle_lock, **s)
        self._add("mt.unlock_all", "Unlock All Points...", self.unlock_all, **s)
        for k, text, d in NUDGE:
            self._add(f"mt.nudge.{k}", f"Nudge Point {text}", lambda d=d: self.nudge(*d), key=NUDGE_KEYS[k][0], **s)
            self.reg.alias(f"mt.nudge.{k}", NUDGE_KEYS[k][1])
        self._add("mt.nudge_settings", "Nudge Tool Settings...", self.nudge_settings, **s)
        self._add("mt.push_points", "Push Points Tool...", self.push_points_tool, **s)
        self._add("mt.reel_in", "Reel in Points...", self.reel_in, **s)
        self._add("mt.reel_in_frame", "Reel in Points Current Frame", self.reel_in_frame, **s)
        self._add("mt.reverse_reel", "Reverse Reel in Points...", self.reverse_reel, **s)
        self._add("mt.reverse_curves", "Reverse Tracking Curves", self.reverse_curves, **s)
        self._add("mt.set_fov", "Set FOV...", lambda: self.edit_fov("fov"), **s)
        self._add("mt.set_fov_mask", "Set FOV Crop Mask...", lambda: self.edit_fov("fov_mask"), **s)
        self._add("mt.transform_tracks", "Transform 2D Tracks...", self.transform_tracks, **s)
        self._add("mt.select_all", "Select All", lambda: self.select_plate("all"), key="Ctrl+A")
        self._add("mt.deselect_all", "Deselect All", lambda: self.select_plate("none"), key="Ctrl+Shift+A")
        self._add("mt.invert_selection", "Invert Selection", lambda: self.select_plate("invert"), key="Ctrl+I")

        # View
        self._toggle("mt.show_fov", "Show FOV", "show_fov")
        self._toggle("mt.show_fov_mask", "Show FOV Crop Mask", "show_fov_mask")
        self._choice("mt.curves.", "curves", (("none", "None"), ("short", "+/- 10 Frames"), ("long", "All Frames")),
                     self._apply_curves)
        self._toggle("mt.motion_vectors", "Show Motion Vectors", "motion_vectors")
        self._toggle("mt.rshutter", "Show Rolling Shutter/Time Shift", "rshutter", self._changed)
        self._toggle("mt.invalid_points", "Show Invalid Points", "invalid_points")
        self._choice("mt.infos.", "infos", (("all", "All"), ("selected", "Selected"), ("none", "None")))
        for k, text in (("deviation", "Show Tracking Deviation"), ("names", "Show Point Names"),
                        ("keyframe", "Show Keyframe Status"), ("survey", "Show Survey Mode"),
                        ("weight", "Show Weight")):
            self._toggle(f"mt.info.{k}", text, f"info_{k}")
        self._toggle("mt.visualize_tracking", "Visualize Tracking Process", "visualize_tracking")
        self._choice("mt.p3d.", "points3d", (("none", "Not At All"), ("undistorted", "Without Distortion"),
                                             ("distorted", "With Distortion")))
        self._toggle("mt.p3d_perspective", "Show 3D Points Perspectively", "perspective3d")
        self._toggle("mt.p3d_tracked_only", "Show Tracked 3D Points Only", "tracked3d_only")
        self._toggle("mt.tracking_boxes", "Show Tracking Boxes", "tracking_boxes")
        self._choice("mt.points.", "show_points", (("all_groups", "Of All Pointgroups"),
                                                   ("current", "Of Current Pointgroup"),
                                                   ("selected", "Selected Points Only")))
        self._toggle("mt.images_dragging", "Show Images While Dragging", "images_dragging",
                     lambda: getattr(self.w, "_show_frame", lambda _f: None)(self.w.playback.frame))
        self._toggle("mt.grid.show", "Show Grid", "grid")
        self._toggle("mt.grid.circle", "Show Circle", "circle")
        self._toggle("mt.grid.snap", "Snap Grid to Point", "snap_grid")
        self._toggle("mt.grid.aim", "Rotate Grid To Aim Point", "aim_grid")
        self._add("mt.grid.set_aim", "Set Aim Point", self.set_aim_point)
        self._add("mt.grid.reset", "Reset Grid", self.reset_grid)
        self._add("mt.grid.up", "Scale Grid Up", lambda: self._grid(lines=1))
        self._add("mt.grid.down", "Scale Grid Down", lambda: self._grid(lines=-1))
        self._add("mt.grid.rot_cw", "Rotate Grid CW", lambda: self._grid(rot=GRID_STEP_DEG))
        self._add("mt.grid.rot_ccw", "Rotate Grid CCW", lambda: self._grid(rot=-GRID_STEP_DEG))
        self._add("mt.grid.shear_cw", "Shear Grid CW", lambda: self._grid(shear=GRID_STEP_DEG))
        self._add("mt.grid.shear_ccw", "Shear Grid CCW", lambda: self._grid(shear=-GRID_STEP_DEG))
        self._choice("mt.grid.color.", "grid_color", [(k, text) for k, text, _c in GRID_COLORS])
        self._add("mt.hide_selected", "Hide Selected Points", lambda: self.ctl.set_hidden(True), **s)
        self._add("mt.toggle_hide", "Toggle Hide Selected Points", self.toggle_hide, **s)
        self._add("mt.unhide_all", "Unhide All Points", self.ctl.show_hidden, **s)
        self._add("mt.unhide_selected", "Unhide Selected Points", lambda: self.ctl.set_hidden(False), **s)

        # Options
        self._choice("mt.center.", "auto_center", (("off", "Off"), ("2d", "2D Tracking Point"), ("3d", "3D Point"),
                                                   ("box", "Tracking Box")), self._center_changed)
        self._toggle("mt.force_center_3d", "Force Center 3D if 2D Invisible", "force_center_3d", self._center)
        self._toggle("mt.gauge_auto", "Gauge Markers Automatically", "gauge_auto")
        self._choice("mt.track_points.", "track_points", (("obsolete", "All Obsolete Ones"),
                                                          ("selected", "Only Selected Ones")))
        self._choice("mt.extrap.", "extrapolate", (("current", "Using Current Point Only"),
                                                   ("neighbors", "Using Neighboring Points")))
        self._toggle("mt.ictrl_boxes", "Apply ICtrls to Tracking Boxes Only", "ictrl_boxes",
                     lambda: self.w._toggle_image_controls() if hasattr(self.w, "_toggle_image_controls") else None)

        # Tracking (orange: 3DE's scripts)
        self._add("mt.align_explicit", "Align Point To Explicit Frame...", self.align_explicit, **s)
        self._add("mt.align_key", "Align Point To Previous/Next Keyframe", self.align_key, **s)
        self._add("mt.align_ref", "Align Point To Reference Pattern...", self.align_to_reference, **s)
        self._add("mt.marker_size", "Display Marker Size...", self.marker_size, **s)
        self._add("mt.stereo_match", "Match Point To Other Stereo Camera", self.stereo_match, **s)
        self._add("mt.stereo_track", "Track Homologous Stereo Points...", self.stereo_track, **s)

        # side buttons
        self._add("mt.track", "Track", self.track)
        self._add("mt.gauge", "Gauge Marker", self.gauge)
        self._toggle("mt.fast", "Fast", "fast", self._apply_fast)
        self._toggle("mt.full_frame", "Full Frame", "full_frame", self._full_frame_changed)
        self._add("mt.chroma_reset", "Reset (Chroma Key)", self.chroma_reset)
        self._add("mt.pick_plus", "Pick +", lambda: self.chroma_pick_mode(1), checkable=True)
        self._add("mt.pick_minus", "Pick -", lambda: self.chroma_pick_mode(-1), checkable=True)
        tc = self.reg.actions.get("track.center_2d")
        if tc is not None:
            tc.toggled.connect(lambda on: self._set("auto_center", "2d" if on else
                                                    ("off" if self.o.auto_center == "2d" else self.o.auto_center),
                                                    self._center_changed))

    # ---------------------------------------------------------------- menus

    def _build_menus(self) -> list[QMenu]:
        P = self._proxy
        edit = self._menu("Edit", [
            P("Undo Point Editing", "edit.undo"), P("Redo Point Editing", "edit.redo"), None,
            ("Delete Curve", ["track.delete_curve", "track.cut_after", "track.cut_before"]),
            ("Set Curve", ["mt.set_obsolete", "mt.set_tracked"]),
            "mt.merge_points", "mt.swap_curves", P("Remove Keyframe", "track.delete_key"), None,
            "mt.sync_areas", "mt.default_area", "mt.reset_fov", None,
            "mt.lens_distortion", "mt.llc_to_regular", "mt.regular_to_llc",
            ("Deform Track", ["mt.deform_tool", None] + [f"mt.deform.{k}" for k in (
                "auto_extend", "buffer", "create_key", "deform", "import_keys", "remove_key", "restore")], True),
            "mt.point_defaults", "mt.distortion_values", "mt.edit_tracks", "mt.anim_img_ctrls",
            ("Insert Track", ["mt.insert_track"], True),
            ("Lock 2D Curve", ["mt.toggle_lock", "mt.unlock_all"], True),
            ("Nudge Tool", ["mt.nudge_settings", None] + [f"mt.nudge.{k}" for k, _t, _d in NUDGE], True),
            "mt.push_points", "mt.reel_in", "mt.reel_in_frame", "mt.reverse_reel", "mt.reverse_curves",
            "mt.set_fov", "mt.set_fov_mask", "mt.transform_tracks", None,
            "mt.select_all", "mt.deselect_all", "mt.invert_selection"])
        view = self._menu("View", [
            "mt.show_fov", "mt.show_fov_mask",
            ("Show Tracking Curves", ["mt.curves.none", "mt.curves.short", "mt.curves.long"]),
            "mt.motion_vectors", "mt.rshutter", "mt.invalid_points",
            ("Show Point Infos", ["mt.infos.all", "mt.infos.selected", "mt.infos.none"]),
            ("Configure Point Infos", [f"mt.info.{k}" for k in ("deviation", "names", "keyframe", "survey", "weight")]),
            "mt.visualize_tracking",
            ("Show 3D Points", ["mt.p3d.none", "mt.p3d.undistorted", "mt.p3d.distorted"]),
            "mt.p3d_perspective", "mt.p3d_tracked_only", "mt.tracking_boxes",
            ("Show Points", ["mt.points.all_groups", "mt.points.current", "mt.points.selected"]),
            "mt.images_dragging",
            ("Overlay Grid", ["mt.grid.show", "mt.grid.circle", "mt.grid.snap", "mt.grid.aim", None,
                              "mt.grid.set_aim", "mt.grid.reset", None, "mt.grid.up", "mt.grid.down",
                              "mt.grid.rot_cw", "mt.grid.rot_ccw", "mt.grid.shear_cw", "mt.grid.shear_ccw", None,
                              ("Grid Color", [f"mt.grid.color.{k}" for k, _t, _c in GRID_COLORS])]),
            None, "mt.hide_selected", "mt.toggle_hide", "mt.unhide_all", "mt.unhide_selected"])
        options = self._menu("Options", [
            ("Auto Center", ["mt.center.off", "mt.center.2d", "mt.center.3d"]),
            "mt.force_center_3d", "mt.gauge_auto",
            ("Track Points", ["mt.track_points.obsolete", "mt.track_points.selected"]),
            ("Extrapolate Tracking Position", ["mt.extrap.current", "mt.extrap.neighbors"]),
            P("Enable Image Controls", "view.image_controls"), "mt.ictrl_boxes"])
        tracking = self._menu("Tracking", ["mt.align_explicit", "mt.align_key", "mt.align_ref", "mt.marker_size",
                                           "mt.stereo_match", "mt.stereo_track"], script=True)
        self.edit_menu, self.view_menu, self.options_menu, self.tracking_menu = edit, view, options, tracking
        return [edit, view, options, tracking]

    def _activate_control(self, key: str, env: str) -> None:
        target_kind = "perspective" if key == "orientation" else "2d"
        area = getattr(self.w, "view_area", None)
        idx = getattr(area, "_title_pane", None) if area is not None else None
        act = self.reg.actions.get(env)
        if area is not None and area.layout_name != "single" and idx is not None:
            prev_layout = area.layout_name
            prev_kinds = [p.kind for p in area.panes]
            if act is not None:
                act.trigger()
            area.set_layout(prev_layout)
            for i, k in enumerate(prev_kinds):
                area.panes[i].kind = target_kind if i == idx else k
            area.active = idx
            area.apply()
            area.pane_changed.emit(idx, target_kind)
            return
        if act is not None:
            act.trigger()

    def _build_title_menu(self) -> QMenu:
        return self._menu("Manual Tracking", [f"mt.controls.{k}" for k, _t, _e in CONTROL_SETS])

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Config  Tracking (orange)."""
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
        return [self.edit_menu, self.view_menu, self.options_menu] + ([cfg] if cfg else []) + [self.tracking_menu]

    def _environment_changed(self, name: str) -> None:
        key = ENV_CONTROL_SET.get(name)
        act = self.reg.actions.get(f"mt.controls.{key}") if key else None
        if act is not None:
            act.setChecked(True)
        o = self.opts
        self.ctl.center_2d = o is not None and getattr(o, "auto_center", "off") == "2d"
        self._apply_curves()

    # ------------------------------------------------------------- Edit menu

    def select_plate(self, mode: str) -> None:
        ctl = self.ctl
        if self.w.viewport.tool is ctl.mask_tool:
            mt = ctl.mask_tool
            all_ids = list(mt.masks())
            if mode == "all":
                mt.selected = set(all_ids)
            elif mode == "none":
                mt.selected, mt.cv_sel = set(), set()
            else:
                mt.selected = {i for i in all_ids if i not in mt.selected}
                mt.cv_sel = {(m, k) for (m, k) in mt.cv_sel if m in mt.selected}
            ctl.state_changed.emit()
            return
        all_pts = [p.id for p in self.project.points() if not D.is_hidden(self.project, p.id)]
        if mode == "all":
            ctl.select(all_pts)
        elif mode == "none":
            ctl.select([])
        else:
            cur = {p.id for p in ctl.selected_points()}
            ctl.select([i for i in all_pts if i not in cur])

    def set_curve(self, obsolete: bool) -> None:
        pts = self._need(1, "Set Curve")
        cam = self.ctl.camera()
        if not pts or cam is None:
            return
        cmds = []
        for p in pts:
            t = p.tracks.get(cam.id)
            if t is None or not len(t.frames):
                continue
            frames = t.frames[t.valid & ~t.keyed] if obsolete else []
            cmds.append(_set_obsolete_cmd(self.project, p.id, cam.id, frames))
        self.ctl.batch("Set curve obsolete" if obsolete else "Set curve tracked", cmds)
        self._changed()

    def merge_points(self) -> None:
        pts = self._need(2, "Merge Points")
        if not pts:
            return
        proj = self.project
        first = pts[0]
        group = proj.group_of(first.id)
        new = Point(name=proj.unique_name("point", first.name))
        new.color = first.color
        cmds = [AddNode(new, group.id)]
        cams = sorted({c for p in pts for c in p.tracks})
        for cid in cams:
            t = merged_track([p.tracks[cid] for p in pts if cid in p.tracks])
            cmds += D.track_edit_cmds(proj, new, cid, t, None, "Merge points")
        over = D.point_overrides(proj, first.id)
        if over:
            cmds.append(D.SetTrackExtra(("points", new.id), over))
        cmds += [RemoveNode(p.id) for p in pts]
        self.ctl.batch("Merge points", cmds)
        self.ctl.select([new.id])

    def swap_curves(self) -> None:
        pts = self._need(2, "Swap Curves")
        cam = self.ctl.camera()
        if not pts or cam is None:
            return
        if len(pts) != 2:
            self.ctl.message("Swap Curves: select exactly two points.")
            return
        a, b = pts
        ta, tb = D.track_of(a, cam.id), D.track_of(b, cam.id)
        qa, qb = D.quality_curve(a, cam.id), D.quality_curve(b, cam.id)
        self.ctl.batch("Swap curves", D.track_edit_cmds(self.project, a, cam.id, tb, qb, "Swap curves")
                       + D.track_edit_cmds(self.project, b, cam.id, ta, qa, "Swap curves"))

    def sync_areas(self) -> None:
        if self._need(1, "Synchronize Tracking Areas"):
            self.ctl.message("A RexJaw point has one tracking area for its whole curve: "
                             "every keyframe already uses the same area.")

    def default_area(self) -> None:
        p = self.ctl.current_point()
        if p is None:
            self.ctl.message("Set Default Tracking Area Size: select a point first.")
            return
        s = D.settings_for(self.project, p.id)
        self.w.session.run(D.set_default_settings_cmd(self.project, pattern_w=s.pattern_w, pattern_h=s.pattern_h,
                                                      search_w=s.search_w, search_h=s.search_h))
        self.ctl.message(f"New points get {s.pattern_w:.0f} x {s.pattern_h:.0f} px patterns "
                         f"in {s.search_w:.0f} x {s.search_h:.0f} px search areas.")

    # FOV: (x0, x1, y0, y1) in parts of the plate (0..1, y down), per camera
    def fov(self, which: str = "fov", camera_id: str | None = None) -> tuple[float, float, float, float]:
        cid = camera_id or self.ctl.camera_id
        v = D.track_extra(self.project).get(which, {}).get(cid)
        return tuple(float(x) for x in v) if v else (0.0, 1.0, 0.0, 1.0)

    def set_fov(self, rect, which: str = "fov") -> None:
        cam = self.ctl.camera()
        if cam is None:
            return
        x0, x1, y0, y1 = (float(v) for v in rect)
        full = (x0, x1, y0, y1) == (0.0, 1.0, 0.0, 1.0)
        val = None if full else [min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)]
        self.w.session.run(D.SetTrackExtra((which, cam.id), val, "Set FOV"))
        self._changed()

    def reset_fov(self) -> None:
        self.set_fov((0.0, 1.0, 0.0, 1.0))

    def edit_fov(self, which: str) -> None:
        size = self.ctl.plate_size()
        cam = self.ctl.camera()
        if cam is None:
            self.ctl.message("Add a camera first.")
            return
        w, h = size or (cam.width or 1, cam.height or 1)
        x0, x1, y0, y1 = self.fov(which)
        dlg = QDialog(self.w)
        dlg.setWindowTitle("Set FOV Crop Mask" if which == "fov_mask" else "Set FOV")
        form = QFormLayout(dlg)
        boxes = []
        for label, v, top in (("Left (px)", x0 * w, w), ("Right (px)", x1 * w, w),
                              ("Top (px)", y0 * h, h), ("Bottom (px)", y1 * h, h)):
            b = QDoubleSpinBox()
            b.setRange(0.0, float(top))
            b.setDecimals(1)
            b.setValue(v)
            form.addRow(label, b)
            boxes.append(b)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() == QDialog.Accepted:
            v = [b.value() for b in boxes]
            self.set_fov((v[0] / w, v[1] / w, v[2] / h, v[3] / h), which)
            if which == "fov_mask" and not self.o.show_fov_mask:
                self.reg.actions["mt.show_fov_mask"].trigger()

    def lens_distortion(self, apply: bool | None = None) -> None:
        """Apply/Remove Lens Distortion: move the selected points' 2D curves into
        (apply) or out of (remove) the lens distortion of the current camera."""
        from rexjaw.core import lens as lensmod
        from rexjaw.core.geometry import xform as X

        pts = self._need(1, "Apply/Remove Lens Distortion")
        cam = self.ctl.camera()
        if not pts or cam is None:
            return
        lens = X.lens_of(self.project, cam)
        if lens is None or getattr(lens, "model", "none") in ("", "none"):
            self.ctl.message("The camera's lens has no distortion.")
            return
        if apply is None:
            box = QMessageBox(QMessageBox.Question, "Apply/Remove Lens Distortion",
                              "Change the 2D curves of the selected points on this camera:", parent=self.w)
            b_apply = box.addButton("Apply Distortion", QMessageBox.AcceptRole)
            b_remove = box.addButton("Remove Distortion", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() not in (b_apply, b_remove):
                return
            apply = box.clickedButton() is b_apply
        w, h = X.plate_size(self.project, cam)
        fn = lensmod.distort if apply else lensmod.undistort
        cmds = []
        for p in pts:
            t = D.track_of(p, cam.id)
            if not len(t.frames):
                continue
            for i, f in enumerate(t.frames):
                t.xy[i] = np.asarray(fn(cam, lens, float(f), t.xy[i:i + 1], w, h)).reshape(2)
            cmds += D.track_edit_cmds(self.project, p, cam.id, t, None, "Lens distortion")
        self.ctl.batch("Apply lens distortion" if apply else "Remove lens distortion", cmds)

    def point_defaults(self) -> None:
        """Define Point Defaults: the tracking settings new points start with."""
        s = D.default_settings(self.project)
        dlg = QDialog(self.w)
        dlg.setWindowTitle("Define Point Defaults")
        form = QFormLayout(dlg)
        mode = QComboBox()
        for m in D.MODES:
            mode.addItem(m.capitalize(), m)
        mode.setCurrentIndex(max(0, mode.findData(s.mode)))
        form.addRow("Tracking mode", mode)
        boxes = {}
        for name, label in (("pattern_w", "Pattern width (px)"), ("pattern_h", "Pattern height (px)"),
                            ("search_w", "Search width (px)"), ("search_h", "Search height (px)")):
            b = QDoubleSpinBox()
            b.setRange(5.0, 2000.0)
            b.setDecimals(0)
            b.setValue(getattr(s, name))
            form.addRow(label, b)
            boxes[name] = b
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() == QDialog.Accepted:
            self.w.session.run(D.set_default_settings_cmd(self.project, mode=mode.currentData(),
                                                          **{k: b.value() for k, b in boxes.items()}))

    def distortion_values(self) -> None:
        from rexjaw.core.geometry import xform as X

        p = self.ctl.current_point()
        cam = self.ctl.camera()
        t = p.tracks.get(cam.id) if p is not None and cam is not None else None
        xy = t.at(self.ctl.frame) if t is not None else None
        if xy is None:
            self.ctl.message("Display Distortion Values: select a point tracked on this frame.")
            return
        view = X.camera_view(self.project, cam, self.ctl.frame)
        u = view.undistort(np.array([xy]))[0]
        d = float(np.hypot(*(u - np.array(xy))))
        QMessageBox.information(self.w, "Display Distortion Values",
                                f"{p.name}, frame {self.ctl.frame}\n\n"
                                f"Distorted:    {xy[0]:.3f}, {xy[1]:.3f} px\n"
                                f"Undistorted:  {u[0]:.3f}, {u[1]:.3f} px\n"
                                f"Distortion:   {d:.3f} px")

    def toggle_lock(self) -> None:
        pts = self._points()
        if not pts:
            self.ctl.message("Toggle Lock: select points first.")
            return
        self.ctl.batch("Toggle lock", [SetLocked(p.id, [D.LOCK_CHANNEL], not D.is_locked(p)) for p in pts])

    def unlock_all(self, ask: bool = True) -> None:
        locked = [p for p in self.project.points() if D.is_locked(p)]
        if not locked:
            self.ctl.message("No point is locked.")
            return
        if ask and QMessageBox.question(self.w, "Unlock All Points",
                                        f"Unlock the 2D curves of all {len(locked)} locked points?") \
                != QMessageBox.Yes:
            return
        self.ctl.batch("Unlock all points", [SetLocked(p.id, [D.LOCK_CHANNEL], False) for p in locked])

    def nudge(self, dx: int, dy: int) -> None:
        cam = self.ctl.camera()
        pts = self._need(1, "Nudge Point")
        if not pts or cam is None:
            return
        step, f, cmds = self.o.nudge_px, self.ctl.frame, []
        for p in pts:
            t = p.tracks.get(cam.id)
            xy = t.at(f) if t is not None else None
            if xy is not None:
                cmds += D.set_key_cmds(self.project, p, cam.id, f, (xy[0] + dx * step, xy[1] + dy * step), "Nudge")
        if not cmds:
            self.ctl.message(f"Nudge Point: the selected point{'s have' if len(pts) > 1 else ' has'} "
                             f"no position on frame {f}. Click on the plate to put it down first.")
            return
        self.ctl.batch("Nudge point", cmds)

    # ----------------------------------------------------- 3DE edit scripts

    def _form(self, title: str, rows) -> dict | None:
        """A small requester: rows are (key, label, kind, default, extra);
        kind "float" / "int" (extra = (lo, hi)), "choice" (extra = items),
        "bool", "text". Returns the values or None when cancelled."""
        d = QDialog(self.w)
        d.setWindowTitle(title)
        form = QFormLayout(d)
        get = {}
        for key, label, kind, default, extra in rows:
            if kind in ("float", "int"):
                sp = QDoubleSpinBox()
                sp.setRange(*extra)
                sp.setDecimals(3 if kind == "float" else 0)
                sp.setValue(default)
                get[key] = (lambda sp=sp, k=kind: sp.value() if k == "float" else int(round(sp.value())))
                form.addRow(label, sp)
            elif kind == "choice":
                cb = QComboBox()
                for value, text in extra:
                    cb.addItem(text, value)
                cb.setCurrentIndex(max(0, cb.findData(default)))
                get[key] = cb.currentData
                form.addRow(label, cb)
            elif kind == "bool":
                ck = QCheckBox()
                ck.setChecked(bool(default))
                get[key] = ck.isChecked
                form.addRow(label, ck)
            else:
                le = QLineEdit(str(default))
                get[key] = le.text
                form.addRow(label, le)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        form.addRow(bb)
        if d.exec() != QDialog.Accepted:
            return None
        return {k: fn() for k, fn in get.items()}

    def _cam_points(self, what: str, n: int = 1):
        pts = self._need(n, what)
        cam = self.w.active_camera()
        if pts is None or cam is None:
            return None, None
        return pts, cam

    def reverse_curves(self) -> bool:
        from rexjaw.core.track.edit_scripts import reverse_cmds

        pts, cam = self._cam_points("Reverse Tracking Curves")
        if pts is None:
            return False
        cmds = reverse_cmds(self.project, pts, cam)
        if cmds:
            self.ctl.batch("Reverse tracking curves", cmds)
        return bool(cmds)

    def reel_in(self, values: dict | None = None) -> int:
        """Reel in Points...: 2D tracks replaced by the backprojected 3D points."""
        from rexjaw.core.track.edit_scripts import reel_in_cmds

        pts, cam = self._cam_points("Reel in Points")
        if pts is None:
            return 0
        a, b = self.w.playback.first, self.w.playback.last
        if values is None:
            values = self._form("Reel in Points", (
                ("mode", "Mode of Operation", "choice", "overwrite",
                 (("overwrite", "Overwrite Existing Points"), ("new", "Create New Points"))),
                ("distort", "Apply Lens Distortion", "bool", True, None),
                ("apply", "Apply to", "choice", "tracked",
                 (("tracked", "Tracked Frames Only"), ("all", "All Frames"), ("playback", "Playback Range"),
                  ("range", "Frame Range"))),
                ("range", "Frame Range", "text", f"{cam.first_frame} {cam.last_frame}", None),
                ("crop", "Overscan Crop (%)", "float", 110.0, (100.0, 400.0))))
            if values is None:
                return 0
        apply = values.get("apply", "all")
        if apply == "playback":
            frames = range(int(a), int(b) + 1)
        elif apply == "range":
            lo, hi = (int(x) for x in str(values.get("range", "")).split()[:2])
            frames = range(lo, hi + 1)
        else:
            frames = range(cam.first_frame, cam.last_frame + 1)
        cmds, new = reel_in_cmds(self.project, pts, cam, frames, values.get("mode", "overwrite"),
                                 values.get("distort", True), values.get("crop", 110.0) / 100.0,
                                 tracked_only=apply == "tracked")
        if cmds:
            self.ctl.batch("Reel in points", cmds)
        if not cmds:
            self.ctl.message("Reel in Points: the selected points are not calculated.")
        return len(new) or sum(1 for c in cmds if c.__class__.__name__ == "SetTrack")

    # ------------------------------------------------- cross-image matching

    def _view(self, cam, frame: int):
        from rexjaw.core.track.image import FrameView

        try:
            img = self.w.plates.frame_blocking(cam, int(frame), 1)
        except Exception:
            img = None
        return None if img is None else FrameView(img, self.ctl.display_lut(cam))

    def align_to_reference(self, source: tuple[str, int] | None = None) -> bool:
        """Align Point To Reference Pattern...: the selected point at this
        frame is matched to its pattern at a keyframe of another camera
        (a sequence or a reference camera)."""
        from rexjaw.core.track import cross_match as X

        pts, cam = self._cam_points("Align Point To Reference Pattern")
        if pts is None:
            return False
        p, f = pts[0], int(self.w.playback.frame)
        keys = X.reference_keys(p, cam.id)
        if not keys:
            self.ctl.message("Align Point To Reference Pattern: the point has no keyframe in another camera.")
            return False
        if source is None:
            items = [(f"{cid}|{fr}", f"{self.project.find(cid).name}: frame {fr}") for cid, fr in keys]
            v = self._form("Align Point To Reference Pattern", (("src", "Reference", "choice", items[0][0], items),))
            if v is None:
                return False
            cid, fr = str(v["src"]).split("|")
            source = (cid, int(fr))
        ref_cam = self.project.find(source[0])
        ref_xy = p.tracks[ref_cam.id].at(int(source[1]))
        guess = p.tracks[cam.id].at(f) if cam.id in p.tracks and p.tracks[cam.id].at(f) is not None else None
        if guess is None:
            guess = X.stereo_guess(self.project, p, ref_cam, cam, f, ref_xy)
        src, dst = self._view(ref_cam, int(source[1])), self._view(cam, f)
        if src is None or dst is None or ref_xy is None:
            self.ctl.message("Align Point To Reference Pattern: footage missing.")
            return False
        st = X.match_into(self.project, p.id, cam, src, ref_xy, dst, guess)
        if st is None:
            self.ctl.message(f"Align Point To Reference Pattern: {p.name} not found near its position.")
            return False
        self.ctl.batch("Align point to reference pattern", X.key_cmds(self.project, p, cam.id, {f: st},
                                                                      "Align point to reference pattern"))
        return True

    def _partner(self, what: str):
        cam = self.w.active_camera()
        partner = self.project.try_find(getattr(cam, "stereo_partner_id", "")) if cam is not None else None
        if partner is None:
            self.ctl.message(f"{what}: the camera has no stereo partner (Attribute Editor > Camera).")
        return partner

    def stereo_match(self) -> int:
        """Match Point To Other Stereo Camera: the selected points at this
        frame, found in the other camera of the stereo pair."""
        from rexjaw.core.track import cross_match as X

        pts, cam = self._cam_points("Match Point To Other Stereo Camera")
        partner = self._partner("Match Point To Other Stereo Camera") if pts is not None else None
        if partner is None:
            return 0
        f = int(self.w.playback.frame)
        src, dst = self._view(cam, f), self._view(partner, f)
        if src is None or dst is None:
            self.ctl.message("Match Point To Other Stereo Camera: footage missing.")
            return 0
        cmds, n = [], 0
        for p in pts:
            xy = p.tracks.get(cam.id).at(f) if cam.id in p.tracks else None
            if xy is None:
                continue
            st = X.match_into(self.project, p.id, cam, src, xy, dst, X.stereo_guess(self.project, p, cam, partner, f, xy))
            if st is not None:
                cmds += X.key_cmds(self.project, p, partner.id, {f: st}, "Match point to other stereo camera")
                n += 1
        if cmds:
            self.ctl.batch("Match points to other stereo camera", cmds)
        self.ctl.message(f"Matched {n} of {len(pts)} point(s) in {partner.name}")
        return n

    def stereo_track(self) -> int:
        """Track Homologous Stereo Points...: every tracked frame of the
        selected points matched into the other stereo camera."""
        from rexjaw.core.track import cross_match as X

        pts, cam = self._cam_points("Track Homologous Stereo Points")
        partner = self._partner("Track Homologous Stereo Points") if pts is not None else None
        if partner is None:
            return 0
        cmds, n = [], 0
        for p in pts:
            t = p.tracks.get(cam.id)
            if t is None:
                continue
            res = X.track_stereo(self.project, p, cam, partner, t.frames[t.valid],
                                 lambda f: self._view(cam, f), lambda f: self._view(partner, f))
            cmds += X.key_cmds(self.project, p, partner.id, res, "Track homologous stereo points")
            n += len(res)
        if cmds:
            self.ctl.batch("Track homologous stereo points", cmds)
        self.ctl.message(f"Tracked {n} frame(s) in {partner.name}")
        return n

    def push_points(self, direction: str, factor: float = 0.01, pivot: str = "camera") -> int:
        """Push the selected survey points: away from / towards the pivot
        (the camera or the first selected point), or up / down / left /
        right in the camera's screen, by factor times their distance."""
        from rexjaw.core.track.edit_scripts import push_points_cmds

        pts, cam = self._cam_points("Push Points Tool")
        if pts is None:
            return 0
        cmds = push_points_cmds(self.project, cam, int(self.w.playback.frame), pts, direction, factor, pivot)
        if cmds:
            self.ctl.batch("Push points", cmds)
        else:
            self.ctl.message("Push Points Tool: select surveyed or calculated points.")
        return len(cmds)

    def push_points_tool(self) -> None:
        from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton

        d = QDialog(self.w)
        d.setWindowTitle("Push Points Tool")
        g = QGridLayout(d)
        factor = QDoubleSpinBox()
        factor.setRange(0.0001, 0.1)
        factor.setDecimals(4)
        factor.setSingleStep(0.001)
        factor.setValue(0.01)
        mode = QComboBox()
        mode.addItem("Camera Position", "camera")
        mode.addItem("Point Position", "point")
        for k, (text, dirn) in enumerate((("AWAY", "away"), ("TOWARDS", "towards"), ("UP", "up"),
                                          ("DOWN", "down"), ("LEFT", "left"), ("RIGHT", "right"))):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, dd=dirn: self.push_points(dd, factor.value(), mode.currentData()))
            g.addWidget(b, k // 2, k % 2)
        g.addWidget(QLabel("Push Factor"), 3, 0)
        g.addWidget(factor, 3, 1)
        g.addWidget(QLabel("Pivot Mode"), 4, 0)
        g.addWidget(mode, 4, 1)
        d.setAttribute(Qt.WA_DeleteOnClose, True)
        d.show()
        self._push_dialog = d

    def reel_in_frame(self) -> int:
        return self.reel_in({"mode": "overwrite", "distort": True, "apply": "range",
                             "range": f"{int(self.w.playback.frame)} {int(self.w.playback.frame)}", "crop": 400.0})

    def reverse_reel(self, values: dict | None = None) -> int:
        """Reverse Reel in Points...: 3D positions from the tracked rays."""
        from rexjaw.core.track.edit_scripts import reverse_reel_in_cmds

        pts, cam = self._cam_points("Reverse Reel in Points")
        if pts is None:
            return 0
        f = int(self.w.playback.frame)
        if values is None:
            values = self._form("Reverse Reel in Points", (
                ("range", "Frame Range", "text", f"{f} {f}", None),
                ("distort", "Remove Lens Distortion", "bool", True, None)))
            if values is None:
                return 0
        lo, hi = (int(x) for x in str(values["range"]).split()[:2])
        cmds, failed = reverse_reel_in_cmds(self.project, pts, cam, lo, hi, values.get("distort", True))
        if cmds:
            self.ctl.batch("Reverse reel in points", cmds)
        if failed:
            self.ctl.message("Reverse Reel in Points: no tracked frames for " + ", ".join(failed))
        return len(pts) - len(failed)

    def insert_track(self) -> bool:
        """Insert Track: the first selected point's missing frames filled from
        the second selected point's track, joined by an offset."""
        from rexjaw.core.track.edit_scripts import insert_track

        pts, cam = self._cam_points("Insert Track", 2)
        if pts is None:
            return False
        tgt, src = pts[0], pts[1]
        ts, tt = src.tracks.get(cam.id), tgt.tracks.get(cam.id)
        if ts is None:
            self.ctl.message("Insert Track: the second point has no track in this camera.")
            return False
        new = insert_track(tt if tt is not None else Track2D(), ts)
        if tt is not None and new == tt:
            return False
        self.ctl.batch("Insert track", D.track_edit_cmds(self.project, tgt, cam.id, new, label="Insert track"))
        return True

    def deform_track(self, step: str) -> bool:
        """Deform Track entries: buffer, keys, deform, auto extend, restore."""
        from rexjaw.core.track import edit_scripts as ES

        pts, cam = self._cam_points("Deform Track")
        if pts is None:
            return False
        f = int(self.w.playback.frame)
        cmds = {"buffer": lambda: ES.buffer_track_cmds(self.project, pts, cam),
                "restore": lambda: ES.restore_track_cmds(self.project, pts, cam),
                "create_key": lambda: ES.set_key_cmds(self.project, pts, cam, f),
                "remove_key": lambda: ES.remove_key_cmds(self.project, pts, cam, f),
                "import_keys": lambda: ES.import_keys_cmds(self.project, pts, cam),
                "deform": lambda: ES.deform_cmds(self.project, pts, cam),
                "auto_extend": lambda: ES.deform_cmds(self.project, pts, cam, extend=True)}[step]()
        if not cmds:
            self.ctl.message("Deform Track: use Buffer Track first, then Create Key on the frames you fixed."
                             if step != "buffer" else "Deform Track: the selected points have no track here.")
            return False
        self.ctl.batch(self.reg[f"mt.deform.{step}"].text().split("\t")[0], cmds)
        return True

    def deform_tool(self) -> "DeformTrackPanel":
        """Deform Track (the button): a small tool window with the steps in
        order - buffer the track, fix it on some frames and key them, deform."""
        pan = getattr(self, "_deform_panel", None)
        if pan is None:
            pan = self._deform_panel = DeformTrackPanel(self)
        pan.refresh()
        pan.show()
        pan.raise_()
        return pan

    def edit_tracks(self, values: dict | None = None) -> bool:
        """Edit 2D Tracks Tool...: move and/or smooth the selected tracks in a range."""
        from rexjaw.core.track.edit_scripts import edit_track

        pts, cam = self._cam_points("Edit 2D Tracks Tool")
        if pts is None:
            return False
        if values is None:
            f = int(self.w.playback.frame)
            values = self._form("Edit 2D Tracks Tool", (
                ("first", "First Frame", "int", f, (-1e7, 1e7)), ("last", "Last Frame", "int", f, (-1e7, 1e7)),
                ("dx", "Move X (px)", "float", 0.0, (-1e5, 1e5)), ("dy", "Move Y (px)", "float", 0.0, (-1e5, 1e5)),
                ("fade", "Fade In/Out (frames)", "int", 0, (0, 10000)),
                ("smooth", "Smooth (frames each side)", "int", 0, (0, 1000))))
            if values is None:
                return False
        cmds = []
        for p in pts:
            t = p.tracks.get(cam.id)
            if t is None:
                continue
            e = edit_track(t, int(values["first"]), int(values["last"]), values.get("dx", 0.0),
                           values.get("dy", 0.0), int(values.get("smooth", 0)), int(values.get("fade", 0)))
            if e != t:
                cmds += D.track_edit_cmds(self.project, p, cam.id, e, label="Edit 2D tracks")
        if cmds:
            self.ctl.batch("Edit 2D tracks", cmds)
        return bool(cmds)

    def transform_tracks(self, values: dict | None = None) -> bool:
        """Transform 2D Tracks...: move, scale and turn the selected points' 2D
        tracks (in the current camera) about the plate centre."""
        from rexjaw.core.browser_edit import transform_tracks

        pts = self._need(1, "Transform 2D Tracks")
        cam = self.w.active_camera()
        if pts is None or cam is None:
            return False
        if values is None:
            d = QDialog(self.w)
            d.setWindowTitle("Transform 2D Tracks")
            form = QFormLayout(d)
            spins = {}
            for key, label, lo, hi, val, dec in (("dx", "Offset X (px)", -1e5, 1e5, 0.0, 3),
                                                 ("dy", "Offset Y (px)", -1e5, 1e5, 0.0, 3),
                                                 ("scale", "Scale", 0.001, 1000.0, 1.0, 4),
                                                 ("angle", "Rotation (deg)", -360.0, 360.0, 0.0, 3)):
                sp = QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setDecimals(dec)
                sp.setValue(val)
                form.addRow(label, sp)
                spins[key] = sp
            bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            bb.accepted.connect(d.accept)
            bb.rejected.connect(d.reject)
            form.addRow(bb)
            if d.exec() != QDialog.Accepted:
                return False
            values = {k: sp.value() for k, sp in spins.items()}
        center = (cam.width / 2.0, cam.height / 2.0)
        cmds = transform_tracks(self.project, [p.id for p in pts], cam.id, values.get("dx", 0.0),
                                values.get("dy", 0.0), values.get("scale", 1.0), values.get("angle", 0.0), center)
        if not cmds:
            return False
        self.ctl.batch("Transform 2D tracks", cmds)
        return True

    def nudge_settings(self) -> None:
        v, ok = QInputDialog.getDouble(self.w, "Nudge Tool Settings", "Step (pixels):", self.o.nudge_px, 0.01, 100.0, 2)
        if ok:
            self.o.nudge_px = float(v)

    def toggle_hide(self) -> None:
        pts = self._points()
        show = [p for p in pts if D.is_hidden(self.project, p.id)]
        hide = [p for p in pts if not D.is_hidden(self.project, p.id)]
        cmds = (D.set_point_settings_cmds(self.project, [p.id for p in hide], hidden=True)
                + D.set_point_settings_cmds(self.project, [p.id for p in show], hidden=False))
        self.ctl.batch("Toggle hide", cmds)

    # ------------------------------------------------------------ View menu

    def _apply_curves(self) -> None:
        o = self.opts or self.o
        self.ctl.show_trails = o.curves != "none"
        self.ctl.trail_frames = 10 if o.curves == "short" else 10 ** 7

    def _grid(self, lines: int = 0, rot: float = 0.0, shear: float = 0.0) -> None:
        o = self.o
        o.grid_lines = int(min(60, max(1, o.grid_lines + lines)))
        o.grid_rot = (o.grid_rot + rot) % 360.0
        o.grid_shear = float(min(80.0, max(-80.0, o.grid_shear + shear)))
        self._changed()

    def reset_grid(self) -> None:
        d = MTOptions()
        o = self.o
        o.grid_lines, o.grid_rot, o.grid_shear, o.aim_point = d.grid_lines, d.grid_rot, d.grid_shear, ""
        self._changed()

    def set_aim_point(self) -> None:
        p = self.ctl.current_point()
        if p is None:
            self.ctl.message("Set Aim Point: select a point first.")
            return
        self.o.aim_point = p.id
        self.ctl.message(f"Aim point: {p.name}")
        self._changed()

    # --------------------------------------------------------- Tracking menu

    # ------------------------------------------------------------ chroma key

    def chroma_reset(self) -> None:
        cam = self.w.active_camera()
        if cam is not None and cam.ic_chroma:
            self.w.session.batch("Reset chroma key", [SetAttr(cam.id, "ic_chroma", "")])
        for aid in ("mt.pick_plus", "mt.pick_minus"):
            a = self.reg.actions.get(aid)
            if a is not None:
                a.setChecked(False)
        self._end_pick()

    def chroma_pick_mode(self, sign: int) -> None:
        """Pick + / Pick -: clicks on the plate add a colour to the chroma key
        (+: keep it, -: leave it out) until the button is switched off."""
        mine = "mt.pick_plus" if sign > 0 else "mt.pick_minus"
        other = "mt.pick_minus" if sign > 0 else "mt.pick_plus"
        a, b = self.reg.actions.get(mine), self.reg.actions.get(other)
        if b is not None and b.isChecked():
            b.setChecked(False)
        vp = self.w.viewport
        if a is not None and a.isChecked():
            if not isinstance(vp.tool, ChromaPick):
                self._prev_tool = vp.tool
            vp.set_tool(ChromaPick(self, sign))
        else:
            self._end_pick()

    def _end_pick(self) -> None:
        vp = self.w.viewport
        if isinstance(vp.tool, ChromaPick):
            vp.set_tool(getattr(self, "_prev_tool", None) or self.ctl.point_tool)

    def chroma_pick(self, sign: int, x: float, y: float) -> bool:
        """Add the display colour of plate pixel (x, y) to the key."""
        from rexjaw.core import image_controls as IC

        cam = self.w.active_camera()
        if cam is None or not cam.footage:
            return False
        img = self.w.plates.frame_blocking(cam, int(self.w.playback.frame), 1)
        if img is None:
            return False
        h, w = img.shape[:2]
        xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        patch = np.asarray(img[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2, :3], np.float32).reshape(-1, 3)
        rgb = patch.mean(0) * np.float32(2.0 ** cam.ic_exposure)
        lut = self.ctl.display_lut(cam)
        rgb = np.clip(lut.apply(rgb[None])[0] if lut is not None else np.clip(rgb, 0, 1), 0.0, 1.0)
        v = IC.effective({**IC.at_frame(cam, self.w.playback.frame), "ic_chroma": ""})
        rgb = np.clip(IC.color(rgb[None].astype(np.float32), v)[0], 0.0, 1.0)
        picks = IC.parse_chroma(cam.ic_chroma) + [(sign, tuple(float(c) for c in rgb))]
        text = IC.chroma_text(picks[-IC.MAX_CHROMA:])
        self.w.session.batch("Chroma key pick", [SetAttr(cam.id, "ic_chroma", text)])
        return True

    # ------------------------------------------------------------ long-lat

    def llc_convert(self, to_regular: bool) -> int:
        from rexjaw.core.geometry import longlat as LL

        cam = self.w.active_camera()
        pts = self._points()
        if cam is None or not pts:
            self.ctl.message("Select the points to convert.")
            return 0
        cmds = LL.convert_tracks_cmds(self.w.session.project, cam, pts, to_regular)
        if cmds:
            self.w.session.batch("Convert long-lat tracks" if to_regular else "Convert tracks to long-lat", cmds)
        return len(cmds)

    # --------------------------------------------- image controls animation

    def anim_img_ctrls(self):
        """Image Controls Animation Tool: interactive live panel for keying
        image-control curves across frames (3DE: Image Controls Animation Tool)."""
        if self.w.active_camera() is None:
            self.ctl.message("Image Controls Animation Tool: select a camera first.")
            return None
        dlg = getattr(self, "_ic_anim_dlg", None)
        if dlg is None:
            dlg = self._ic_anim_dlg = ImageControlsAnimDialog(self)
        dlg.sync()
        dlg.show()
        dlg.raise_()
        return dlg

    def key_image_controls(self, mode: int = 0, frame: int | None = None) -> int:
        from rexjaw.core import image_controls as IC
        from rexjaw.core.commands import SetCurve
        from rexjaw.core.scene import Curve

        cam = self.w.active_camera()
        if cam is None:
            return 0
        f = int(self.w.playback.frame if frame is None else frame)
        cmds = []
        for k in IC.ANIMATABLE:
            c = cam.curves.get(k)
            fr = list(c.frames) if c is not None else []
            vals = list(c.values) if c is not None else []
            if mode == 2:
                if fr:
                    cmds.append(SetCurve(cam.id, k, None))
                continue
            if mode == 1:
                if f in fr:
                    i = fr.index(f)
                    del fr[i], vals[i]
                    cmds.append(SetCurve(cam.id, k, Curve(np.array(fr), np.array(vals), "linear") if fr else None))
                continue
            v = float(c.evaluate(float(f))) if c is not None and len(c) else float(getattr(cam, k))
            d = dict(zip(fr, vals))
            d[f] = v
            ks = sorted(d)
            cmds.append(SetCurve(cam.id, k, Curve(np.array(ks), np.array([d[q] for q in ks]), "linear")))
        if cmds:
            self.w.session.batch("Image controls animation", cmds)
        return len(cmds)

    def _plate_source(self, cam):
        from rexjaw.core.track.engine import PlateSource

        return PlateSource(self.w.plates, cam, self.ctl.display_lut(cam))

    def align(self, p: Point, ref_frame: int, frame: int, guess=None) -> tuple[float, float] | None:
        """Find the reference pattern of `ref_frame` on `frame`, starting at the
        point's position there (or at `guess`, or its reference position). None: not found."""
        tr, st = self._match(p, ref_frame, frame, guess)
        if st is None:
            if tr is not None:
                self.ctl.message(f"{p.name}: not found ({tr.stopped})")
            return None
        return float(st.x), float(st.y)

    def _match(self, p: Point, ref_frame: int, frame: int, guess=None):
        """(tracker, step) of one tracking step from `ref_frame` onto `frame`;
        (None, None) without a reference position or footage."""
        from rexjaw.core.track.image import ImageRecipe
        from rexjaw.core.track.matcher import PointTracker

        cam = self.ctl.camera()
        t = p.tracks.get(cam.id) if cam is not None else None
        ref = t.at(ref_frame) if t is not None else None
        if ref is None:
            return None, None
        guess = t.at(frame) or guess or ref
        src = self._plate_source(cam)
        size = src.size()
        v0, v1 = src.get(ref_frame), src.get(frame)
        if size is None or v0 is None or v1 is None:
            return None, None
        s = copy.copy(D.settings_for(self.project, p.id))
        s.predict = "none"
        tr = PointTracker(p.id, s, ImageRecipe.for_settings(cam, s), size[0], size[1], 1, {}, None)
        tr.start(ref_frame, v0, *ref)
        tr.c = np.array([guess[0] - 0.5, guess[1] - 0.5])
        tr.hist = [tr.c.copy()]
        return tr, tr.step(frame, v1)

    def _align_to(self, ref_frame_of) -> None:
        p = self.ctl.current_point()
        cam = self.ctl.camera()
        if p is None or cam is None or D.is_locked(p):
            self.ctl.message("Select an unlocked point first.")
            return
        f = self.ctl.frame
        ref = ref_frame_of(p, cam, f)
        if ref is None:
            return
        xy = self.align(p, ref, f)
        if xy is not None:
            self.ctl.batch("Align point", D.set_key_cmds(self.project, p, cam.id, f, xy, "Align point"))
            self.ctl.message(f"{p.name} aligned to frame {ref}")

    def align_key(self) -> None:
        def ref(p, cam, f):
            t = p.tracks.get(cam.id)
            keys = [int(k) for k in t.frames[t.keyed & t.valid]] if t is not None else []
            prev = [k for k in keys if k < f]
            nxt = [k for k in keys if k > f]
            if not prev and not nxt:
                self.ctl.message(f"{p.name} has no other keyframe.")
                return None
            return prev[-1] if prev else nxt[0]
        self._align_to(ref)

    def align_explicit(self, frame: int | None = None) -> None:
        if frame is None:
            v, ok = QInputDialog.getInt(self.w, "Align Point To Explicit Frame", "Reference frame:", self.ctl.frame)
            if not ok:
                return
            frame = v
        self._align_to(lambda p, cam, f: frame if frame != f else None)

    def marker_size(self) -> None:
        p = self.ctl.current_point()
        if p is None:
            self.ctl.message("Display Marker Size: select a point first.")
            return
        s = D.settings_for(self.project, p.id)
        QMessageBox.information(self.w, "Display Marker Size",
                                f"{p.name} ({s.mode} tracking)\n\n"
                                f"Pattern:      {s.pattern_w:.0f} x {s.pattern_h:.0f} px\n"
                                f"Search area:  {s.search_w:.0f} x {s.search_h:.0f} px")

    # -------------------------------------------------------- side buttons

    def track(self) -> None:
        """The Track button: the selected points, or (Options > Track Points >
        All Obsolete Ones) every point obsolete on this frame."""
        if self.ctl.selected_points() or self.o.track_points != "obsolete":
            self.ctl.track_selected()
            return
        cam, f = self.ctl.camera(), self.ctl.frame
        ids = [p.id for p in self.project.points() if cam is not None and f in obsolete_frames(self.project, p.id, cam.id)]
        if ids:
            self.ctl.track(self.ctl.direction, ids)
        else:
            self.ctl.message("No point is obsolete on this frame. Select the points to track.")

    def _run_finished(self, run) -> None:
        """Positions a run tracked are no longer obsolete."""
        if run is None:
            return
        cmds = []
        for pid in getattr(run, "keys", {}):
            for cid, frames in D.track_extra(self.project).get("obsolete", {}).get(pid, {}).items():
                if cid != run.camera_id:
                    continue
                left = [f for f in frames if not run.first <= f <= run.last]
                if len(left) != len(frames):
                    cmds.append(_set_obsolete_cmd(self.project, pid, cid, left))
        if cmds:
            self.w.session.batch("Curves tracked", cmds)

    def gauge(self) -> None:
        """Gauge Marker (3DE): for the one selected point, the tracking of this
        frame is shown with white lines (pattern: the search area and pattern
        as they deform onto this frame; marker / corner: the pattern around
        the feature found). Marker and corner points are also centred on their
        feature here and keyed."""
        from rexjaw.ui.extensions.track_overlay import held_at, splined_at

        pts = self.ctl.selected_points()
        p = self.ctl.current_point()
        cam = self.ctl.camera()
        if p is None or cam is None or len(pts) != 1:
            self.ctl.message("Gauge Marker: select one point.")
            return
        s = D.settings_for(self.project, p.id)
        f = self.ctl.frame
        t = p.tracks.get(cam.id)
        if t is None or not t.valid.any():
            self.ctl.message(f"Gauge Marker: {p.name} has no position yet. Click on the plate to put it down.")
            return
        here = t.at(f)
        before = t.frames[t.valid & (t.frames < f)]
        after = t.frames[t.valid & (t.frames > f)]
        # the frame the pattern comes from: the one before (as a forward run), else this one
        ref = int(before.max()) if len(before) else (f if here is not None else int(after.min()))
        if s.mode != "pattern" and here is not None:
            ref = f                                   # centre the marker where it is now
        guess = here or splined_at(t, f) or held_at(t, f)
        tr, st = self._match(p, ref, f, guess)
        if tr is None:
            self.ctl.message("Gauge Marker: no footage on this frame.")
            return
        if st is None:
            self.gauge_vis = None
            self.ctl.message(f"Gauge Marker: {p.name} not found on frame {f} ({tr.stopped}).")
            self.w.viewport.update()
            return
        self.gauge_vis = {"id": p.id, "frame": f, "xy": (float(st.x), float(st.y)), "A": np.array(tr.A),
                          "pattern": (tr.tw, tr.th), "search": (tr.sw, tr.sh)}
        if s.mode == "pattern":
            self.ctl.message(f"Gauge Marker: {p.name} matched from frame {ref}, quality {st.quality:.2f} "
                             "(white: the search area and pattern on this frame)")
        elif D.is_locked(p):
            self.ctl.message(f"Gauge Marker: {p.name} is locked")
        else:
            self.ctl.batch("Gauge marker", D.set_key_cmds(self.project, p, cam.id, f, (st.x, st.y), "Gauge marker"))
            self.ctl.message(f"Gauge Marker: {p.name} centred on its {s.mode} (keyframe {f})")
        self.w.viewport.update()

    def _draw_gauge(self, p) -> None:
        """Gauge Marker's white lines, while the frame and the point stay."""
        g = getattr(self, "gauge_vis", None)
        cur = self.ctl.current_point()
        if g is None or g["frame"] != self.ctl.frame or cur is None or cur.id != g["id"]:
            return
        from rexjaw.core.track.matcher import box_corners

        p.setPen(QPen(QColor(255, 255, 255), 1.3))
        p.setBrush(Qt.NoBrush)
        for w, h in (g["pattern"], g["search"]):
            c = self._to_widget(box_corners(*g["xy"], w, h, 0.0, g["A"]))
            p.drawPolygon(QPolygonF([QPointF(*v) for v in np.asarray(c, float).tolist()]))

    def auto_gauge(self, p: Point) -> bool:
        """Gauge Markers Automatically: a marker or corner point put down by
        hand snaps onto its feature on this frame."""
        cam = self.ctl.camera()
        if not self.o.gauge_auto or cam is None or D.is_locked(p):
            return False
        if D.settings_for(self.project, p.id).mode == "pattern":
            return False
        f = self.ctl.frame
        xy = self.align(p, f, f)
        if xy is None:
            return False
        self.ctl.batch("Gauge marker", D.set_key_cmds(self.project, p, cam.id, f, xy, "Gauge marker"))
        return True

    def _apply_fast(self) -> None:
        self.ctl.follow = not self.o.fast

    def _full_frame_changed(self) -> None:
        if (self.opts or self.o).full_frame:
            self._fit()

    def _fit(self) -> None:
        self._fitting = True
        try:
            self.w.viewport.fit()
        finally:
            self._fitting = False

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        """Full Frame ends when the plate is moved or zoomed by hand; it fits
        again when the view changes size."""
        t = ev.type()
        win = self.active
        if win is not None and getattr(win.o, "full_frame", False):
            if t == QEvent.Wheel or (t == QEvent.MouseButtonPress and ev.button() in (Qt.MiddleButton, Qt.RightButton)):
                win.o.full_frame = False
                win._sync_checks()
            elif t == QEvent.Resize:
                from PySide6.QtCore import QTimer

                QTimer.singleShot(0, self, self._fit)
        return False

    # --------------------------------------------------------------- centre

    def _center_changed(self) -> None:
        o = self.opts or self.o
        self.ctl.center_2d = o.auto_center == "2d"
        if o.auto_center == "box":
            self._zoom_to_box()
        self.ctl.center_view()

    def _zoom_to_box(self) -> None:
        p = self.ctl.current_point()
        vp = self.w.viewport
        if p is None or vp.height() <= 0:
            return
        s = D.settings_for(self.project, p.id)
        vp.xf.resize(vp.width(), vp.height())
        vp.xf.zoom = max(0.05, min(64.0, 0.5 * vp.height() / max(s.search_h, 1.0)))   # search area: half the view

    def projected_xy(self, p: Point, distorted: bool = True) -> tuple[float, float] | None:
        """The point's 3D position seen on this frame (plate pixels), or None."""
        from rexjaw.core.geometry import xform as X

        cam = self.ctl.camera()
        if cam is None or not p.solved or not X.has_motion(cam):
            return None
        f = self.ctl.frame
        view = X.camera_view(self.project, cam, f)
        world = X.point_world(self.project, p, f)
        uv, front = (view.project if distorted else view.project_ideal)(np.array([world]))
        if not bool(front[0]) or not np.all(np.isfinite(uv[0])):
            return None
        return float(uv[0, 0]), float(uv[0, 1])

    def _center(self, *_a) -> bool:
        """Centre for Auto Center 3D Point / Tracking Box / Force Center 3D.
        True when handled here (the controller's own Center 2D does the rest)."""
        o = self.opts or self.o
        mode = getattr(o, "auto_center", "off")
        p = self.ctl.current_point()
        if p is None or mode == "off":
            return mode != "2d"
        cam = self.ctl.camera()
        t = p.tracks.get(cam.id) if cam is not None else None
        xy2 = t.at(self.ctl.frame) if t is not None else None
        if mode == "2d" and (xy2 is not None or not o.force_center_3d):
            return False
        xy = xy2 if mode == "box" else self.projected_xy(p, True)
        if mode == "box" and xy is None and o.force_center_3d:
            xy = self.projected_xy(p, True)
        if xy is None:
            return True
        vp = self.w.viewport
        x, y = vp.plate_to_view(np.array([xy], np.float64))[0]
        if (vp.xf.cx, vp.xf.cy) != (float(x), float(y)):
            vp.xf.cx, vp.xf.cy = float(x), float(y)
            vp.view_changed.emit()
            vp.update()
        return True

    # -------------------------------------------------------------- drawing

    def _to_widget(self, pts) -> np.ndarray:
        return self.ctl.overlay.to_widget(pts)

    def draw(self, p, xf, frame) -> None:
        o = self.opts
        if o is None:
            return
        cam = self.ctl.camera()
        size = self.ctl.plate_size() or ((cam.width, cam.height) if cam is not None and cam.width else None)
        if cam is None or not size:
            return
        w, h = size
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        if o.show_fov_mask:
            x0, x1, y0, y1 = self.fov("fov_mask")
            outer = self._to_widget([(0, 0), (w, h)])
            inner = self._to_widget([(x0 * w, y0 * h), (x1 * w, y1 * h)])
            dark = QColor(0, 0, 0, 170)
            ox0, oy0, ox1, oy1 = *outer[0], *outer[1]
            ix0, iy0, ix1, iy1 = *inner[0], *inner[1]
            for r in (QRectF(ox0, oy0, ox1 - ox0, iy0 - oy0), QRectF(ox0, iy1, ox1 - ox0, oy1 - iy1),
                      QRectF(ox0, iy0, ix0 - ox0, iy1 - iy0), QRectF(ix1, iy0, ox1 - ix1, iy1 - iy0)):
                p.fillRect(r.normalized(), dark)
        if o.show_fov and getattr(self.w, "environment", "") != "Lineup":   # Lineup: the plate overlay's FOV lines
            x0, x1, y0, y1 = self.fov("fov")
            a, b = self._to_widget([(x0 * w, y0 * h), (x1 * w, y1 * h)])
            r = QRectF(QPointF(*a), QPointF(*b)).normalized()
            p.setPen(QPen(QColor(255, 255, 255), 1.0, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            # 3DE writes the FOV's size, the camera and the focal length on it
            text = fov_label(self.project, cam, frame, round((x1 - x0) * w), round((y1 - y0) * h))
            p.setPen(QColor(255, 255, 255))
            fm = p.fontMetrics()
            p.drawText(QPointF(r.right() - fm.horizontalAdvance(text) - 4, r.top() - 5), text)
        if o.grid or o.circle:
            self._draw_grid(p, w, h)
        if o.points3d != "none":
            self._draw_3d(p, cam, frame, o)
        self._draw_gauge(p)
        if o.motion_vectors:
            self._draw_vectors(p, cam, frame, o)

    def grid_frame(self, w: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """(centre, x axis, y axis, spacing) of the overlay grid in plate pixels."""
        o = self.o
        c = np.array([w / 2.0, h / 2.0])
        cam = self.ctl.camera()
        if o.snap_grid:
            cur = self.ctl.current_point()
            t = cur.tracks.get(cam.id) if cur is not None and cam is not None else None
            xy = t.at(self.ctl.frame) if t is not None else None
            if xy is not None:
                c = np.array(xy)
        ang = math.radians(o.grid_rot)
        if o.aim_grid and o.aim_point:
            aim = self.project.try_find(o.aim_point)
            t = aim.tracks.get(cam.id) if isinstance(aim, Point) and cam is not None else None
            xy = t.at(self.ctl.frame) if t is not None else None
            if xy is not None and np.hypot(*(np.array(xy) - c)) > 1e-6:
                ang = math.atan2(xy[1] - c[1], xy[0] - c[0]) + math.radians(o.grid_rot)
        u = np.array([math.cos(ang), math.sin(ang)])
        va = ang + math.pi / 2 + math.radians(o.grid_shear)
        v = np.array([math.cos(va), math.sin(va)])
        return c, u, v, min(w, h) / (2.0 * o.grid_lines)

    def _draw_grid(self, p, w, h) -> None:
        o = self.o
        rgb = dict((k, c) for k, _t, c in GRID_COLORS).get(o.grid_color, (235, 210, 60))
        p.setPen(QPen(QColor(*rgb), 1.0))
        p.setBrush(Qt.NoBrush)
        c, u, v, s = self.grid_frame(w, h)
        n = o.grid_lines
        L = s * n
        if o.grid:
            for i in range(-n, n + 1):
                for a, b in ((c + i * s * v - L * u, c + i * s * v + L * u), (c + i * s * u - L * v, c + i * s * u + L * v)):
                    wa, wb = self._to_widget([a, b])
                    p.drawLine(QPointF(*wa), QPointF(*wb))
        if o.circle:
            ring = [c + L * (math.cos(t) * u + math.sin(t) * v) for t in np.linspace(0, 2 * math.pi, 97)]
            wr = self._to_widget(ring)
            for k in range(len(wr) - 1):
                p.drawLine(QPointF(*wr[k]), QPointF(*wr[k + 1]))

    def _shown_points(self, cam_id: str, o=None):
        o = o or self.o
        sel = {q.id for q in self.ctl.selected_points()}
        group = self.ctl.target_group()
        for q in self.project.points():
            if D.is_hidden(self.project, q.id):
                continue
            if o.show_points == "selected" and q.id not in sel:
                continue
            if o.show_points == "current" and group is not None and self.project.group_of(q.id) is not group:
                continue
            yield q

    def _draw_3d(self, p, cam, frame, o=None) -> None:
        from rexjaw.core.geometry import xform as X

        if not X.has_motion(cam):
            return
        o = o or self.o
        pts = []
        for q in self._shown_points(cam.id, o):
            if not q.solved:
                continue
            if o.tracked3d_only:
                t = q.tracks.get(cam.id)
                if t is None or t.at(frame) is None:
                    continue
            pts.append(q)
        if not pts:
            return
        view = X.camera_view(self.project, cam, frame)
        world = np.array([X.point_world(self.project, q, frame) for q in pts])
        vp = self.w.viewport
        undistorted_plate = vp.warp is not None
        if undistorted_plate:
            # the plate is shown undistorted: its pixels are ideal (pinhole) ones,
            # so the plain projection lands right; sending it through the
            # plate -> view mapping would take the distortion off twice
            uv, front = view.project_ideal(world)
        else:
            uv, front = view.project(world) if o.points3d == "distorted" else view.project_ideal(world)
        depth = -X.apply(view.world2cam, world)[:, 2]
        ok = front & np.all(np.isfinite(uv), 1)
        if not ok.any():
            return
        ref = float(np.median(depth[ok]))
        if undistorted_plate:
            xf, v = vp.xf, uv[ok]
            W = np.stack([(v[:, 0] - xf.cx) * xf.sx + xf.ww / 2, (v[:, 1] - xf.cy) * xf.sy + xf.wh / 2], 1)
        else:
            W = self._to_widget(uv[ok])
        lines = []
        for (wx, wy), dz in zip(np.asarray(W, float).tolist(), depth[ok].tolist()):
            r = 4.0 if not o.perspective3d else float(np.clip(4.0 * ref / max(dz, 1e-9), 1.5, 12.0))
            lines.append(QLineF(wx - r, wy - r, wx + r, wy + r))
            lines.append(QLineF(wx - r, wy + r, wx + r, wy - r))
        p.setPen(QPen(QColor(80, 230, 90), 1.2))              # 3DE: green crosses
        p.drawLines(lines)

    def undistort_toggled(self, on: bool) -> None:
        """Undistort (the footage) was switched: the 3D points of the plate
        window shown follow it, without distortion over the undistorted plate
        and with it over the plate as shot. The artist can pick the other one
        afterwards; it stays until Undistort is switched again. No 3D Points
        stays off."""
        win = self.active
        if win is None or not hasattr(win.o, "points3d") or win.o.points3d == "none":
            return
        want = "undistorted" if on else "distorted"
        if win.o.points3d != want:
            win._set("points3d", want)

    def _draw_vectors(self, p, cam, frame, o=None) -> None:
        for q in self._shown_points(cam.id, o):
            t = q.tracks.get(cam.id)
            if t is None:
                continue
            a, b = t.at(frame - 1), t.at(frame)
            if a is None or b is None:
                continue
            wa, wb = self._to_widget([a, b])
            p.setPen(QPen(QColor(point_color(q)), 1.0))
            p.drawLine(QPointF(*wa), QPointF(*wb))


# the Manual Tracking window's button columns (3DE R7, Basic environment)
EDGE_LEFT = (("*mt.deform_tool", "Deform Track"), ("*mt.toggle_lock", "Lock Curve"), ("*mt.toggle_hide", "Hide"),
             ("*mt.anim_img_ctrls", "Anim Img Ctrls"), ("*mt.edit_tracks", "Edit Tracks"),
             ("*mt.point_defaults", "Point Defaults"), ("*mt.align_key", "Align to Key"))
EDGE_RIGHT = (("mt.chroma_reset", "Reset"), ("mt.pick_plus", "Pick +"), ("mt.pick_minus", "Pick -"), None,
              ("mt.center.off", "Don't Center"), ("mt.center.2d", "Center 2D"), ("mt.center.3d", "Center 3D"),
              ("mt.center.box", "Center Box"), None,
              ("mt.p3d.none", "No 3D Points"), ("mt.p3d.undistorted", "3D Points"), ("mt.p3d.distorted", "3D Distortion"),
              None, ("mt.full_frame", "Full Frame"))
EDGE_ROWS = (("bottom-left", (("track.end_here", "End Point"), ("track.delete_key", "Remove Key"),
                              ("mt.gauge", "Gauge Marker"))),
             ("bottom-center", (("track.one_back", "◀"), ("mt.track", "Track"), ("track.one_forward", "▶"),
                                None, ("mt.fast", "Fast"))))


class DeformTrackPanel(QDialog):
    """Deform Track tool window. 1 Buffer Track keeps the selected points'
    tracks as they are; 2 move a point where it should be on a frame and
    Create Key there (as many frames as needed); 3 Deform bends the buffered
    track through the keys (Auto Extend also carries it past the first and
    last key). Restore Track brings the buffered track back."""

    def __init__(self, mt: "ManualTracking"):
        from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton

        super().__init__(mt.w)
        self.mt = mt
        self.setWindowTitle("Deform Track")
        self.setWindowFlag(Qt.Tool, True)
        self.setModal(False)
        lay = QVBoxLayout(self)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(300)
        lay.addWidget(self.info)
        grid = QGridLayout()
        self.buttons = {}
        for i, (k, text) in enumerate((("buffer", "1  Buffer Track"), ("create_key", "2  Create Key"),
                                       ("remove_key", "Remove Key"), ("import_keys", "Import Keys"),
                                       ("deform", "3  Deform"), ("auto_extend", "Auto Extend"),
                                       ("restore", "Restore Track"))):
            b = QPushButton(text)
            b.setProperty("orange", True)
            b.clicked.connect(lambda _c=False, k=k: self._run(k))
            grid.addWidget(b, i // 2, i % 2)
            self.buttons[k] = b
        lay.addLayout(grid)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.close)
        close.button(QDialogButtonBox.Close).clicked.connect(self.close)
        lay.addWidget(close)
        mt.w.session.undo_stack.subscribe(self._later)
        mt.w.playback.frame_changed.connect(lambda _f: self._later())

    def _later(self) -> None:
        if self.isVisible():
            self.refresh()

    def _run(self, step: str) -> None:
        if not self.mt.deform_track(step):
            self.refresh(note=self.mt.w.statusBar().currentMessage())
        else:
            self.refresh()

    def refresh(self, note: str = "") -> None:
        from rexjaw.core.track import edit_scripts as ES

        pts = self.mt.ctl.selected_points()
        cam = self.mt.w.active_camera()
        lines = []
        if not pts or cam is None:
            lines.append("Select the point(s) to deform in the Object Browser or the view.")
            buffered = False
        else:
            buffered = True
            for p in pts[:6]:
                st = ES.deform_state(self.mt.project, p.id, cam.id)
                if st is None:
                    buffered = False
                    lines.append(f"<b>{p.name}</b>: not buffered")
                else:
                    keys = sorted(int(k) for k in st.get("keys", {}))
                    ks = ", ".join(str(k) for k in keys[:12]) + (" ..." if len(keys) > 12 else "")
                    lines.append(f"<b>{p.name}</b>: buffered, keys: {ks or 'none yet'}")
            if len(pts) > 6:
                lines.append(f"... and {len(pts) - 6} more")
        lines.append("")
        lines.append("1 Buffer Track, 2 move the point where it belongs and Create Key on each frame you fix, "
                     "3 Deform.")
        if note:
            lines.append(f"<span style='color:{theme.NOTICE}'>{note}</span>")
        self.info.setText("<br>".join(lines))
        for k in ("create_key", "remove_key", "import_keys", "deform", "auto_extend", "restore"):
            self.buttons[k].setEnabled(buffered)
        self.buttons["buffer"].setEnabled(bool(pts) and cam is not None)


class ImageControlsAnimDialog(QDialog):
    """3DE's Image Controls Animation Tool: live sliders for animated color controls
    plus Key-, Key+, Key All, Remove Keys and Reset Animation."""

    _SPECS = (
        ("ic_exposure", "Exposure", -5.0, 5.0, 0.05),
        ("ic_gamma", "Gamma", 0.1, 8.0, 0.05),
        ("ic_contrast", "Contrast", 0.0, 4.0, 0.05),
        ("ic_saturation", "Saturation", 0.0, 4.0, 0.05),
        ("ic_red", "Red", -1.0, 1.0, 0.02),
        ("ic_green", "Green", -1.0, 1.0, 0.02),
        ("ic_blue", "Blue", -1.0, 1.0, 0.02),
        ("ic_brightness", "Brightness", -1.0, 1.0, 0.02),
        ("ic_sharpen", "Sharpen", -5.0, 5.0, 0.1),
    )

    def __init__(self, mt: "ManualTracking"):
        from PySide6.QtWidgets import QHBoxLayout, QPushButton

        super().__init__(mt.w)
        self.mt = mt
        self.setWindowTitle("Image Controls Animation Tool")
        self.setWindowFlag(Qt.Tool, True)
        self.setModal(False)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.spins: dict[str, QDoubleSpinBox] = {}
        for attr, label, lo, hi, step in self._SPECS:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(3)
            sp.valueChanged.connect(lambda v, k=attr: self._set_key(k, v))
            self.spins[attr] = sp
            form.addRow(label, sp)
        lay.addLayout(form)
        row1 = QHBoxLayout()
        for text, fn in (("Key-", lambda: self._jump(-1)), ("Reset Animation", self._reset_all),
                         ("Key+", lambda: self._jump(1))):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, fn=fn: fn())
            row1.addWidget(b)
        lay.addLayout(row1)
        row2 = QHBoxLayout()
        for text, fn in (("Remove Keys", lambda: self._action(1)), ("Key All", lambda: self._action(0))):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, fn=fn: fn())
            row2.addWidget(b)
        lay.addLayout(row2)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.close)
        close.button(QDialogButtonBox.Close).clicked.connect(self.close)
        lay.addWidget(close)
        mt.w.playback.frame_changed.connect(lambda _f: self.sync())
        mt.w.active_camera_changed.connect(lambda _c: self.sync())
        mt.w.session.subscribe(self.sync)
        self.sync()

    def _set_key(self, attr: str, value: float) -> None:
        from rexjaw.core.commands import SetCurve
        from rexjaw.core.scene import Curve

        cam = self.mt.w.active_camera()
        if cam is None:
            return
        f = int(self.mt.w.playback.frame)
        c = cam.curves.get(attr)
        d = dict(zip(c.frames.tolist(), c.values.tolist())) if c is not None and len(c) else {}
        d[f] = float(value)
        ks = sorted(d)
        self.mt.w.session.batch(f"Animate {attr}", [SetCurve(cam.id, attr,
                                                             Curve(np.array(ks), np.array([d[q] for q in ks]),
                                                                   "linear"))])
        self.sync()

    def _action(self, mode: int) -> None:
        self.mt.key_image_controls(mode)
        self.sync()

    def _reset_all(self) -> None:
        self.mt.key_image_controls(2)
        self.sync()

    def _jump(self, direction: int) -> None:
        from rexjaw.core import image_controls as IC

        cam = self.mt.w.active_camera()
        if cam is None:
            return
        cur = int(self.mt.w.playback.frame)
        frames = sorted({int(f) for k in IC.ANIMATABLE for f in getattr(cam.curves.get(k), "frames", [])})
        cand = [f for f in frames if (f > cur if direction > 0 else f < cur)]
        if cand:
            self.mt.w.playback.seek(cand[0] if direction > 0 else cand[-1])

    def sync(self) -> None:
        from shiboken6 import isValid

        from rexjaw.core import image_controls as IC

        if not isValid(self) or any(not isValid(sp) for sp in self.spins.values()):
            return        # the tool window is gone; the frame and session signals still call here
        cam = self.mt.w.active_camera()
        f = int(self.mt.w.playback.frame)
        vals = IC.at_frame(cam, f) if cam is not None else IC.NEUTRAL
        for attr, sp in self.spins.items():
            sp.blockSignals(True)
            sp.setEnabled(cam is not None)
            sp.setValue(float(vals.get(attr, IC.NEUTRAL[attr])))
            c = cam.curves.get(attr) if cam is not None else None
            keyed = c is not None and f in set(c.frames.tolist())
            sp.setStyleSheet("background-color:#7a2222;" if keyed else "")
            sp.blockSignals(False)


class ChromaPick:
    """Viewport tool while Pick + / Pick - is on: a click picks a colour."""

    def __init__(self, mt: "ManualTracking", sign: int):
        self.mt, self.sign = mt, sign

    def press(self, e, ix, iy) -> bool:
        from PySide6.QtCore import Qt as _Qt

        if e.button() != _Qt.LeftButton:
            return False
        self.mt.chroma_pick(self.sign, ix, iy)
        return True

    def move(self, e, ix, iy) -> bool:
        return False

    def release(self, e, ix, iy) -> bool:
        return True


def install(window):
    ctl = getattr(window, "track", None)
    if ctl is None:
        return None
    mt = ManualTracking(window, ctl)
    window.manual_tracking = mt
    return mt
