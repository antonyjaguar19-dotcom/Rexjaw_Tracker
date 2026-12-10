"""3DE's Autotracking window (F4): its menus and buttons, entry for entry as
3DEqualizer4 has them.

RexJaw has no automatic tracking yet, so Auto... and the autotracking masks
(Add / Delete / Join / Split Masks, their CVs and keyframes) stay in place,
greyed out ("Not in RexJaw yet"). The plate display works as in the Manual
Tracking window: the View toggles are this window's own, read by the same
overlays.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QMenu

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.extensions.track_window import MTOptions

ENV = "Autotracking"


@dataclass
class AutotrackingOptions(MTOptions):
    curves: str = "none"
    areas: str = "selected"            # View > Show Tracking Areas: all | selected | none
    show_mask: bool = True


class AutotrackingWindow(ControlWindow):
    title = "Autotracking"

    def __init__(self, window, mt):
        super().__init__(window, AutotrackingOptions())
        self.mt = mt
        self._register()
        self._menus = None
        mt.windows[ENV] = self

    def _register(self) -> None:
        s = dict(script=True)
        # Edit (the autotracking masks)
        for aid, text in (("at.add_spline_mask", "Add New Spline Mask"),
                          ("at.delete_spline_masks", "Delete Spline Masks"),
                          ("at.join_spline_masks", "Join Spline Masks"),
                          ("at.split_spline_masks", "Split Spline Masks"),
                          ("at.sync_keyframes", "Synchronize Keyframes"),
                          ("at.toggle_visibility", "Toggle Visibility State"), ("at.select_all_cvs", "Select All CVs"),
                          ("at.delete_cvs", "Delete CVs"), ("at.toggle_linear", "Toggle CV Linear/Spline State"),
                          ("at.add_mask", "Add Mask"), ("at.delete_masks", "Delete Masks"),
                          ("at.join_masks", "Join Masks"), ("at.split_masks", "Split Masks"), ("at.auto", "Auto...")):
            self._add(aid, text)
        for aid, text in (("at.disable_masks", "Disable Selected Masks"),
                          ("at.duplicate_masks", "Duplicate Masks from Previous Camera"),
                          ("at.enable_masks", "Enable All Masks"), ("at.copy", "Copy"),
                          ("at.transform", "Transform Mask Settings...")):
            self._add(aid, text, **s)
        # View
        self._toggle("at.show_fov", "Show FOV", "show_fov")
        cv = self._add("at.curves", "Show Tracking Curves",
                       lambda: self._set("curves", "short" if cv.isChecked() else "none", self.mt._apply_curves),
                       checkable=True)
        self._toggle("at.motion_vectors", "Show Motion Vectors", "motion_vectors")
        self._add("at.rshutter", "Show Rolling Shutter Shift", checkable=True)
        self._toggle("at.invalid_points", "Show Invalid Points", "invalid_points")
        self._choice("at.infos.", "infos", (("all", "All"), ("selected", "Selected"), ("none", "None")))
        for k, text in (("names", "Show Point Names"), ("keyframe", "Show Keyframe Status"),
                        ("survey", "Show Survey Mode"), ("weight", "Show Weight")):
            self._toggle(f"at.info.{k}", text, f"info_{k}")
        self._choice("at.p3d.", "points3d", (("none", "Not At All"), ("undistorted", "Without Distortion"),
                                             ("distorted", "With Distortion")))
        self._toggle("at.p3d_perspective", "Show 3D Points Perspectively", "perspective3d")
        self._toggle("at.p3d_tracked_only", "Show Tracked 3D Points Only", "tracked3d_only")
        self._choice("at.areas.", "areas", (("all", "All", False), ("selected", "Selected"), ("none", "None")),
                     lambda: setattr(self.o, "tracking_boxes", self.o.areas != "none"))
        self._choice("at.points.", "show_points", (("all_groups", "Of All Pointgroups"),
                                                   ("current", "Of Current Pointgroup"),
                                                   ("selected", "Selected Points Only")))
        self._add("at.show_mask", "Show Autotracking Mask", checkable=True)
        self._toggle("at.full_frame", "Full Frame", "full_frame", self.mt._full_frame_changed)

    def _sync_checks(self) -> None:
        super()._sync_checks()
        a = self.reg.actions
        cv = a.get("at.curves")
        if cv is not None and cv.isChecked() != (self.o.curves != "none"):
            cv.setChecked(self.o.curves != "none")
        ff = a.get("at.full_frame")
        if ff is not None and ff.isChecked() != self.o.full_frame:
            ff.setChecked(self.o.full_frame)

    def _build(self) -> None:
        P = self._proxy
        edit = self._menu("Edit", [
            "at.add_spline_mask", "at.delete_spline_masks", "at.join_spline_masks", "at.split_spline_masks",
            P("Remove Keyframe", "track.delete_key"), "at.sync_keyframes", "at.toggle_visibility",
            "at.select_all_cvs", "at.delete_cvs", "at.toggle_linear", None,
            "at.disable_masks", "at.duplicate_masks", "at.enable_masks", ("Clipboard", ["at.copy"], True),
            ("Transform Masks", ["at.transform"], True), ("Lock 2D Curve", ["mt.toggle_lock", "mt.unlock_all"], True)])
        view = self._menu("View", [
            "at.show_fov", "at.curves", "at.motion_vectors", "at.rshutter", "at.invalid_points",
            ("Show Point Infos", ["at.infos.all", "at.infos.selected", "at.infos.none"]),
            ("Configure Point Infos", [f"at.info.{k}" for k in ("names", "keyframe", "survey", "weight")]),
            ("Show 3D Points", ["at.p3d.none", "at.p3d.undistorted", "at.p3d.distorted"]),
            "at.p3d_perspective", "at.p3d_tracked_only",
            ("Show Tracking Areas", ["at.areas.all", "at.areas.selected", "at.areas.none"]),
            ("Show Points", ["at.points.all_groups", "at.points.current", "at.points.selected"]),
            "at.show_mask", "mt.images_dragging", None,
            "mt.hide_selected", "mt.toggle_hide", "mt.unhide_all", "mt.unhide_selected"])
        options = self._menu("Options", [P("Enable Image Controls", "view.image_controls")])
        self._menus = (edit, view, options)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "config_menu", None)
        return list(self._menus) + ([cfg] if cfg else [])


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = AutotrackingWindow(window, mt)
    window.autotracking_window = win
    return win
