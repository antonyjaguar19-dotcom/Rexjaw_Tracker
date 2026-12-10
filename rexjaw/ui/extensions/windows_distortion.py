"""3DE's Distortion Grid window (F3): the plate view's own menus and
buttons, entry for entry as 3DEqualizer4 has them.

Header: the window's name (the control sets), Edit, View, Options, Calc and
Config. 3DE snaps a matrix of points onto a grid chart; RexJaw finds the
chart's corners ("Snap": the chart detection of the Lens Calibration panel)
and calibrates the lens from them ("Calc Distortion/Camera Geometry...").
Editing single matrix points is not in RexJaw yet: those entries stay in
place, greyed out. RexJaw's straight-line calibration and lens library stay
at the bottom of the Edit and Calc menus, under a separator.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QMenu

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
        self._add("dg.reset_grid", "Reset Distortion Grid")
        for k, text in SIDES:
            self._add(f"dg.add.{k}", text)
            self._add(f"dg.delete.{k}", text)
        for k, text in (("released", "Released"), ("manual", "Manually Snapped"), ("auto", "Automatically Snapped")):
            self._add(f"dg.status.{k}", text)
        self._add("dg.enable", "Enable Matrix Points")
        self._add("dg.disable", "Disable Matrix Points")
        self._add("dg.enable_btn", "Enable Points")
        self._add("dg.disable_btn", "Disable Points")
        self._add("dg.reset_matrix", "Reset Matrix", self.reset_matrix if pan is not None else None)
        for aid, text in (("dg.stmap_matrix", "Convert stMap Image File to Matrix..."),
                          ("dg.regular_points", "Create Regular Points from Matrix"),
                          ("dg.lookup", "Distortion 2D Lookup Table Tool..."),
                          ("dg.animate", "Distortion Animation Tool..."), ("dg.conversion", "Distortion Conversion..."),
                          ("dg.flatten_rot", "Flatten Lens Rotation..."), ("dg.image_warp", "Image Warp"),
                          ("dg.squeeze", "Normalize Squeeze X/Y for Focus Driven Anamorphic"),
                          ("dg.smart_reset", "Smart Reset Matrix..."), ("dg.transform", "Transform Matrix Points...")):
            self._add(aid, text, **s)
        self._add("dg.overscan_box", "Calc Lens Distortion Overscan Bounding Box", self.overscan_box, **s)
        self._toggle("dg.show_fov", "Show FOV", "show_fov")
        self._toggle("dg.show_matrix", "Show Matrix", "show_matrix", self._apply)
        self._add("dg.show_disabled", "Show Disabled Matrix Points", checkable=True)
        self._add("dg.remove_rshutter", "Remove Rolling Shutter", checkable=True)
        self._add("dg.snap_release", "Automatically Snap on Release", checkable=True)
        self._add("dg.snap_added", "Automatically Snap Added Points", checkable=True)
        self._add("dg.calc", "Calc Distortion/Camera Geometry...", self.calc if pan is not None else None)
        self._add("dg.snap", "Snap", self.snap if pan is not None else None)
        self._toggle("dg.full_frame", "Full Frame", "full_frame", self.mt._full_frame_changed)

    def overscan_box(self) -> None:
        from rexjaw.ui.extensions.lens_view import show_overscan_box

        show_overscan_box(self.w)

    def _apply(self) -> None:
        if self.panel is not None:
            self.panel.show_matrix = self.o.show_matrix

    def _sync_checks(self) -> None:
        super()._sync_checks()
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
        options = self._menu("Options", ["dg.snap_release", "dg.snap_added",
                                         P("Enable Image Controls", "view.image_controls")])
        calc = self._menu("Calc", ["dg.calc", "dg.overscan_box", None, "lens.calibration", "lens.editor",
                                   "export.lens_stmaps"])
        self._menus = (edit, view, options, calc)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Calc  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "config_menu", None)
        return list(self._menus) + ([cfg] if cfg else [])

    # ----------------------------------------------------------- functions

    def snap(self) -> int:
        """Find the chart's corners on this frame (3DE: snap the matrix)."""
        pan = self.panel
        pan.add_current_frame()
        n = pan.detect()
        self.message(f"Snap: chart found on {n} of {len(pan.frames())} frame(s)")
        return n

    def calc(self):
        pan = self.panel
        if not pan.detections:
            self.snap()
        return pan.calibrate()

    def reset_matrix(self) -> None:
        pan = self.panel
        pan.detections.clear()
        pan.grid_result = None
        pan.frame_list.clear()
        self.w.viewport.update()


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = DistortionWindow(window, mt)
    window.distortion_window = win
    return win
