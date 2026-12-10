"""3DE's Overview window (F1): the footage with the 3D scene rendered over
it, and its own menus, entry for entry as 3DEqualizer4 has them.

Header: the window's name (the control sets), View, Options, Config and the
orange Render menu. The models over the plate are drawn by the plate overlay
(view3d_lineup.PlateOverlay), the 3D points, FOV and point names by the
Manual Tracking window's overlay (track_window.ManualTracking.draw), both
reading this window's options while it is shown.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QMenu

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.extensions.windows_lineup import LineupOptions

ENV = "Overview"


@dataclass
class OverviewOptions(LineupOptions):
    """The Overview window's toggles; it shows what the Lineup window shows,
    without editing."""

    infos: str = "none"
    points3d: str = "none"
    horizon: bool = False


class OverviewWindow(ControlWindow):
    title = "Overview"

    def __init__(self, window, mt):
        super().__init__(window, OverviewOptions())
        self.mt = mt
        self.ctx = getattr(window, "view3d", None)
        self._register()
        self._menus = None
        mt.windows[ENV] = self
        ov = getattr(self.ctx, "plate_overlay", None)
        if ov is not None:
            prev = ov.horizon_hook
            ov.horizon_hook = lambda: (self.o.horizon if getattr(window, "environment", "") == ENV
                                       else (prev() if prev is not None else False))

    def _changed(self) -> None:
        self.w.viewport.update()
        if self.ctx is not None:
            self.ctx.changed.emit()

    def _register(self) -> None:
        s = dict(script=True)
        self._add("ov.anaglyph", "Anaglyph Stereoscopic Rendering", checkable=True)
        self._toggle("ov.show_fov", "Show FOV", "show_fov")
        self._toggle("ov.show_fov_mask", "Show FOV Crop Mask", "show_fov_mask")
        names = self._add("ov.names", "Show Point Names", lambda: self._set(
            "infos", "all" if self.reg.actions["ov.names"].isChecked() else "none"), checkable=True)
        names.setChecked(self.o.infos != "none")
        self._choice("ov.points.", "show_points", (("all_groups", "Of All Pointgroups"),
                                                   ("current", "Of Current Pointgroup"),
                                                   ("selected", "Selected Points Only")))
        self._choice("ov.p3d.", "points3d", (("none", "Not At All"), ("undistorted", "Without Distortion"),
                                             ("distorted", "With Distortion")))
        self._toggle("ov.p3d_perspective", "Show 3D Points Perspectively", "perspective3d")
        self._toggle("ov.p3d_tracked_only", "Show Tracked 3D Points Only", "tracked3d_only")
        self._choice("ov.models.", "models", (("none", "None"), ("current", "Current Point Group Only"),
                                              ("all", "All")))
        self._choice("ov.geo.", "geo", (("none", "None", False), ("current", "Current Point Group Only", False),
                                        ("all", "All", False)))
        self._toggle("ov.horizon", "Show Horizon Line", "horizon")
        self._add("ov.mblur", "Render Motion Blur", checkable=True)
        self._add("ov.remove_rshutter", "Remove Rolling Shutter", checkable=True)
        self._add("ov.overscan", "Overscan", checkable=True)
        self._add("ov.foreground", "Render Foreground Mask", checkable=True)
        self._add("ov.cache", "Cache Rendered Frames", checkable=True)
        for k, text in (("full", "Full 1:1"), ("half", "Half 1:2"), ("quarter", "Quarter 1:4")):
            self._add(f"ov.cache_res.{k}", text, checkable=True)
        self._add("ov.cache_native", "Display Cache in Native Resolution", checkable=True)
        self._add("ov.depth_maps", "Save out Depth Maps...", **s)

    def _sync_checks(self) -> None:
        super()._sync_checks()
        a = self.reg.actions.get("ov.names")
        if a is not None and a.isChecked() != (self.o.infos != "none"):
            a.setChecked(self.o.infos != "none")

    def _build(self) -> None:
        P = self._proxy
        view = self._menu("View", [
            "ov.anaglyph", "ov.show_fov", "ov.show_fov_mask", "ov.names",
            ("Show Points", ["ov.points.all_groups", "ov.points.current", "ov.points.selected"]),
            ("Show 3D Points", ["ov.p3d.none", "ov.p3d.undistorted", "ov.p3d.distorted"]),
            "ov.p3d_perspective", "ov.p3d_tracked_only",
            ("Show 3D Models", ["ov.models.none", "ov.models.current", "ov.models.all"]),
            ("Show Geo", ["ov.geo.none", "ov.geo.current", "ov.geo.all"]),
            "ov.horizon", "mt.images_dragging", P("Undistort Footage", "view.lens_undistort"),
            "ov.mblur", "ov.remove_rshutter", "ov.overscan", "ov.foreground"])
        options = self._menu("Options", [
            "ov.cache", ("Cache Resolution", ["ov.cache_res.full", "ov.cache_res.half", "ov.cache_res.quarter"]),
            "ov.cache_native"])
        render = self._menu("Render", ["ov.depth_maps", P("Save out Rendered Frames...", "pipeline.render_overlay")],
                            script=True)
        for a in render.actions():
            a.setProperty("orange", True)
        self._menus = (view, options, render)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: View  Options  Config  Render (orange)."""
        if self._menus is None:
            self._build()
        view, options, render = self._menus
        cfg = getattr(self.w, "config_menu", None)
        return [view, options] + ([cfg] if cfg else []) + [render]


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = OverviewWindow(window, mt)
    window.overview_window = win
    return win
