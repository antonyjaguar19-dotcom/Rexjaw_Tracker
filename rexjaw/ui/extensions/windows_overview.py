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

import numpy as np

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
    anaglyph: bool = False         # View > Anaglyph Stereoscopic Rendering
    overscan: bool = False         # View > Overscan
    foreground: bool = False       # View > Render Foreground Mask
    cache: bool = False            # Options > Cache Rendered Frames
    cache_res: str = "full"        # Options > Cache Resolution
    cache_native: bool = False     # Options > Display Cache in Native Resolution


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
            ov.foreground_hook = lambda: self._here() and self.o.foreground
        window.proxy_hook = lambda: ({"full": 1, "half": 2, "quarter": 4}[self.o.cache_res]
                                     if self._here() and self.o.cache else 1)
        window.anaglyph_hook = self._anaglyph

    def _here(self) -> bool:
        return getattr(self.w, "environment", "") == ENV

    def _anaglyph(self, cam, frame, proxy, img):
        """Red from this camera's plate, green and blue from its stereo partner's."""
        if not (self._here() and self.o.anaglyph):
            return img
        p = self.w.session.project
        partner = p.try_find(cam.stereo_partner_id) if getattr(cam, "stereo_partner_id", "") else None
        if partner is None or not partner.footage:
            return img
        f2 = int(round((frame * (cam.sync_rate or 1.0) + cam.frame_offset - partner.frame_offset)
                       / (partner.sync_rate or 1.0)))
        other = self.w.plates.frame_blocking(partner, f2, proxy)
        if other is None or other.shape[:2] != img.shape[:2]:
            return img
        out = img.copy()
        if out.ndim == 3 and out.shape[2] >= 3 and other.ndim == 3 and other.shape[2] >= 3:
            from rexjaw.ui.start_dirs import NUMBERS

            k = float(NUMBERS.get("anaglyph_correction", 0.0))   # Preferences: Anaglyph Correction
            if k > 0:
                lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
                la, lb = img[..., :3] @ lum, other[..., :3] @ lum
                out[..., 0] = (1 - k) * img[..., 0] + k * la
                out[..., 1] = (1 - k) * other[..., 1] + k * lb
                out[..., 2] = (1 - k) * other[..., 2] + k * lb
            else:
                out[..., 1:3] = other[..., 1:3]
        return out

    def _redisplay(self) -> None:
        self.w._show_frame(int(self.w.playback.frame))
        self._changed()

    def set_overscan(self) -> None:
        self.o.overscan = self.reg.actions["ov.overscan"].isChecked()
        vp = self.w.viewport
        vp.fit()
        if self.o.overscan:
            vp.xf.zoom_about(vp.width() / 2.0, vp.height() / 2.0, 0.6)
            vp.view_changed.emit()
            vp.update()

    def set_cache(self) -> None:
        """Cache Rendered Frames: every frame of the camera read into the
        cache at the Cache Resolution (Overview only)."""
        self._redisplay()
        cam = self.w.active_camera()
        if cam is None or not cam.footage or not self.o.cache:
            return
        proxy = self.w._proxy_for(cam)
        frames = list(range(int(cam.first_frame), int(cam.last_frame) + 1))
        self.w.plates.prefetch(cam, frames, proxy)
        if self.o.cache_native:
            self.w.viewport.one_to_one()

    def depth_maps(self, folder=None, scale: int = 1) -> int:
        from PySide6.QtWidgets import QFileDialog, QMessageBox, QProgressDialog

        from rexjaw.core.render.depth import write_depth_maps

        cam = self.w.active_camera()
        if cam is None or not self.w.session.project.meshes:
            QMessageBox.information(self.w, "Save out Depth Maps", "Needs a camera and 3D models.")
            return 0
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self.w, "Save out Depth Maps")
            if not folder:
                return 0
        first, last = int(cam.first_frame), int(cam.last_frame)
        dlg = QProgressDialog("Rendering depth maps...", "Cancel", 0, last - first + 1, self.w)
        dlg.setMinimumDuration(500)

        def prog(i, n):
            dlg.setValue(i)
            return not dlg.wasCanceled()
        files = write_depth_maps(self.w.session.project, cam, folder, first, last, scale, prog)
        dlg.close()
        self.w.statusBar().showMessage(f"{len(files)} depth map(s) written to {folder}", 6000)
        return len(files)

    def _changed(self) -> None:
        self.w.viewport.update()
        if self.ctx is not None:
            self.ctx.changed.emit()

    def _register(self) -> None:
        s = dict(script=True)
        self._toggle("ov.anaglyph", "Anaglyph Stereoscopic Rendering", "anaglyph", self._redisplay)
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
        self._choice("ov.geo.", "geo", (("none", "None"), ("current", "Current Point Group Only"), ("all", "All")),
                     self._changed)
        self._toggle("ov.horizon", "Show Horizon Line", "horizon")
        self._toggle("ov.mblur", "Render Motion Blur", "mblur", self._changed)
        self._add("ov.remove_rshutter", "Remove Rolling Shutter",
                  lambda: getattr(self.w, "rs_view", None) and self.w.rs_view.toggle("ov.remove_rshutter"),
                  checkable=True)
        self._add("ov.overscan", "Overscan", self.set_overscan, checkable=True)
        self._toggle("ov.foreground", "Render Foreground Mask", "foreground")
        self._toggle("ov.cache", "Cache Rendered Frames", "cache", self.set_cache)
        self._choice("ov.cache_res.", "cache_res", (("full", "Full 1:1"), ("half", "Half 1:2"),
                                                     ("quarter", "Quarter 1:4")), self.set_cache)
        self._toggle("ov.cache_native", "Display Cache in Native Resolution", "cache_native", self.set_cache)
        self._add("ov.depth_maps", "Save out Depth Maps...", self.depth_maps, **s)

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
        from rexjaw.ui.menu_look import orange

        render = self._menu("Render", ["ov.depth_maps", P("Save out Rendered Frames...", "pipeline.render_overlay")],
                            script=True)
        for a in render.actions():
            orange(a)
        self._menus = (view, options, render)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: View  Options  Config  Render (orange)."""
        if self._menus is None:
            self._build()
        view, options, render = self._menus
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
        return [view, options] + ([cfg] if cfg else []) + [render]


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = OverviewWindow(window, mt)
    window.overview_window = win
    return win
