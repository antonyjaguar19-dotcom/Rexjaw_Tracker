"""View > Remove Rolling Shutter (Distortion Grid, Lineup, 3D Orientation and
Overview windows): the plate shown as a global-shutter camera would have
seen it (rexjaw/core/geometry/rs_warp.py). The four menu entries are one
switch. Undistort Footage takes the view's warp first: the two are not
combined.

The same view warp shows a Long-Lat Conversion camera (Attribute Editor)
as its regular image (rexjaw/core/geometry/longlat.py), stretched over the
plate's frame."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("rexjaw.rs_view")

ACTIONS = ("dg.remove_rshutter", "lu.remove_rshutter", "or.remove_rshutter", "ov.remove_rshutter")


class RSView:
    def __init__(self, window):
        self.w = window
        self.on = False
        self._owns = False
        self._key = None
        window.session.subscribe(self.update)
        window.playback.frame_changed.connect(lambda _f: self.update())
        window.active_camera_changed.connect(lambda _c: self.update())

    def toggle(self, aid: str) -> None:
        a = self.w.reg.actions.get(aid)
        self.set_on(bool(a.isChecked()) if a is not None else not self.on)

    def set_on(self, on: bool) -> None:
        self.on = bool(on)
        for aid in ACTIONS:
            a = self.w.reg.actions.get(aid)
            if a is not None and a.isChecked() != self.on:
                a.blockSignals(True)
                a.setChecked(self.on)
                a.blockSignals(False)
        self._key = None
        self.update()

    def _lens_owns(self) -> bool:
        lv = self.w.extensions.get("lens_view") if hasattr(self.w, "extensions") else None
        return bool(lv is not None and getattr(lv, "_owns_warp", False))

    def _llc(self, cam) -> bool:
        from rexjaw.core.geometry import longlat as LL

        vp = self.w.viewport
        W, H, rw, rh, ha = LL.params(cam)
        sx, sy = W / rw, H / rh
        self._owns = True
        vp.set_warp(LL.warp_map(cam), (0, 0, W, H),
                    plate_to_view=lambda xy: LL.longlat_to_regular(xy, W, H, rw, rh, ha) * (sx, sy),
                    view_to_plate=lambda xy: LL.regular_to_longlat(np.asarray(xy, float) / (sx, sy),
                                                                    W, H, rw, rh, ha))
        return True

    def update(self) -> None:
        from rexjaw.core.geometry import rs_warp

        vp = self.w.viewport
        cam = self.w.active_camera()
        if cam is not None and getattr(cam, "llc_enabled", False) and cam.width and not self._lens_owns():
            try:
                self._llc(cam)
            except Exception:
                log.exception("long-lat view")
            return
        if not self.on or cam is None or not rs_warp.active(cam) or self._lens_owns():
            if self._owns:
                vp.set_warp(None)
                self._owns = False
            if self.on and cam is not None and not rs_warp.active(cam):
                self.w.statusBar().showMessage(
                    "Remove Rolling Shutter: the camera needs Rolling Shutter on, a readout time and a "
                    "camera path", 5000)
            return
        frame = float(self.w.playback.frame)
        self._key = None
        p = self.w.session.project
        try:
            uv = rs_warp.warp_map(p, cam, frame)
        except Exception:
            log.exception("rolling shutter warp")
            return
        self._owns = True
        vp.set_warp(uv, (0, 0, cam.width, cam.height),
                    plate_to_view=lambda xy, c=cam, f=frame: rs_warp.global_of_plate(p, c, f, xy),
                    view_to_plate=lambda xy, c=cam, f=frame: rs_warp.plate_of_global(p, c, f, xy))


def install(window):
    if not hasattr(window, "viewport"):
        return None
    rv = RSView(window)
    window.rs_view = rv
    return rv
