"""Geometry over the plate, compare tools, plate projection and lineup.

Plate overlay (2D view): the scene's meshes through the solved camera and the
lens distortion (and the lens team's undistorted-view warp), as wireframe,
shaded, transparent or textured with the plate projected from a reference
frame. Compare: wipe (overlay left of a line, moved with View > Geometry over
plate > Move wipe left / right), flicker (overlay on/off) and difference (|reference plate
projected through the geometry - current plate|: black where solve and
geometry agree). Other cameras' cones are drawn over the plate too.

Lineup (Alt+M): click a mesh vertex or a spot on a mesh (3D view, or near a
projected vertex in the 2D view), then click where it belongs on the plate.
With 4+ points the mesh is aligned at once (same undo step). Entries are
stored in Mesh.lineup (format in rexjaw/core/geometry/lineup.py).

Hotkeys: Shift+W cycles the overlay mode, Ctrl+Shift+V cycles the compare
mode, Shift+F toggles flicker, Shift+P projects the plate onto geometry in the
3D views, Alt+M toggles lineup mode.
"""
from __future__ import annotations

import logging
import time

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QMessageBox

from rexjaw.core.commands import SetData
from rexjaw.core.geometry import heavy, lineup, plate_proj, xform
from rexjaw.ui.extensions.track_tools import AltSelects
from rexjaw.ui.view3d.context import COMPARE_MODES, OVERLAY_MODES, get_context
from rexjaw.ui.view3d.scene_draw import (camera_depth, display_data, draw_mesh_batches, effective_alpha, frustum_lines,
                                        grid_lines, grid_spacing, hex_rgba, scene_extent)

log = logging.getLogger("rexjaw.view3d")

_SEL = QColor(255, 163, 61)


def _qcol(rgba, a=None) -> QColor:
    c = QColor.fromRgbF(*[float(v) for v in rgba[:3]])
    c.setAlphaF(float(rgba[3] if a is None else a))
    return c


GRID_MIN_GAP_PX = 8.0
HORIZON_BANDS_DEG = (0.3, 0.7, 1.2, 1.8, 2.6)      # distant lines just below the horizon
SKY_STEPS_DEG = (1, 2, 5, 10, 15, 30, 45)          # angular spacing of the sky crosses / ground dots
SKY_MIN_GAP_PX = 60.0


def directions(azimuth_deg, elevation_deg) -> np.ndarray:
    """(n, 3) unit world directions (Y up) for azimuth (about Y) and elevation."""
    az = np.radians(np.asarray(azimuth_deg, np.float64))
    el = np.radians(np.asarray(elevation_deg, np.float64))
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], -1)


def sky_step(px_per_deg: float) -> float:
    """Angular spacing (degrees) of the sky / ground markers: the finest step
    from SKY_STEPS_DEG that keeps them SKY_MIN_GAP_PX apart on screen."""
    for st in SKY_STEPS_DEG:
        if st * px_per_deg >= SKY_MIN_GAP_PX:
            return float(st)
    return float(SKY_STEPS_DEG[-1])


def sky_markers(step_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(sky, ground) unit directions on an azimuth / elevation grid of
    ``step_deg``: above the horizon (crosses) and below it (dots)."""
    el = np.arange(step_deg, 90.0 - 1e-6, step_deg)
    az = np.arange(0.0, 360.0 - 1e-6, step_deg)
    A, E = np.meshgrid(az, el)
    sky = directions(A.ravel(), E.ravel())
    return sky, sky * np.array([1.0, -1.0, 1.0])


def near_ground(pieces, cam_pos, step: float, focal_px: float, min_px: float = GRID_MIN_GAP_PX) -> np.ndarray:
    """Mask of (n, 2, 3) ground-plane (y = 0) grid pieces to keep when the
    distant grid is off: towards the horizon the gap between neighbouring grid
    lines shrinks as h * step / (h^2 + d^2) radians (camera height h, ground
    distance d); pieces where it is under ``min_px`` screen pixels are dropped,
    so the grid ends where it would bunch up. A camera on the plane keeps all."""
    pieces = np.asarray(pieces, np.float64)
    h = abs(float(cam_pos[1]))
    if len(pieces) == 0 or h < 1e-9:
        return np.ones(len(pieces), bool)
    mid = pieces.mean(1)
    d2 = (mid[:, 0] - cam_pos[0]) ** 2 + (mid[:, 2] - cam_pos[2]) ** 2
    return focal_px * h * float(step) / (h * h + d2) >= min_px


def _qlines(w, clip=None) -> list:
    """QLineF list of the finite (n, 2, 2) widget segments, for one drawLines call.
    clip (width, height): drop segments wholly outside the widget first (the
    horizon rings have 1440 segments, most of them off screen)."""
    w = np.asarray(w, np.float64).reshape(-1, 4)
    w = w[np.all(np.isfinite(w), 1)]
    if clip is not None and len(w):
        cw, ch = clip
        x0, x1 = np.minimum(w[:, 0], w[:, 2]), np.maximum(w[:, 0], w[:, 2])
        y0, y1 = np.minimum(w[:, 1], w[:, 3]), np.maximum(w[:, 1], w[:, 3])
        w = w[(x1 >= -2) & (x0 <= cw + 2) & (y1 >= -2) & (y0 <= ch + 2)]
    return [QLineF(a, b, c, d) for a, b, c, d in w.tolist()]


def _polygons_shown(m) -> bool:
    """3DE: a model's own Show Polygons decides, whatever mode the view is in."""
    return bool(m.visible and m.show_polygons)


class PlateOverlay:
    """viewport overlay fn(painter, xf, frame)."""

    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)
        self.vp = window.viewport
        self.r = None
        self.r_ctx = None
        self.gl_failed = False
        self.mesh_filter = None        # fn(mesh) -> bool: which models are drawn (None: all)
        self.horizon_hook = None       # fn() -> bool: draw the horizon outside the Lineup environment
        self.foreground_hook = None    # fn() -> bool: Render Foreground Mask (models white over black)
        self.cameras_hook = None       # fn() -> bool: the Lineup window's Show Cameras
        self.mblur_hook = None         # fn() -> bool: Render Motion Blur of the plate window shown
        self.rs_hook = None            # fn() -> bool: Show Rolling Shutter/Time Shift of the window shown
        self.flicker_timer = QTimer(window)
        self.flicker_timer.timeout.connect(self.vp.update)
        self.ctx.changed.connect(self._settings_changed)
        self._settings_changed()

    def _settings_changed(self) -> None:
        s = self.ctx.settings
        if s.compare == "flicker" and s.overlay_mode != "off":
            self.flicker_timer.start(max(40, int(s.flicker_ms)))
        else:
            self.flicker_timer.stop()
        self.vp.update()

    # ------------------------------------------------------------ mapping

    def to_widget(self, px: np.ndarray, xf) -> np.ndarray:
        v = self.vp.plate_to_view(np.asarray(px, np.float64).reshape(-1, 2))
        wx, wy = xf.image_to_widget(v[:, 0], v[:, 1])
        return np.stack([np.asarray(wx, np.float64), np.asarray(wy, np.float64)], 1)

    def view(self):
        return self.ctx.camera_view()

    def world_to_widget(self, view, pts, xf, fallback: bool = False):
        """(widget xy (N, 2), in front (N,)) of world points, robust far off the plate.

        On the undistorted plate the view shows ideal pixels: the pinhole projection
        is exact there. On the plate as shot the lens model only holds near the plate:
        points whose distortion does not round-trip (beyond the fold, far outside)
        get NaN, or with ``fallback`` their pinhole position (for triangle corners,
        whose faces would otherwise collapse to a corner of the view)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        ideal, front = view.project_ideal(pts)
        if self.vp.warp is not None or not view.distorting:
            vc = ideal.copy()
        else:
            # behind the camera: nothing to distort; on the plate the lens model
            # holds, so only points off it need the round-trip check (a lidar
            # scan has 100k+ vertices: this is most of the work)
            vc = np.full_like(ideal, np.nan)
            size = np.array([view.width, view.height], np.float64)
            # far off the plate (more than a plate width/height beyond it) the
            # lens model means nothing: no distortion, no round trip; those
            # points are dropped like the ones that fail the round trip
            far = front & np.any((ideal < -size) | (ideal > 2.0 * size), axis=1)
            near = front & ~far
            vc[near] = view.distort(ideal[near])
            check = near & ~np.all((ideal >= 0) & (ideal <= size), axis=1)
            bad = np.zeros(len(ideal), bool)
            with np.errstate(invalid="ignore"):
                if check.any():
                    back = view.undistort(vc[check])
                    bad[check] = ~(np.linalg.norm(back - ideal[check], axis=1) < 0.5)
                bad |= near & np.any((vc < -0.5 * size) | (vc > 1.5 * size), axis=1)
                bad |= far
            if fallback == "both":
                fb = vc.copy()
                fb[bad] = ideal[bad]
                vc[bad] = np.nan
                vc[~front] = np.nan
                fb[~front] = np.nan
                return self._to_w(xf, vc), self._to_w(xf, fb), front
            vc[bad] = ideal[bad] if fallback else np.nan
        vc[~front] = np.nan
        if fallback == "both":
            w = self._to_w(xf, vc)
            return w, w, front
        return self._to_w(xf, vc), front

    @staticmethod
    def _to_w(xf, vc):
        wx, wy = xf.image_to_widget(vc[:, 0], vc[:, 1])
        return np.stack([np.asarray(wx, np.float64), np.asarray(wy, np.float64)], 1)

    @staticmethod
    def _depth(view, V) -> np.ndarray:
        """Camera depth of world points (no lens projection needed)."""
        w2c = view.world2cam
        return -(V @ w2c[2, :3] + w2c[2, 3])

    def _mesh_verts(self, m, md) -> np.ndarray:
        """World positions of a model's (display) vertices, kept while the model,
        its data and its placement stay the same (a scan does not move per frame)."""
        M = self.ctx.mesh_world(m)
        key = (m.id, id(md), len(md.vertices), M.tobytes())
        cache = self.__dict__.setdefault("_vcache", {})
        hit = cache.get(m.id)
        if hit is not None and hit[0] == key:
            return hit[1]
        V = xform.apply(M, md.vertices)
        cache[m.id] = (key, V)
        return V

    def _mesh_proj(self, view, xf, m, md):
        """(world vertices, widget xy (NaN where the lens model fails), widget xy
        with the pinhole fallback, in front, depth) of a model, once per paint."""
        cache = self.__dict__.setdefault("_pcache", {})
        # the same projection while nothing it depends on changed (a hover or a
        # playhead redraw): project edits bump the session revision, the camera
        # and the view transform are compared directly
        x0, y0 = xf.image_to_widget(0.0, 0.0)
        x1, y1 = xf.image_to_widget(1000.0, 1000.0)
        key = (id(md), len(md.vertices), getattr(self.ctx.session, "revision", None), view.frame,
               view.world2cam.tobytes(), float(view.fx), float(view.fy), float(view.cx), float(view.cy),
               view.width, view.height, xf.ww, xf.wh, float(x0), float(y0), float(x1), float(y1),
               self.vp.warp is not None, self.ctx.mesh_world(m).tobytes(),
               getattr(view.lens, "model", None), repr(getattr(view.lens, "distortion", None)))
        hit = cache.get(m.id)
        if hit is not None and hit[0] == key:
            return hit[1]
        V = self._mesh_verts(m, md)
        wv, wfb, front = self.world_to_widget(view, V, xf, fallback="both")
        out = (V, wv, wfb, front, self._depth(view, V))
        cache[m.id] = (key, out)
        return out

    # ------------------------------------------------------------ drawing

    def __call__(self, p, xf, frame) -> None:
        ctx = self.ctx
        s = ctx.settings
        cam = ctx.camera()
        if cam is None or not xform.has_motion(cam):
            return
        view = ctx.camera_view(cam, frame)
        if self.foreground_hook is not None and self.foreground_hook():
            self._draw_foreground(p, xf, view, frame)
            return
        lineup_env = getattr(self.w, "environment", "") == "Lineup"
        mode = s.overlay_mode
        show = mode != "off" and bool(self.meshes())
        if show and s.compare == "flicker" and int(time.monotonic() * 1000 / max(40, s.flicker_ms)) % 2:
            show = False
        clip = None
        if show and s.compare == "wipe":
            clip = QRectF(0, 0, xf.ww * float(s.wipe_pos), xf.wh)
        if show:
            p.save()
            if clip is not None:
                p.setClipRect(clip)
            drew_gl = False
            if any(_polygons_shown(m) for m in self.meshes()):
                drew_gl = self._draw_gl(p, xf, view, mode, clip)
            if self.mblur_hook is not None and self.mblur_hook():
                self._draw_blur(p, xf, cam, frame)
            elif mode == "wireframe" or not drew_gl:
                self._draw_wire(p, xf, view, shaded_alpha=(0.5 if drew_gl else 1.0))
            elif mode != "projected" and s.compare != "difference":
                self._draw_wire(p, xf, view, alpha=1.0, shaded_alpha=0.5)   # wireframe models stay full
            else:
                self._draw_wire(p, xf, view, alpha=1.0, shaded_alpha=0.0)   # wireframe models keep their lines
            p.restore()
        if s.compare == "wipe" and mode != "off":
            x = xf.ww * float(s.wipe_pos)
            p.setPen(QPen(QColor(235, 235, 228), 1, Qt.DashLine))
            p.drawLine(QPointF(x, 0), QPointF(x, xf.wh))
        # grid and frame lines on top of the geometry, as in 3DE's lineup view
        if (s.plate_grid or s.plate_axes) and lineup_env:
            self._draw_grid(p, xf, view)
        pj = self.ctx.project
        # the project's Show Vertical Horizon Lines / Show Horizon Crosses add to
        # the horizon display; on their own they draw nothing (as in 3DE)
        if ((s.horizon or s.sky_markers) and lineup_env) or (self.horizon_hook is not None and self.horizon_hook()):
            self._draw_horizon(p, xf, view)
        if s.ref_lines and lineup_env:
            self._draw_ref_lines(p, xf, view)
        lu = getattr(self.w, "lineup_window", None)
        if lineup_env and (s.frame_lines or (lu is not None and lu.o.show_fov)):
            self._draw_frame(p, xf, view, cam)
        if self.rs_hook is not None and self.rs_hook():
            self._draw_rs(p, xf, cam, frame)
        if s.show_frustums or (self.cameras_hook is not None and self.cameras_hook()):
            self._draw_cones(p, xf, view, cam)
        self._draw_lineup(p, xf, view, cam, frame)
        if s.compare != "off" and mode != "off":
            p.setPen(QColor(235, 235, 228))
            p.drawText(8, 34, f"compare: {s.compare}")

    # an edge longer than this many widget pixels is drawn in pieces, so it
    # bends with the lens; shorter ones (all of a lidar scan) are straight
    BEND_PX = 24.0
    BEND_PIECES = 8

    def wire_segments(self, view, xf, m, depth: bool = False) -> np.ndarray:
        """(S, 2, 2) widget segments of a mesh's wireframe over the plate.

        Every vertex is projected once and shared by its edges (a dense scan has
        hundreds of thousands); only long edges are cut into pieces to follow the
        lens. Segments that are off the view or behind the camera are dropped.
        With ``depth`` each end also carries its camera depth: (S, 2, 3)."""
        md = display_data(self.ctx, m)              # a lidar scan: its lighter copy
        edges = np.asarray(md.edges)
        if not len(edges) and not len(md.tris) and len(md.vertices):
            # a point cloud: every point a dot (a one-pixel stroke)
            wv, _front = self.world_to_widget(view, xform.apply(self.ctx.mesh_world(m), md.vertices), xf)
            ok = np.isfinite(wv).all(1) & (wv[:, 0] >= 0) & (wv[:, 0] <= xf.ww) & (wv[:, 1] >= 0)                 & (wv[:, 1] <= xf.wh)
            a = wv[ok]
            return np.stack([a, a + np.array([1.2, 0.0])], 1)
        if not len(edges):
            return np.zeros((0, 2, 3 if depth else 2))
        V, wv, _wfb, _front, dep = self._mesh_proj(view, xf, m, md)
        if depth:
            # the camera depth rides along as a third coordinate
            wv = np.c_[wv, dep]
        e0, e1 = edges[:, 0], edges[:, 1]
        fin = np.isfinite(wv).all(1)
        a, b = wv[e0], wv[e1]                                         # (E, 2) each
        ok = fin[e0] & fin[e1]
        # off the view (bounding box of the edge outside the widget): dropped
        ok &= (np.maximum(a[:, 0], b[:, 0]) >= -2) & (np.minimum(a[:, 0], b[:, 0]) <= xf.ww + 2)
        ok &= (np.maximum(a[:, 1], b[:, 1]) >= -2) & (np.minimum(a[:, 1], b[:, 1]) <= xf.wh + 2)
        if view.distorting and self.vp.warp is None:
            d = b - a
            long_ = ok & ((d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) > self.BEND_PX * self.BEND_PX)
            short = ok & ~long_
            seg = np.stack([a[short], b[short]], 1)
            if long_.any():
                pieces = plate_proj.edge_samples(V, edges[long_], self.BEND_PIECES)
                pw = self.world_to_widget(view, pieces, xf)[0]
                if depth:
                    pw = np.c_[pw, self._depth(view, pieces.reshape(-1, 3))]
                pw = pw.reshape(-1, 2, wv.shape[1])
                seg = np.concatenate([seg, pw[np.all(np.isfinite(pw), (1, 2))]])
            return seg
        return np.stack([a[ok], b[ok]], 1)

    HEAVY_EDGES = 20000

    def wire_indexed(self, view, xf, m, depth: bool = False):
        """(widget vertices (V, 2), usable (V,), edges (E, 2)) of a heavy scan, for
        drawing by index on the GPU; None for a light model or a point cloud
        (wire_segments draws those). A scan's edges are all short on screen, so
        they are drawn straight, without bending with the lens."""
        md = display_data(self.ctx, m)
        edges = np.asarray(md.edges)
        if len(edges) < self.HEAVY_EDGES:
            return None
        _V, wv, _wfb, _front, dep = self._mesh_proj(view, xf, m, md)
        ok = np.isfinite(wv).all(1)
        if depth:
            wv = np.c_[wv, dep]
            ok &= np.isfinite(dep)
        return np.where(ok[:, None], wv, 0.0), ok, edges

    def meshes(self) -> list:
        """Models drawn over the plate (the Lineup window's Show 3D Models filter)."""
        keep = self.mesh_filter
        return [m for m in self.ctx.project.meshes if keep is None or keep(m)]

    def _draw_foreground(self, p, xf, view, frame) -> None:
        """Render Foreground Mask: black, the models' polygons filled white."""
        from PySide6.QtGui import QPolygonF

        from rexjaw.core.geometry.loader import try_mesh_data

        p.save()
        p.fillRect(QRectF(0, 0, xf.ww, xf.wh), QColor(0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255))
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for m in self.meshes():
            if not m.visible:
                continue
            md = try_mesh_data(self.ctx.project, m, frame)
            if md is None or not len(md.tris):
                continue
            V = xform.apply(xform.mesh_to_world(self.ctx.project, m, frame), md.vertices)
            px, front = view.project(V)
            wx, wy = xf.image_to_widget(px[:, 0], px[:, 1])
            W = np.stack([np.asarray(wx, float), np.asarray(wy, float)], 1)
            for t in np.asarray(md.tris, int):
                if not front[t].all() or not np.all(np.isfinite(W[t])):
                    continue
                p.drawPolygon(QPolygonF([QPointF(*W[i]) for i in t]))
        p.restore()

    def _draw_wire(self, p, xf, view, alpha=1.0, shaded_alpha=None) -> None:
        s = self.ctx.settings
        layers = []
        occluders = []      # (widget xy, depth, triangles) of the models whose faces hide lines
        gpu = []            # (model, display data, rgba, width, hidden lines) drawn wholly on the GPU
        gpu_ok = self._gl_usable() and self._gpu_wire_ok(view)
        for m in self.meshes():
            if not m.visible:
                continue
            # 3DE: a selected model looks as it always does; the Object Browser shows the selection
            shaded_here = shaded_alpha is not None and _polygons_shown(m)
            if not getattr(m, "show_lines", True):
                continue
            if gpu_ok:
                md = display_data(self.ctx, m)
                if len(md.edges):
                    a = shaded_alpha if shaded_here else alpha
                    rgba = hex_rgba(m.color)[:3] + (a * max(0.0, min(1.0, float(s.wire_opacity))),)
                    gpu.append((m, md, rgba, max(0.5, float(s.wire_width)),
                                bool(getattr(m, "hidden_lines", False)) and len(md.tris) > 0))
                    continue
            hide = self._gl_usable() and self._holdout(view, xf, m, occluders)
            seg = self.wire_indexed(view, xf, m, hide) if self._gl_usable() else None
            if seg is None:
                seg = self.wire_segments(view, xf, m, hide)
                if not len(seg):
                    continue
            a = shaded_alpha if shaded_here else alpha
            rgba = hex_rgba(m.color)[:3] + (a * max(0.0, min(1.0, float(s.wire_opacity))),)
            layers.append((seg, rgba, max(0.5, float(s.wire_width))))
        if gpu and not self._wire_gpu(p, xf, view, gpu):
            # the GPU path failed: draw those models the long way
            for m, _md, rgba, wd, hide in gpu:
                h = hide and self._holdout(view, xf, m, occluders)
                seg = self.wire_indexed(view, xf, m, h)
                if seg is None:
                    seg = self.wire_segments(view, xf, m, h)
                    if not len(seg):
                        continue
                layers.append((seg, rgba, wd))
        if not layers:
            return
        if self._wire_gl(p, xf, layers, occluders):
            return
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for seg, rgba, wd in layers:
            if isinstance(seg, tuple):                   # indexed: back to segments
                wv, ok, edges = seg
                e = edges[ok[edges[:, 0]] & ok[edges[:, 1]]]
                seg = np.stack([wv[e[:, 0]], wv[e[:, 1]]], 1)
            seg = np.asarray(seg)[..., :2]
            p.setPen(QPen(QColor.fromRgbF(*rgba), wd))
            p.drawLines(_qlines(seg, (xf.ww, xf.wh)))

    RS_GAIN = 1.0

    def rs_shift(self, cam, frame):
        """(mid-frame pixels, rolling-shutter pixels) of the calculated points:
        where each is at the middle of the frame and where the rolling shutter
        puts it (the row it lands on is exposed earlier or later)."""
        pts, X = xform.solved_points_world(self.ctx.project, frame)
        if not len(X):
            return np.zeros((0, 2)), np.zeros((0, 2))
        w, h = self.ctx.plate_size(cam)
        mid, ok = xform.camera_view(self.ctx.project, cam, frame, w, h).project(X)
        rs, ok2 = xform.rolling_shutter_project(self.ctx.project, cam, frame, X, w, h)
        k = ok & ok2 & np.isfinite(mid).all(1) & np.isfinite(rs).all(1)
        return mid[k], rs[k]

    def _draw_rs(self, p, xf, cam, frame) -> None:
        mid, rs = self.rs_shift(cam, frame)
        if not len(mid):
            return
        a, b = self.to_widget(mid, xf), self.to_widget(mid + (rs - mid) * self.RS_GAIN, xf)
        p.save()
        p.setPen(QPen(QColor(90, 220, 255), 1.5))
        p.drawLines(_qlines(np.stack([a, b], 1)))
        p.restore()

    MBLUR_SAMPLES = 7
    MBLUR_SHUTTER = 0.5                # of a frame, centred on it

    def blur_views(self, cam, frame) -> list:
        """Camera views at the sub-frame times the shutter is open."""
        n = int(getattr(self.ctx.project, "mblur_samples", self.MBLUR_SAMPLES))     # project setting
        shutter = float(getattr(cam, "shutter_angle", self.MBLUR_SHUTTER * 360.0)) / 360.0  # camera setting
        offs = np.linspace(-0.5, 0.5, max(2, n)) * shutter
        views = [self.ctx.camera_view(cam, float(frame) + float(o)) for o in offs]
        return [v for v in views if v is not None]

    def _draw_blur(self, p, xf, cam, frame) -> None:
        """Render Motion Blur: the wireframe at the sub-frame camera poses,
        each faint, so moving edges smear the way the plate does."""
        views = self.blur_views(cam, frame)
        for v in views:
            self._draw_wire(p, xf, v, alpha=min(1.0, 2.0 / max(1, len(views))))

    def _gl_usable(self) -> bool:
        return not self.gl_failed and bool(getattr(self.vp, "_gl_ok", False))

    def _holdout(self, view, xf, m, occluders) -> bool:
        """3DE's Hidden Lines (3D Model attribute): the model's faces hide its
        lines behind them on the plate too, so only the near side's edges and
        vertices show. Adds the model's faces to ``occluders``; False when the
        model has it off or has no faces."""
        if not getattr(m, "hidden_lines", False):
            return False
        md = display_data(self.ctx, m)
        if not len(md.tris):
            return False
        _V, _wv, w, front, d = self._mesh_proj(view, xf, m, md)
        tris = np.asarray(md.tris)
        fin = front & np.isfinite(w[:, 0]) & np.isfinite(w[:, 1])
        if fin.all():               # the usual case: every face usable, no per-face test
            occluders.append((w, d, tris))
            return True
        if not fin.any():
            return True
        # the faces with every corner usable; the same set from frame to frame
        # until a vertex crosses behind the camera or off the lens model
        cache = self.__dict__.setdefault("_keep_cache", {})
        key = (id(md), hash(np.packbits(fin).tobytes()))
        hit = cache.get(m.id)
        if hit is not None and hit[0] == key:
            kept = hit[1]
        else:
            kept = tris[fin[tris].all(1)]
            cache[m.id] = (key, kept)
        if len(kept):
            occluders.append((np.where(fin[:, None], w, 0.0), np.where(fin, d, np.nan), kept))
        return True

    def _gpu_wire_ok(self, view) -> bool:
        """Wireframes are placed on the GPU (pinhole, or through the lens grid on
        the plate as shot) unless that failed once on this machine."""
        return not getattr(self, "_gpu_wire_broken", False)

    def _pinhole(self, view) -> bool:
        """The plate shows ideal pixels: the undistorted plate, or a camera with
        no lens model and no mirroring. Otherwise the lens grid places vertices."""
        return self.vp.warp is not None or (not view.distorting and not view.mirrored)

    LENS_GRID = (241, 136)      # nodes across, down over three plates each way
    GRID_TOL = 0.1              # plate pixels a grid cell may be off before the CPU takes over

    def _lens_grid(self, view):
        """Where the lens model puts each ideal plate pixel, on a grid over
        [-W, 2W] x [-H, 2H] (the reach world_to_widget gives the lens model):
        (key, (ny, nx, 4) float32 plate x, y, usable, 0, domain). A node the
        model cannot place (no round trip, far off the plate) keeps its ideal
        pixel and is marked unusable, as world_to_widget does per vertex.
        Rebuilt only when the lens maps pixels differently."""
        W, H = float(view.width), float(view.height)
        probe = np.array([[x, y] for x in (0.0, 0.25 * W, 0.5 * W, W, -0.7 * W, 1.7 * W)
                          for y in (0.0, 0.3 * H, 0.5 * H, H, -0.7 * H, 1.7 * H)])
        with np.errstate(all="ignore"):
            pv = np.round(np.nan_to_num(view.distort(probe), nan=-1e9), 5)
        key = (W, H, view.mirrored, pv.tobytes())
        hit = getattr(self, "_lens_grid_cache", None)
        if hit is not None and hit[0] == key:
            return hit
        nx, ny = self.LENS_GRID
        dom = (-W, -H, 2.0 * W, 2.0 * H)
        gx, gy = np.meshgrid(np.linspace(dom[0], dom[2], nx), np.linspace(dom[1], dom[3], ny))
        ideal = np.stack([gx.ravel(), gy.ravel()], 1)
        size = np.array([W, H])
        with np.errstate(all="ignore"):
            vc = view.distort(ideal)
            good = np.all(np.isfinite(vc), 1)
            off = good & ~np.all((ideal >= 0) & (ideal <= size), axis=1)
            if off.any() and view.distorting:
                back = view.undistort(vc[off])
                good[off] = np.linalg.norm(back - ideal[off], axis=1) < 0.5
            good &= np.all((vc >= -0.5 * size) & (vc <= 1.5 * size), axis=1)
        pos = np.where(good[:, None], vc, ideal).reshape(ny, nx, 2)
        good = good.reshape(ny, nx)
        # where the lens bends too sharply for a straight line between nodes
        # (near its fold), the grid is not trusted: such cells are left to the
        # exact projection on the CPU (only the vertices that fall in them)
        cg = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:]
        mid = 0.25 * (pos[:-1, :-1] + pos[1:, :-1] + pos[:-1, 1:] + pos[1:, 1:])
        cxy = 0.5 * (np.stack([gx[:-1, :-1] + gx[:-1, 1:], gy[:-1, :-1] + gy[1:, :-1]], -1))
        steep = np.zeros_like(cg)
        if cg.any():
            with np.errstate(all="ignore"):
                exact = view.distort(cxy[cg])
                steep[cg] = ~(np.linalg.norm(exact - mid[cg], axis=1) < self.GRID_TOL)
        node_steep = np.zeros((ny, nx), bool)
        for dy in (0, 1):
            for dx in (0, 1):
                node_steep[dy:ny - 1 + dy, dx:nx - 1 + dx] |= steep
        # cells the exact projection takes over: any corner in a steep cell
        cell_cpu = (node_steep[:-1, :-1] | node_steep[1:, :-1] | node_steep[:-1, 1:] | node_steep[1:, 1:])
        # and the cells at the edge of the lens model's reach (some corners
        # usable, some not): the exact projection decides vertex by vertex there
        cany = good[:-1, :-1] | good[1:, :-1] | good[:-1, 1:] | good[1:, 1:]
        cell_cpu |= cany & ~cg
        out = np.zeros((ny, nx, 4), np.float32)
        out[..., :2] = pos
        out[..., 2] = good & ~node_steep
        hit = (key, out, dom, cell_cpu if cell_cpu.any() else None)
        self._lens_grid_cache = hit
        return hit

    def _cpu_steep_lines(self, view, xf, m, md, dom, cell_cpu):
        """The edges of a model with an end where the lens grid is not trusted,
        projected exactly: (2n, 3) NDC x, y, depth for the line program, or None."""
        ny, nx = cell_cpu.shape[0] + 1, cell_cpu.shape[1] + 1
        V = self._mesh_verts(m, md)
        ideal, front = view.project_ideal(V)
        t = (ideal - (dom[0], dom[1])) / (dom[2] - dom[0], dom[3] - dom[1])
        with np.errstate(invalid="ignore"):
            inside = front & np.all((t >= 0) & (t <= 1), axis=1)
        ci = np.zeros(len(V), int)
        cj = np.zeros(len(V), int)
        ci[inside] = np.clip((t[inside, 0] * (nx - 1)).astype(int), 0, nx - 2)
        cj[inside] = np.clip((t[inside, 1] * (ny - 1)).astype(int), 0, ny - 2)
        pick = inside & cell_cpu[cj, ci]
        if not pick.any():
            return None
        E = np.asarray(md.edges)
        E = E[pick[E].any(1)]
        if not len(E):
            return None
        need = np.unique(E)
        w, _front = self.world_to_widget(view, V[need], xf)
        ww, wh = float(xf.ww), float(xf.wh)
        pts = np.full((len(V), 3), np.nan)
        pts[need, 0] = 2.0 * w[:, 0] / ww - 1.0
        pts[need, 1] = 1.0 - 2.0 * w[:, 1] / wh
        pts[need, 2] = self._depth(view, V[need])
        seg = pts[E]                                           # (n, 2, 3)
        seg = seg[np.isfinite(seg).all((1, 2))]
        return seg.reshape(-1, 3) if len(seg) else None

    def _plate_projection(self, xf, view, near: float, far: float) -> np.ndarray:
        """4x4 from camera space to clip space that lands every point on the
        widget pixel the plate shows it at (pinhole camera, the plate's zoom and
        pan), with depth between `near` and `far`."""
        ww, wh = float(xf.ww), float(xf.wh)
        sx, sy = float(xf.sx), float(xf.sy)
        A = 2.0 * sx * float(view.fx) / ww
        B = 2.0 * sx * (float(view.cx) - float(xf.cx)) / ww
        C = 2.0 * sy * float(view.fy) / wh
        D = -2.0 * sy * (float(view.cy) - float(xf.cy)) / wh
        n, f = near, far
        return np.array([[A, 0, -B, 0], [0, C, -D, 0],
                         [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]], np.float64)

    def _wire_gpu(self, p, xf, view, items) -> bool:
        """Draw wireframes whose geometry lives on the GPU (uploaded once per
        model): no per-vertex work on the CPU per frame. Hidden Lines: the
        model's faces fill the depth buffer first, then its lines are tested."""
        try:
            from OpenGL import GL
        except ImportError:
            return False
        p.beginNativePainting()
        r = None
        try:
            r = self._renderer()
            r.begin()
            dpr = self.vp.devicePixelRatioF()
            ww, wh = float(xf.ww), float(xf.wh)
            GL.glViewport(0, 0, int(ww * dpr), int(wh * dpr))
            clip = p.clipBoundingRect() if p.hasClipping() else None
            if clip is not None and not clip.isEmpty():
                GL.glEnable(GL.GL_SCISSOR_TEST)
                GL.glScissor(int(clip.x() * dpr), int((wh - clip.bottom()) * dpr),
                             int(clip.width() * dpr), int(clip.height() * dpr))
            # one depth range for every model: from their bounding boxes
            w2c = np.asarray(view.world2cam, np.float64)
            mats, dmax = [], 1e-6
            for m, md, _rgba, _wd, _hide in items:
                M = w2c @ self.ctx.mesh_world(m)
                mats.append(M)
                lo, hi = np.min(md.vertices, 0), np.max(md.vertices, 0)
                corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                    for z in (lo[2], hi[2])])
                dmax = max(dmax, float(np.max(-(corners @ M[2]))))
            far = dmax * 1.5 + 1e-3
            near = max(far * 1e-5, 1e-4)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

            def tris(md):
                return lambda: np.asarray(md.vertices, np.float32)[np.asarray(md.tris).reshape(-1)]

            def edges(md):
                return lambda: np.asarray(md.vertices, np.float32)[np.asarray(md.edges).reshape(-1)]

            if self._pinhole(view):
                P = self._plate_projection(xf, view, near, far)
                for (m, md, _rgba, _wd, hide), M in zip(items, mats):
                    if hide:
                        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
                        r.triangles_static((m.id, id(md), len(md.tris)), P @ M, M, tris(md), (0, 0, 0, 0))
                        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
                for (m, md, rgba, wd, hide), M in zip(items, mats):
                    r.lines_static((m.id, id(md), len(md.edges)), P @ M, edges(md), rgba, wd * dpr, depth=hide)
                return True
            # the plate as shot: through the lens grid
            gkey, grid, dom, cell_cpu = self._lens_grid(view)
            r.set_warp(gkey, grid)
            sx, sy = float(xf.sx), float(xf.sy)
            wu = {"intr": (view.fx, view.fy, view.cx, view.cy), "dom": dom, "near": near, "far": far,
                  "to_ndc": (2 * sx / ww, -2 * sy / wh, -2 * sx * float(xf.cx) / ww, 2 * sy * float(xf.cy) / wh)}
            for (m, md, _rgba, _wd, hide), M in zip(items, mats):
                if hide:
                    r.warp_depth_static((m.id, id(md), len(md.tris)), M, tris(md), wu)
            for (m, md, rgba, wd, hide), M in zip(items, mats):
                r.warp_lines_static((m.id, id(md), len(md.edges)), M, edges(md), rgba, wu, wd * dpr, depth=hide)
                if cell_cpu is not None:
                    pts = self._cpu_steep_lines(view, xf, m, md, dom, cell_cpu)
                    if pts is not None:
                        d = pts[:, 2]
                        pts[:, 2] = (far + near) / (far - near) - 2.0 * far * near / ((far - near) * d)
                        r.lines(np.eye(4), pts.astype(np.float32), rgba, wd * dpr, depth=hide)
            return True
        except Exception:
            log.exception("Plate overlay GPU wireframe failed; projecting on the CPU")
            self._gpu_wire_broken = True
            return False
        finally:
            try:
                GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
                GL.glDisable(GL.GL_SCISSOR_TEST)
                if r is not None:
                    r.end()
                from rexjaw.ui.viewport import restore_qt_gl_state

                restore_qt_gl_state()
            except Exception:
                pass
            p.endNativePainting()

    @staticmethod
    def _eye(xy, d, ww, wh):
        """Widget pixels and camera depth to the eye space _draw_gl uses
        (its projection puts them back on the same pixels, with depth)."""
        F = ww / 2.0
        return np.stack([(xy[..., 0] - ww / 2) * d / F, -(xy[..., 1] - wh / 2) * d / F, -d], -1)

    def _wire_gl(self, p, xf, layers, occluders=()) -> bool:
        """All wire segments in one GL draw per mesh (QPainter needs a Python
        object per line: seconds per frame for a lidar scan). Segments with a
        depth (S, 2, 3) are hidden behind the faces in ``occluders``."""
        if self.gl_failed or not getattr(self.vp, "_gl_ok", False):
            return False
        try:
            from OpenGL import GL
        except ImportError:
            return False
        p.beginNativePainting()
        r = None
        ok = True
        try:
            r = self._renderer()
            r.begin()
            dpr = self.vp.devicePixelRatioF()
            ww, wh = float(xf.ww), float(xf.wh)
            GL.glViewport(0, 0, int(ww * dpr), int(wh * dpr))
            clip = p.clipBoundingRect() if p.hasClipping() else None
            if clip is not None and not clip.isEmpty():
                GL.glEnable(GL.GL_SCISSOR_TEST)
                GL.glScissor(int(clip.x() * dpr), int((wh - clip.bottom()) * dpr),
                             int(clip.width() * dpr), int(clip.height() * dpr))
            # widget pixels -> clip space
            mvp = np.array([[2.0 / ww, 0, 0, -1.0], [0, -2.0 / wh, 0, 1.0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
            mvp3 = None
            if occluders:
                # Hidden Lines: the faces go into the depth buffer only, then the
                # lines with a depth are tested against them
                ds = [d for _w, d, _t in occluders]
                for seg, _rgba, _wd in layers:
                    v = seg[0] if isinstance(seg, tuple) else seg
                    if v.shape[-1] == 3:
                        ds.append(v[..., 2].reshape(-1))
                d = np.concatenate(ds)
                d = d[np.isfinite(d) & (d > 0)]
                if len(d):
                    near = max(float(d.min()) * 0.5, 1e-4)
                    far = float(d.max()) * 2.0 + 1.0
                    mvp3 = np.array([[1, 0, 0, 0], [0, ww / wh, 0, 0],
                                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                                     [0, 0, -1, 0]], np.float64)
                    GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
                    for w, dd, tris in occluders:
                        r.depth_only(mvp3, np.eye(4), self._eye(w, np.nan_to_num(dd, nan=1.0), ww, wh), tris)
            for seg, rgba, wd in layers:
                if isinstance(seg, tuple):               # (widget vertices, usable, edges)
                    wv, ok_v, edges = seg
                    if wv.shape[1] == 3 and mvp3 is not None:
                        r.lines_indexed(mvp3, self._eye(wv[:, :2], np.where(ok_v, wv[:, 2], 1.0), ww, wh),
                                        edges, rgba, wd * dpr, valid=ok_v, depth=True)
                        continue
                    pts = np.zeros((len(wv), 3), np.float32)
                    pts[:, :2] = wv[:, :2]
                    r.lines_indexed(mvp, pts, edges, rgba, wd * dpr, valid=ok_v, depth=False)
                    continue
                if seg.shape[-1] == 3 and mvp3 is not None:
                    flat = seg.reshape(-1, 3)
                    r.lines(mvp3, self._eye(flat[:, :2], flat[:, 2], ww, wh), rgba, wd * dpr, depth=True)
                    continue
                pts = np.zeros((len(seg) * 2, 3), np.float32)
                pts[:, :2] = seg[..., :2].reshape(-1, 2)
                r.lines(mvp, pts, rgba, wd * dpr, depth=False)
        except Exception:
            log.exception("Plate overlay GL wireframe failed; using QPainter")
            self.gl_failed = True
            ok = False
        finally:
            try:
                GL.glDisable(GL.GL_SCISSOR_TEST)
                if r is not None:
                    r.end()
                from rexjaw.ui.viewport import restore_qt_gl_state

                restore_qt_gl_state()
            except Exception:
                pass
            p.endNativePainting()
        return ok

    def _draw_layers(self, p, xf, layers) -> None:
        """Line sets (widget segments, QColor, width) in one GPU pass when the
        view has GL (no Python object per line), else with QPainter."""
        layers = [(np.asarray(seg, np.float64).reshape(-1, 2, 2), col, wd) for seg, col, wd in layers if len(seg)]
        if not layers:
            return
        gl = [(seg[np.all(np.isfinite(seg), (1, 2))], (col.redF(), col.greenF(), col.blueF(), col.alphaF()), wd)
              for seg, col, wd in layers]
        if self._wire_gl(p, xf, gl):
            return
        for seg, col, wd in layers:
            p.setPen(QPen(col, wd))
            p.drawLines(_qlines(seg, (xf.ww, xf.wh)))

    def _draw_grid(self, p, xf, view) -> None:
        """The 3D views' ground grid and axes through the solved camera (as in 3DE's
        lineup view). On the plate as shot the lines bend with the lens; on the
        undistorted plate they are straight. They run on past the plate edges."""
        s = self.ctx.settings
        ext = scene_extent(self.ctx)
        layers = []
        if s.show_grid and s.plate_grid:
            step = grid_spacing(ext)
            minor, _ = grid_lines(step, 10, "xz")
            gc = QColor(s.grid_color)
            gc.setAlphaF(max(0.0, min(1.0, float(s.grid_opacity))))
            layers.append((minor, gc, 1.0, True))
        if s.plate_axes:
            L = grid_spacing(ext) * 2
            for d, col in (((L, 0, 0), QColor(230, 77, 77)), ((0, L, 0), QColor(102, 217, 89)),
                           ((0, 0, L), QColor(89, 140, 255))):
                layers.append((np.array([(0.0, 0.0, 0.0), d]), col, 2.0, False))
        if not layers:
            return
        diag = float(np.hypot(xf.ww, xf.wh))
        out = []
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for seg3, col, width, ground in layers:
            edges = np.arange(len(seg3)).reshape(-1, 2)
            # long lines: sample finely so they bend with the lens and clip at the camera
            pts = plate_proj.edge_samples(seg3, edges, 48)
            if ground and not s.grid_far:
                pts = pts[near_ground(pts, view.cam2world[:3, 3], step, float(view.fx) * float(xf.zoom))]
            w = self.world_to_widget(view, pts, xf)[0].reshape(-1, 2, 2)
            ok = np.all(np.isfinite(w), (1, 2))
            ok &= np.linalg.norm(w[:, 1] - w[:, 0], axis=1) < 0.25 * diag   # pieces crossing the camera plane
            out.append((w[ok], col, width))
        self._draw_layers(p, xf, out)
        p.restore()

    def _draw_horizon(self, p, xf, view) -> None:
        """3DE's horizon display: directions at infinity seen through the camera,
        so they move only when the camera turns, never when it travels. The
        horizon (green), distant lines bunched just below it, crosses on the sky
        and dots on the ground, every few degrees. They run across the whole
        view, far past the plate."""
        s = self.ctx.settings
        C = view.cam2world[:3, 3]
        R = max(scene_extent(self.ctx), 1.0) * 1e5          # "at infinity", still exact in float64
        diag = float(np.hypot(xf.ww, xf.wh))

        def to_widget(dirs):
            return self.world_to_widget(view, C + np.asarray(dirs).reshape(-1, 3) * R, xf)[0]

        def rings(specs):
            """All horizon rings (elevation, colour, width) projected in one call."""
            az = np.linspace(0.0, 360.0, 1441)
            els = np.array([e for e, _c, _w in specs], np.float64)
            w = to_widget(directions(np.tile(az, len(els)), np.repeat(els, len(az)))).reshape(len(els), len(az), 2)
            for k, (_e, col, width) in enumerate(specs):
                seg = np.stack([w[k, :-1], w[k, 1:]], 1)
                ok = np.all(np.isfinite(seg), (1, 2)) & (np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) < 0.25 * diag)
                if ok.any():
                    layers.append((seg[ok], col, width))

        layers = []           # (segments, colour, width): drawn together, on the GPU when it can
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        if s.horizon:
            rings([(-el, QColor(150, 150, 150, max(60, 170 - 25 * k)), 1.0) for k, el in enumerate(HORIZON_BANDS_DEG)]
                  + [(0.0, QColor(70, 215, 70), 2.0)])
        if s.horizon and getattr(self.ctx.project, "horizon_lines", False):
            # Show Vertical Horizon Lines (project): meridians every 15 degrees,
            # all 24 projected in one call
            el = np.linspace(-89.0, 89.0, 357)
            az = np.repeat(np.arange(0.0, 360.0, 15.0), len(el))
            w = to_widget(directions(az, np.tile(el, 24))).reshape(24, len(el), 2)
            seg = np.stack([w[:, :-1], w[:, 1:]], 2).reshape(-1, 2, 2)
            ok = np.all(np.isfinite(seg), (1, 2)) & (np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) < 0.25 * diag)
            layers.append((seg[ok], QColor(120, 190, 120, 110), 1.0))
        if s.sky_markers or (s.horizon and getattr(self.ctx.project, "horizon_crosses", False)):
            px_per_deg = float(view.fx) * float(xf.zoom) * np.pi / 180.0
            sky, ground = sky_markers(sky_step(px_per_deg))
            ws = to_widget(sky)
            ws = ws[np.all(np.isfinite(ws), 1)]
            r = 5.0
            cross = np.concatenate([np.stack([ws - [r, 0], ws + [r, 0]], 1),
                                    np.stack([ws - [0, r], ws + [0, r]], 1)])
            layers.append((cross, QColor(205, 205, 205, 120), 1.0))
            wg = to_widget(ground)
            wg = wg[np.all(np.isfinite(wg), 1)]
            wg = wg[(wg[:, 0] >= -2) & (wg[:, 0] <= xf.ww + 2) & (wg[:, 1] >= -2) & (wg[:, 1] <= xf.wh + 2)]
            # ground dots: a 3.6 px wide stroke 0.2 px long is a round dot
            layers.append((np.stack([wg - [0.1, 0], wg + [0.1, 0]], 1), QColor(205, 205, 205, 130), 3.6))
        self._draw_layers(p, xf, layers)
        p.restore()

    def _draw_ref_lines(self, p, xf, view) -> None:
        """World reference lines through the origin, seen through the camera:
        the X axis in red, the Y axis in green (vertical) and the Z axis in blue,
        long enough to cross the whole view and bent by the lens like the grid."""
        s = self.ctx.settings
        L = max(scene_extent(self.ctx), 1e-6) * 200.0
        # dense near the origin, sparse far out: segments stay short on screen
        t = np.geomspace(1e-4, 1.0, 400) * L
        t = np.r_[-t[::-1], 0.0, t]
        a = max(0.0, min(1.0, float(s.ref_opacity)))
        diag = float(np.hypot(xf.ww, xf.wh))
        layers = []
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for axis, col in ((0, QColor(255, 50, 50)), (1, QColor(70, 235, 70)), (2, QColor(70, 130, 255))):
            pts = np.zeros((len(t), 3))
            pts[:, axis] = t
            seg = np.stack([pts[:-1], pts[1:]], 1)
            w = self.world_to_widget(view, seg.reshape(-1, 3), xf)[0].reshape(-1, 2, 2)
            ok = np.all(np.isfinite(w), (1, 2))
            ok &= np.linalg.norm(w[:, 1] - w[:, 0], axis=1) < 0.25 * diag   # pieces crossing the camera plane
            col.setAlphaF(a)
            layers.append((w[ok], col, 2.5))     # wider than the grid: the X axis lies in the grid plane
        self._draw_layers(p, xf, layers)
        p.restore()

    def _draw_frame(self, p, xf, view, cam) -> None:
        """3DE-style frame lines: the camera's field of view (the pinhole image
        rectangle) as dashed lines across the view, with size, camera and focal.
        On the undistorted plate the plate's own edge (curved) shows how the lens
        deforms it against these straight lines."""
        x0, y0 = xf.image_to_widget(0.0, 0.0)
        x1, y1 = xf.image_to_widget(float(view.width), float(view.height))
        p.save()
        fc = QColor(self.ctx.settings.frame_color)
        fc.setAlpha(210)
        p.setPen(QPen(fc, 1, Qt.DashLine))
        for x in (x0, x1):
            p.drawLine(QPointF(x, 0), QPointF(x, xf.wh))
        for y in (y0, y1):
            p.drawLine(QPointF(0, y), QPointF(xf.ww, y))
        from rexjaw.ui.extensions.track_window import fov_label

        text = fov_label(self.ctx.project, cam, view.frame, view.width, view.height)
        p.setPen(QColor(self.ctx.settings.frame_color))
        fm = p.fontMetrics()
        p.drawText(QPointF(x1 - fm.horizontalAdvance(text) - 4, y0 - 5), text)
        p.restore()

    def _draw_cones(self, p, xf, view, cam) -> None:
        depth = camera_depth(self.ctx)
        p.setPen(QPen(QColor(140, 200, 255, 150), 1))
        for c in self.ctx.project.cameras:
            if c.id == cam.id or not xform.has_motion(c):
                continue
            other = self.ctx.camera_view(c)
            seg = frustum_lines(other, depth).reshape(-1, 2, 3)
            px, front = view.project(seg.reshape(-1, 3))
            px = px.reshape(-1, 2, 2)
            ok = front.reshape(-1, 2).all(1)
            w = self.to_widget(px[ok].reshape(-1, 2), xf).reshape(-1, 2, 2)
            for a, b in w:
                p.drawLine(QPointF(*a), QPointF(*b))

    def _draw_lineup(self, p, xf, view, cam, frame) -> None:
        ctx = self.ctx
        for m in ctx.selected_meshes():
            for e in m.lineup:
                if e.get("camera_id", cam.id) != cam.id:
                    continue
                try:
                    X = xform.apply(ctx.mesh_world(m), lineup.entry_local(ctx.project, m, e))
                except ValueError:
                    continue
                pr, front = view.project(X)
                here = int(e.get("frame", frame)) == int(frame)
                col = QColor(255, 210, 60) if here else QColor(255, 210, 60, 90)
                if front[0]:
                    wp = self.to_widget(pr, xf)[0]
                    p.setPen(QPen(col, 1))
                    p.drawEllipse(QPointF(*wp), 5, 5)
                if here:
                    wc = self.to_widget(np.array([e["xy"]]), xf)[0]
                    p.setPen(QPen(QColor(90, 230, 120), 1.5))
                    p.drawLine(QPointF(wc[0] - 6, wc[1]), QPointF(wc[0] + 6, wc[1]))
                    p.drawLine(QPointF(wc[0], wc[1] - 6), QPointF(wc[0], wc[1] + 6))
                    if front[0]:
                        p.setPen(QPen(QColor(255, 90, 90), 1))
                        p.drawLine(QPointF(*wc), QPointF(*wp))
        pick = ctx.lineup_pick
        if pick is not None:
            p.setPen(QColor(255, 210, 60))
            p.drawText(8, 52, "Lineup: click where the picked spot belongs on the plate")

    # --------------------------------------------------------------- GL path

    def _renderer(self):
        from rexjaw.ui.view3d.gl_renderer import Renderer

        glctx = self.vp.context()
        if self.r is None or self.r_ctx is not glctx:
            self.r = Renderer()
            self.r_ctx = glctx
        return self.r

    def _draw_gl(self, p, xf, view, mode, clip) -> bool:
        if self.gl_failed or not getattr(self.vp, "_gl_ok", False):
            return False
        try:
            from OpenGL import GL
        except ImportError:
            return False
        ctx, s = self.ctx, self.ctx.settings
        diff = s.compare == "difference"
        p.beginNativePainting()
        ok = True
        r = None
        try:
            r = self._renderer()
            r.begin()
            r.set_lut(getattr(self.vp, "_lut", None))
            r.exposure = float(self.vp.controls.get("ic_exposure", 0.0))
            textured = 0
            ref_view = None
            ref_img = None
            if mode == "projected" or diff:
                ref = s.ref_frame or ctx.frame
                ref_view = ctx.camera_view(frame=ref)
                ref_img = self.vp._image if ref == ctx.frame else self._frame_image(ref)
                if ref_view is not None and ref_img is not None:
                    textured = 2 if diff else 1
                if diff and not r.cur.upload(self.vp._image):
                    textured = 0
            dpr = self.vp.devicePixelRatioF()
            ww, wh = xf.ww, xf.wh
            GL.glViewport(0, 0, int(ww * dpr), int(wh * dpr))
            if clip is not None:
                GL.glEnable(GL.GL_SCISSOR_TEST)
                GL.glScissor(0, 0, int(clip.width() * dpr), int(wh * dpr))
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            x0, y0 = xf.image_to_widget(0, 0)
            x1, y1 = xf.image_to_widget(xf.img_w, xf.img_h)
            extra = {"viewport_px": (ww * dpr, wh * dpr),
                     "plate_rect": (x0 * dpr, y0 * dpr, x1 * dpr, y1 * dpr), "gain": 4.0}
            uv_cache = self.__dict__.setdefault("_uv_cache", {})
            plain = mode != "projected" and not diff
            for m in self.meshes():
                if not _polygons_shown(m):    # also in the projected and difference checks
                    continue
                md = display_data(ctx, m)
                if not len(md.tris):
                    continue
                if plain and self._shaded_gpu(r, GL, xf, view, m, md, mode):
                    continue
                V = xform.apply(ctx.mesh_world(m), md.vertices)
                _px, depth, front = plate_proj.project_vertices(view, V)
                w, _f = self.world_to_widget(view, V, xf, fallback=True)
                keep = front[md.tris].all(1) & np.all(np.isfinite(w[md.tris]), (1, 2))
                tris = md.tris[keep]
                if not len(tris):
                    continue
                tri_mat = (md.tri_material[keep] if md.tri_material is not None
                           and len(md.tri_material) == len(md.tris) else None)
                w = np.where(np.isfinite(w), w, 0)
                F = ww / 2.0
                d = np.where(front, depth, 1.0)
                P = np.stack([(w[:, 0] - ww / 2) * d / F, -(w[:, 1] - wh / 2) * d / F, -d], 1)
                near = max(float(d[front].min()) * 0.5, 1e-3)
                far = float(d[front].max()) * 2 + 1.0
                mvp = np.array([[1, 0, 0, 0], [0, F / (wh / 2), 0, 0],
                                [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                                [0, 0, -1, 0]], np.float64)
                cull = getattr(m, "culling", "off")
                if cull != "off":
                    GL.glEnable(GL.GL_CULL_FACE)
                    GL.glCullFace(GL.GL_BACK if cull == "back" else GL.GL_FRONT)
                try:
                    base = hex_rgba(m.color)
                    if mode == "projected" or diff:
                        tex_here = textured if (ref_img is not None and r.plate.upload(ref_img)) else 0
                        tuv = plate_proj.texture_coords(ref_view, V) if tex_here else None
                        alpha = effective_alpha(m.alpha)
                        r.triangles(mvp, np.eye(4), P, tris, base[:3] + (alpha,), tuv, tex_here,
                                    write_depth=alpha >= 0.999, blend=alpha < 0.999, extra=extra)
                    else:
                        vcols = (md.colors if getattr(m, "vertex_colors", False)
                                 and md.colors is not None and len(md.colors) == len(md.vertices) else None)
                        uv = md.uv if md.uv is not None and len(md.uv) == len(md.vertices) else None
                        draw_mesh_batches(
                            r, mvp, np.eye(4), P, tris,
                            base_rgba=base,
                            mat_alpha=float(getattr(m, "alpha", 1.0)),
                            tex_mode=getattr(m, "texture_mapping", "none"),
                            uv_map=getattr(m, "uv_map", ""), uv=uv, vcols=vcols,
                            materials=md.materials, tri_material=tri_mat,
                            uv_cache=uv_cache,
                            proj_view_fn=lambda: ctx.camera_view(frame=ctx.frame),
                            plate_img_fn=lambda: self.vp._image,
                            overlay_mode=("transparent" if mode == "transparent" else None),
                            proj_verts=V,
                        )
                finally:
                    if cull != "off":
                        GL.glDisable(GL.GL_CULL_FACE)
        except Exception:
            log.exception("Plate overlay GL drawing failed; using wireframe")
            self.gl_failed = True
            ok = False
        finally:
            try:
                GL.glDisable(GL.GL_SCISSOR_TEST)
                if r is not None:
                    r.end()
                from rexjaw.ui.viewport import restore_qt_gl_state

                restore_qt_gl_state()  # QA M8: keep Qt's text rendering intact
            except Exception:
                pass
            p.endNativePainting()
        return ok

    def _shaded_gpu(self, r, GL, xf, view, m, md, mode) -> bool:
        """Shaded polygons whose geometry lives on the GPU (uploaded once), so a
        whole scan plays back: no per-vertex work on the CPU per frame. False for
        a model with a texture or several materials."""
        if (getattr(self, "_gpu_shade_broken", False) or m.texture_mapping != "none"
                or (len(md.materials) > 1 and md.tri_material is not None and len(md.tri_material) == len(md.tris))):
            return False
        try:
            M = np.asarray(view.world2cam, np.float64) @ self.ctx.mesh_world(m)
            lo, hi = np.min(md.vertices, 0), np.max(md.vertices, 0)
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            d = -(corners @ M[2])
            if d.max() <= 1e-6:
                return True                          # wholly behind the camera
            far = float(d.max()) * 1.5 + 1e-3
            near = max(far * 1e-5, 1e-4)
            alpha = effective_alpha(m.alpha, "transparent" if mode == "transparent" else None)
            idx = np.asarray(md.tris).reshape(-1)
            cols = (lambda: np.asarray(md.colors, np.float32)[idx, :3]) if (
                m.vertex_colors and md.colors is not None and len(md.colors) == len(md.vertices)) else None
            P = wu = None
            if self._pinhole(view):
                P = self._plate_projection(xf, view, near, far) @ M
            else:
                gkey, grid, dom, _cell = self._lens_grid(view)
                r.set_warp(gkey, grid)
                sx, sy, ww, wh = float(xf.sx), float(xf.sy), float(xf.ww), float(xf.wh)
                wu = {"intr": (view.fx, view.fy, view.cx, view.cy), "dom": dom, "near": near, "far": far,
                      "to_ndc": (2 * sx / ww, -2 * sy / wh, -2 * sx * float(xf.cx) / ww, 2 * sy * float(xf.cy) / wh)}
            if m.culling != "off":
                GL.glEnable(GL.GL_CULL_FACE)
                GL.glCullFace(GL.GL_BACK if m.culling == "back" else GL.GL_FRONT)
            try:
                r.triangles_static((m.id, id(md), len(md.tris)), P, M, lambda: np.asarray(md.vertices, np.float32)[idx],
                                   hex_rgba(m.color)[:3] + (alpha,), write_depth=alpha >= 0.999, blend=alpha < 0.999,
                                   vcol=cols, wu=wu)
            finally:
                GL.glDisable(GL.GL_CULL_FACE)
            return True
        except Exception:
            log.exception("Plate overlay GPU shading failed; projecting on the CPU")
            self._gpu_shade_broken = True
            return False

    def _frame_image(self, frame):
        cam = self.ctx.camera()
        try:
            return self.w.plates.frame_blocking(cam, int(frame), max(1, self.vp._proxy))
        except Exception:
            return None


# --------------------------------------------------------------------- tools


class LineupPick3D:
    """3D pane tool: click a mesh vertex (or a spot on a face) to start a lineup point."""

    label = "Lineup: pick a spot on a mesh"

    def __init__(self, lu: "Lineup"):
        self.lu = lu

    def press(self, view, e, sx, sy) -> bool:
        hit = view.pick(sx, sy)
        if hit is None or hit[0] != "mesh":
            return False
        mesh = self.lu.ctx.project.find(hit[1])
        W = self.lu.ctx.mesh_world(mesh)
        md = self.lu.ctx.mesh_data(mesh)
        k, _d = heavy.nearest_vertex(md, W, view.vc.to_screen, (sx, sy), 12.0)
        if k >= 0:
            self.lu.start_pick(mesh, md.vertices[k], k)
        else:
            local = xform.apply(np.linalg.inv(W), hit[2].point)[0]
            self.lu.start_pick(mesh, local, -1)
        return True

    def move(self, *a):
        pass

    def release(self, *a):
        pass

    def draw_gl(self, r, view) -> None:
        pick = self.lu.ctx.lineup_pick
        ctx = self.lu.ctx
        pts = []
        for m in ctx.selected_meshes():
            for e in m.lineup:
                try:
                    pts.append(xform.apply(ctx.mesh_world(m), lineup.entry_local(ctx.project, m, e))[0])
                except ValueError:
                    pass
        if pts:
            r.points(view.vc.mvp(), np.array(pts), (0.35, 0.9, 0.47, 1.0), 9.0, depth=False)
        if pick is not None:
            m = ctx.project.try_find(pick["mesh_id"])
            if m is not None:
                X = xform.apply(ctx.mesh_world(m), pick["local"])
                r.points(view.vc.mvp(), X, (1.0, 0.82, 0.24, 1.0), 12.0, depth=False)


class LineupPlateTool(AltSelects):
    """2D viewport tool while lineup mode is on."""

    def __init__(self, lu: "Lineup"):
        self.lu = lu

    def _window(self):
        return self.lu.w

    def press(self, e, ix, iy) -> bool:
        if e is not None and e.button() != Qt.LeftButton:
            return False
        xy = self.lu.w.viewport.view_to_plate(np.array([[ix, iy]], np.float64))[0]
        if self.lu.ctx.lineup_pick is not None:
            self.lu.place(xy)
            return True
        return self.lu.pick_in_plate(xy)


class Lineup:
    def __init__(self, window, overlay: PlateOverlay):
        self.w = window
        self.ctx = get_context(window)
        self.overlay = overlay
        self.active = False
        self.plate_tool = LineupPlateTool(self)
        self.pick3d = LineupPick3D(self)
        self._prev_tool = None

    def toggle(self) -> None:
        self.set_active(not self.active)

    def set_active(self, on: bool) -> None:
        vp = self.w.viewport
        if on and not self.active:
            self._prev_tool = vp.tool
            vp.set_tool(self.plate_tool)
            self.ctx.tool3d = self.pick3d
            if self.ctx.settings.overlay_mode == "off":
                self.ctx.set(overlay_mode="wireframe")
            self.w.statusBar().showMessage("Lineup: pick a spot on a mesh (3D view, or near a vertex on the "
                                           "plate), then click where it belongs. Alt+M to finish.", 8000)
        elif not on and self.active:
            if vp.tool is self.plate_tool:
                vp.set_tool(self._prev_tool)
            if self.ctx.tool3d is self.pick3d:
                self.ctx.tool3d = None
            self.ctx.lineup_pick = None
        self.active = on
        self.ctx.changed.emit()

    def start_pick(self, mesh, local, vertex: int) -> None:
        self.ctx.lineup_pick = {"mesh_id": mesh.id, "local": [float(v) for v in local], "vertex": int(vertex)}
        if mesh.id not in self.ctx.mesh_selection:
            self.ctx.mesh_selection = [mesh.id]
        self.ctx.changed.emit()
        self.w.viewport.update()

    def pick_in_plate(self, xy) -> bool:
        """Start a pick from the projected vertex nearest a plate click (selected mesh first)."""
        view = self.ctx.camera_view()
        if view is None:
            return False
        meshes = self.ctx.selected_meshes() or list(self.ctx.project.meshes)
        best = None
        tol = 12.0 / max(self.w.viewport.xf.zoom, 1e-6)
        for m in meshes:
            md = self.ctx.mesh_data(m)
            if not len(md.vertices):
                continue
            k, d = heavy.nearest_vertex(md, self.ctx.mesh_world(m), view.project, xy, tol)
            if k >= 0:
                if best is None or d < best[0]:
                    best = (d, m, md.vertices[k], k)
        if best is None:
            return False
        self.start_pick(best[1], best[2], best[3])
        return True

    def place(self, xy, auto_align: bool = True) -> None:
        pick = self.ctx.lineup_pick
        cam = self.ctx.camera()
        if pick is None or cam is None:
            return
        m = self.ctx.project.try_find(pick["mesh_id"])
        if m is None:
            self.ctx.lineup_pick = None
            return
        entries = list(m.lineup) + [lineup.make_entry(pick["local"], xy, cam.id, self.ctx.frame, pick["vertex"])]
        cmds = [SetData(m.id, "lineup", entries, "Add lineup point")]
        note = ""
        if auto_align and len([e for e in entries if e.get("enabled", True)]) >= 4:
            try:
                saved = m.lineup
                m.lineup = entries   # solve on the new list, write both in one undo step
                try:
                    sc, rms, mx = lineup.solve_commands(self.ctx.project, m, False, cam.id)
                finally:
                    m.lineup = saved
                cmds += sc
                note = f"; aligned, rms {rms:.2f} px, worst {mx:.2f} px"
            except Exception as exc:
                note = f"; not aligned ({exc})"
        self.ctx.lineup_pick = None
        self.ctx.session.batch("Add lineup point", cmds)
        self.w.statusBar().showMessage(f"Lineup point {len(entries)} on {m.name}{note}", 6000)

    def align(self, solve_scale: bool = False) -> None:
        meshes = self.ctx.selected_meshes()
        if len(meshes) != 1:
            QMessageBox.information(self.w, "Align to lineup", "Select one mesh with lineup points.")
            return
        cam = self.ctx.camera()
        try:
            cmds, rms, mx = lineup.solve_commands(self.ctx.project, meshes[0], solve_scale, cam.id if cam else "")
        except ValueError as exc:
            QMessageBox.information(self.w, "Align to lineup", str(exc))
            return
        self.ctx.session.batch("Align to lineup", cmds)
        self.w.statusBar().showMessage(f"Aligned {meshes[0].name}: rms {rms:.2f} px, worst {mx:.2f} px", 6000)

    def remove_last(self) -> None:
        for m in self.ctx.selected_meshes():
            if m.lineup:
                self.ctx.session.set_data(m.id, "lineup", list(m.lineup)[:-1], "Remove lineup point")

    def clear(self) -> None:
        cmds = [SetData(m.id, "lineup", [], "Clear lineup") for m in self.ctx.selected_meshes() if m.lineup]
        if cmds:
            self.ctx.session.batch("Clear lineup", cmds)


def install(window):
    ctx = get_context(window)
    ov = PlateOverlay(window)
    window.viewport.overlays.append(ov)
    ctx.plate_overlay = ov
    lu = Lineup(window, ov)
    ctx.lineup = lu
    reg = window.reg

    def cycle(name, choices):
        cur = getattr(ctx.settings, name)
        nxt = choices[(choices.index(cur) + 1) % len(choices)]
        ctx.set(**{name: nxt})
        window.statusBar().showMessage(f"{name.replace('_', ' ').capitalize()}: {nxt}", 2500)

    m = window.view_menu.addMenu("Geometry over plate")
    m.addAction(reg.add("view3d.overlay_cycle", "Next overlay mode",
                        lambda: cycle("overlay_mode", OVERLAY_MODES),
                        "Off, wireframe, shaded, transparent, projected plate", default="Shift+W"))
    m.addAction(reg.add("view3d.compare_cycle", "Next compare mode", lambda: cycle("compare", COMPARE_MODES),
                        "Off, wipe, flicker, difference", default="Ctrl+Shift+V"))
    m.addAction(reg.add("view3d.flicker", "Flicker", lambda: ctx.set(
        compare="off" if ctx.settings.compare == "flicker" else "flicker"), default="Shift+F"))
    m.addAction(reg.add("view3d.project_plate", "Project plate onto geometry (3D views)",
                        lambda: ctx.set(project_plate=not ctx.settings.project_plate), default="Shift+P"))
    m.addAction(reg.add("view3d.wipe_left", "Move wipe left", lambda: ctx.set(
        wipe_pos=max(0.0, ctx.settings.wipe_pos - 0.05))))
    m.addAction(reg.add("view3d.wipe_right", "Move wipe right", lambda: ctx.set(
        wipe_pos=min(1.0, ctx.settings.wipe_pos + 0.05))))
    m.addAction(reg.add("view3d.ref_frame", "Use this frame as projection reference",
                        lambda: ctx.set(ref_frame=0 if ctx.settings.ref_frame == ctx.frame else ctx.frame),
                        "Project/compare from the current frame (again to follow the current frame)"))
    lm = window.scene_menu.addMenu("Lineup")
    lm.addAction(reg.add("view3d.lineup", "Lineup mode", lu.toggle,
                         "Pick spots on a mesh and click where they belong on the plate", default="Alt+M"))
    lm.addAction(reg.add("view3d.lineup_align", "Align mesh to lineup", lambda: lu.align(False)))
    lm.addAction(reg.add("view3d.lineup_align_scale", "Align mesh to lineup with scale", lambda: lu.align(True)))
    lm.addAction(reg.add("view3d.lineup_undo_point", "Remove last lineup point", lu.remove_last))
    lm.addAction(reg.add("view3d.lineup_clear", "Clear lineup", lu.clear))

    def section(menu, widget):
        sub = menu.addMenu("Lineup and projection")
        for aid in ("view3d.lineup", "view3d.lineup_align", "view3d.lineup_align_scale",
                    "view3d.lineup_undo_point", "view3d.lineup_clear", None, "view3d.project_plate",
                    "view3d.overlay_cycle", "view3d.compare_cycle", "view3d.flicker", "view3d.ref_frame"):
            if aid is None:
                sub.addSeparator()
            else:
                sub.addAction(reg[aid])

    ctx.menu_sections.append(section)
    return lu
