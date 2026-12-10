"""A 3D pane: perspective, top, front, side or through-camera view of the scene.

Navigation: left drag orbits (perspective views only; a through-camera view
stays on its camera), middle drag pans, wheel or right drag dollies. Alt+left
click selects a point or mesh and Alt+left drag selects the points in a
rectangle (Shift adds; a Shift+Alt click on a selected item removes it). A 3D
tool (manipulator handles, lineup picking) takes a plain left press on its own
handles first. A right click without a drag opens the pane menu.

Keys while the mouse is over a 3D view (Maya's): Q select, W move, E rotate,
R scale, + and - handle size, F frame the selection, A frame all, Delete, Ctrl+D
duplicate, 4 wireframe, 5 shaded, 6 plate on the models, Ctrl+H hide, Shift+H show
hidden, Esc drop a drag. Elsewhere those keys keep their tracking meaning.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication

from rexjaw.core.geometry import heavy, plate_proj, raycast
from rexjaw.ui.view3d.camera3d import LABELS, ViewCamera
from rexjaw.ui.view3d.scene_draw import SELECT, build_scene

log = logging.getLogger("rexjaw.view3d")

PICK_PX = 8.0
CLICK_PX = 4.0     # less mouse travel than this is a click


def typing() -> bool:
    """True while a text or number field has the keyboard."""
    from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit

    return isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox, QPlainTextEdit, QTextEdit))


def _qc(rgba) -> QColor:
    return QColor.fromRgbF(*[float(np.clip(c, 0, 1)) for c in rgba])


def _without_strays(pts, far: float = 12.0) -> np.ndarray:
    """Points without the few that were solved absurdly far away. One of them
    made "frame all" zoom out until nothing else could be seen."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(pts) < 8:
        return pts
    d = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    keep = d <= far * max(float(np.median(d)), 1e-9)
    return pts[keep] if keep.mean() >= 0.8 else pts


class View3DWidget(QOpenGLWidget):
    kind_changed = Signal(str)

    def __init__(self, ctx, kind: str = "perspective", parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "3d")         # hotkeys of the 3D views (rexjaw.ui.actions)
        fmt = QSurfaceFormat.defaultFormat()
        fmt.setDepthBufferSize(24)
        self.setFormat(fmt)
        self.ctx = ctx
        self.vc = ViewCamera(kind)
        self.setMinimumSize(160, 120)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.r = None
        self._gl_ok = False
        self.message = ""
        self._framed = False
        self._drag = None
        self._band: tuple | None = None    # (x0, y0, x1, y1) while Alt+dragging
        self._right_moved = 0.0            # pixels of the last right drag
        self._last_dl = None
        self.hover_text = ""
        ctx.changed.connect(self.update)

    # ------------------------------------------------------------------ API

    @property
    def kind(self) -> str:
        return self.vc.kind

    def set_kind(self, kind: str) -> None:
        if kind == self.vc.kind:
            return
        self.vc.ortho = None
        self.vc.kind = kind
        self._framed = False
        self.kind_changed.emit(kind)
        self.update()

    def title(self) -> str:
        t = LABELS.get(self.vc.kind, self.vc.kind)
        if self.vc.kind == "camera":
            cam = self.ctx.camera()
            t = f"{t}: {cam.name}" if cam is not None else f"{t} (no camera)"
        return t

    def sync_camera(self) -> None:
        self.vc.resize(self.width(), self.height())
        self.vc.shot = self.ctx.camera_view() if self.vc.kind == "camera" else None
        self.vc.lens_distort = bool(getattr(self.ctx.settings, "camera_distort", False))

    def frame_selected(self) -> None:
        self.sync_camera()
        pts = self._selection_points()
        self.vc.frame_points(pts if len(pts) else self._all_points())
        self.update()

    def frame_all(self) -> None:
        self.sync_camera()
        self.vc.frame_points(self._all_points())
        self.update()

    def _all_points(self) -> np.ndarray:
        dl = build_scene(self.ctx, self.vc)
        chunks = [_without_strays(dl.pts)] + [m.verts for m in dl.meshes]
        cam = self.ctx.camera()
        if cam is not None:
            v = self.ctx.camera_view(cam)
            if v is not None:
                chunks.append(v.center[None])
        chunks = [c for c in chunks if len(c)]
        return np.concatenate(chunks) if chunks else np.array([[-500, 0, -500], [500, 200, 500.0]])

    def _selection_points(self) -> np.ndarray:
        dl = build_scene(self.ctx, self.vc)
        sel = set(self.ctx.selected_point_ids())
        chunks = [dl.pts[[i for i, pid in enumerate(dl.pt_ids) if pid in sel]]] if len(dl.pt_ids) else []
        chunks += [m.verts for m in dl.meshes if m.selected]
        chunks = [c for c in chunks if len(c)]
        return np.concatenate(chunks) if chunks else np.zeros((0, 3))

    # ------------------------------------------------------------------- GL

    def initializeGL(self) -> None:
        try:
            from rexjaw.ui.view3d.gl_renderer import Renderer

            self.r = Renderer()
            self._gl_ok = True
        except Exception as exc:
            self._gl_ok = False
            self.message = f"OpenGL 3.3 is not available: {exc}"
            log.error("3D view: %s", exc)

    def paintGL(self) -> None:
        self.sync_camera()
        if not self._framed:
            self.vc.frame_points(self._all_points())
            self._framed = True
        painter = QPainter(self)
        painter.beginNativePainting()
        from OpenGL import GL

        qt_vao = GL.glGetIntegerv(GL.GL_VERTEX_ARRAY_BINDING)
        qt_buf = GL.glGetIntegerv(GL.GL_ARRAY_BUFFER_BINDING)
        from rexjaw.ui import theme as _theme
        GL.glClearColor(*_theme.gl_rgb(_theme.VIEW3D_BG), 1.0)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        dl = None
        if self._gl_ok:
            try:
                self.r.begin()
                dl = self._draw_gl()
                self.r.end()
            except Exception as exc:
                log.exception("3D view draw failed")
                self.message = f"3D drawing failed: {exc}"
                self._gl_ok = False
        from rexjaw.ui.viewport import restore_qt_gl_state

        restore_qt_gl_state()
        GL.glBindVertexArray(int(qt_vao))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, int(qt_buf))
        painter.endNativePainting()
        self._draw_overlay(painter, dl)
        painter.end()

    def _uv_texture(self, path: str):
        """The UV Map image of a model (cached), made roughly linear so the view
        transform shows it as painted."""
        if not path:
            return None
        cache = self.__dict__.setdefault("_uv_cache", {})
        if path not in cache:
            try:
                from rexjaw.core import image_io

                img = image_io.read(path).astype(np.float32)
                if not path.lower().endswith((".exr", ".hdr")):
                    img[..., :3] = np.power(np.clip(img[..., :3], 0.0, 1.0), 2.2)
                cache[path] = img
            except (OSError, ValueError):
                log.warning("UV map %s could not be read", path)
                cache[path] = None
        return cache[path]

    def _plate_image(self, frame=None):
        vp = self.ctx.window.viewport
        if frame is None or frame == self.ctx.frame:
            return vp._image if not vp.missing else None
        cam = self.ctx.camera()
        try:
            return self.ctx.window.plates.frame_blocking(cam, int(frame), max(1, vp._proxy))
        except Exception:
            return None

    def _draw_gl(self):
        r, vc, ctx = self.r, self.vc, self.ctx
        vp = ctx.window.viewport
        r.set_lut(getattr(vp, "_lut", None))
        r.exposure = float(vp.controls.get("ic_exposure", 0.0)) if hasattr(vp, "controls") else 0.0
        dl = build_scene(ctx, vc)
        self._last_dl = dl
        shot = vc.shot
        distort = vc.distorting
        if vc.kind == "camera" and shot is not None and r.plate.upload(self._plate_image()):
            if distort:
                # 3DE lineup style: the plate as shot; the 3D is bent onto it below
                ndc = self._plate_ndc(np.array([[0, 0], [shot.width, 0], [0, shot.height],
                                                [shot.width, shot.height]], np.float64))
                r.image_grid(ndc, np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float64), 2, 2)
            else:
                # the plate behind, undistorted to match the pinhole geometry
                ideal, uv = plate_proj.plate_grid(shot)
                r.image_grid(self._plate_ndc(ideal), uv, 33, 19)
        if not distort:
            self._draw_scene(dl)
            return dl
        # the 3D in ideal (undistorted) plate pixels off screen, then warped onto the plate
        from OpenGL import GL

        rect, ndc, uv, nx, ny = self._lens_warp(shot)
        x0, _y0, x1, _y1 = vc.plate_rect()
        dpr = self.devicePixelRatioF()
        scale = (x1 - x0) * dpr / shot.width
        fw = int(min(8192, max(16, (rect[2] - rect[0]) * scale)))
        fh = int(min(8192, max(16, (rect[3] - rect[1]) * scale)))
        saved_vp = [int(v) for v in GL.glGetIntegerv(GL.GL_VIEWPORT)]
        if r.offscreen is None:
            from rexjaw.ui.view3d.gl_renderer import Offscreen

            r.offscreen = Offscreen()
        vc.fbo_ideal = rect
        try:
            r.offscreen.bind(fw, fh)
            self._draw_scene(dl)
        finally:
            vc.fbo_ideal = None
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
            GL.glViewport(*saved_vp)
        r.composite_grid(r.offscreen.tex, ndc, uv, nx, ny)
        return dl

    def _plate_ndc(self, px) -> np.ndarray:
        """Widget NDC of plate pixels (through-camera)."""
        w = self.vc.plate_to_widget(px)
        return np.stack([2 * w[:, 0] / self.vc.width - 1, 1 - 2 * w[:, 1] / self.vc.height], 1)

    def _lens_warp(self, shot, nx: int = 49, ny: int = 29):
        """Ideal rect the plate covers, and the warp grid that lays the ideal-space
        3D over the plate: NDC of plate pixels and where each lands in the ideal rect."""
        lens = shot.lens
        key = (shot.width, shot.height, round(float(shot.fx), 6), round(float(shot.fy), 6),
               float(shot.frame), getattr(lens, "model", ""), repr(getattr(lens, "distortion", None)),
               repr(getattr(lens, "center_offset", None)), nx, ny)
        cache = getattr(self, "_warp_cache", None)
        if cache is None or cache[0] != key:
            W, H = float(shot.width), float(shot.height)
            xs, ys = np.linspace(0, W, nx), np.linspace(0, H, ny)
            gx, gy = np.meshgrid(xs, ys)
            plate = np.stack([gx.ravel(), gy.ravel()], 1)
            ideal = shot.undistort(plate)
            good = np.all(np.isfinite(ideal), 1)
            if not good.any():
                ideal, good = plate.copy(), np.ones(len(plate), bool)
            lo, hi = ideal[good].min(0), ideal[good].max(0)
            pad = (hi - lo) * 0.01 + 2.0
            lo, hi = lo - pad, hi + pad
            rect = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
            ideal = np.where(good[:, None], ideal, plate)
            uv = np.stack([(ideal[:, 0] - lo[0]) / (hi[0] - lo[0]),
                           1 - (ideal[:, 1] - lo[1]) / (hi[1] - lo[1])], 1)   # GL textures start at the bottom
            cache = (key, rect, plate, uv)
            self._warp_cache = cache
        _key, rect, plate, uv = cache
        return rect, self._plate_ndc(plate), uv, nx, ny

    def _wire(self, m, mvp, make, rgba, width) -> None:
        if m.key:
            self.r.lines_static(m.key, mvp, make, rgba, width)
        else:
            self.r.lines(mvp, make(), rgba, width)

    def _clip_range(self):
        """The project's clipping planes: Near/Far (F6) in the Orientation
        window, Near/Far (F1/F5) elsewhere (Attribute Editor, Project)."""
        p = self.ctx.project
        if getattr(self.ctx.window, "environment", "") == "Orientation":
            return float(getattr(p, "clip_near_3d", 0.1)), float(getattr(p, "clip_far_3d", 1e6))
        return float(getattr(p, "clip_near_lineup", 0.1)), float(getattr(p, "clip_far_lineup", 1e6))

    def _draw_scene(self, dl) -> None:
        r, vc, ctx = self.r, self.vc, self.ctx
        vc.clip_range = self._clip_range()
        mvp, view = vc.mvp(), vc.view_matrix()
        lw = float(getattr(ctx.project, "line_width", 1.0))      # Line Rendering Width
        for ln in dl.lines[:1] if ctx.settings.show_grid else []:
            r.lines(mvp, ln.seg, ln.rgba, ln.width)
        rest = dl.lines[1:] if ctx.settings.show_grid else dl.lines
        # meshes
        proj_view = None
        if ctx.settings.project_plate:
            ref = ctx.settings.ref_frame or ctx.frame
            proj_view = ctx.camera_view(frame=ref)
            if proj_view is None or not r.plate.upload(self._plate_image(ref)):
                proj_view = None
        for m in dl.meshes:
            st = m.style or {}
            edge_col = SELECT if m.selected else m.rgba
            wire = (lambda m=m: m.verts[m.edges.reshape(-1)])
            if (not len(m.tris) and not len(m.edges)) or st.get("points"):   # point cloud / Show Points
                r.points_static(m.key or (m.mesh_id, len(m.verts)), mvp, lambda m=m: m.verts, edge_col,
                                2.0 if m.selected else 1.5)
                if not len(m.tris) and not len(m.edges):
                    continue
            cull = st.get("culling", "off")
            if cull != "off":
                from OpenGL import GL

                GL.glEnable(GL.GL_CULL_FACE)
                GL.glCullFace(GL.GL_BACK if cull == "back" else GL.GL_FRONT)
            if st.get("hidden_lines") and len(m.tris) and m.display not in ("shaded", "transparent"):
                bg = (0.16, 0.17, 0.19, 1.0)        # Hidden Lines: faces in the background hide lines behind
                r.triangles(mvp, view, m.verts, m.tris, bg, None, 0)
            tex, vcols = st.get("texture", "none"), st.get("vcolors")
            if st.get("polygons", True) and len(m.tris) and proj_view is None \
                    and (tex in ("camera_projection", "uv") or vcols is not None):
                # Texture Mapping (the current plate projected, or an image through the UVs) / Per Vertex Colors
                alpha = (0.35 if m.display == "transparent" else 1.0) * st.get("alpha", 1.0)
                tuv = None
                if tex == "camera_projection":
                    pv = ctx.camera_view(frame=ctx.frame)
                    if pv is not None and r.plate.upload(self._plate_image(ctx.frame)):
                        tuv = plate_proj.texture_coords(pv, m.verts)
                elif tex == "uv" and st.get("uv") is not None:
                    img = self._uv_texture(st.get("uv_map", ""))
                    if img is not None and r.plate.upload(img):
                        uv = np.asarray(st["uv"], np.float64)
                        one = np.ones(len(uv))
                        tuv = np.c_[uv[:, 0], 1.0 - uv[:, 1], one, one]
                r.triangles(mvp, view, m.verts, m.tris, m.rgba[:3] + (alpha,), tuv, 1,
                            write_depth=alpha >= 1.0, blend=alpha < 1.0, vcol=vcols)
                ec = tuple(c * 0.55 for c in edge_col[:3]) + (1.0,) if not m.selected else edge_col
                if st.get("lines", True):
                    self._wire(m, mvp, wire, ec, lw)
                if cull != "off":
                    from OpenGL import GL

                    GL.glDisable(GL.GL_CULL_FACE)
                continue
            if not st.get("polygons", True):
                pass
            elif m.display in ("shaded", "transparent") or proj_view is not None or st.get("alpha", 1.0) < 1.0:
                alpha = (0.35 if m.display == "transparent" else 1.0) * st.get("alpha", 1.0)
                if proj_view is not None or not m.key:
                    tuv = plate_proj.texture_coords(proj_view, m.verts) if proj_view is not None else None
                    r.triangles(mvp, view, m.verts, m.tris, m.rgba[:3] + (alpha,), tuv, 1,
                                write_depth=alpha >= 1.0, blend=alpha < 1.0)
                else:       # the same geometry as last time: stays on the GPU
                    r.triangles_static(m.key, mvp, view, lambda m=m: m.verts[m.tris.reshape(-1)],
                                       m.rgba[:3] + (alpha,), write_depth=alpha >= 1.0, blend=alpha < 1.0)
                ec = tuple(c * 0.55 for c in edge_col[:3]) + (1.0,) if not m.selected else edge_col
                if st.get("lines", True):
                    self._wire(m, mvp, wire, ec, lw)
                if cull != "off":
                    from OpenGL import GL

                    GL.glDisable(GL.GL_CULL_FACE)
                continue
            if cull != "off":
                from OpenGL import GL

                GL.glDisable(GL.GL_CULL_FACE)
            if st.get("lines", True):
                self._wire(m, mvp, wire, edge_col, (1.5 if m.selected else 1.0) * lw)
        self._draw_planes(dl, mvp, view)
        for ln in rest:
            r.lines(mvp, ln.seg, ln.rgba, ln.width * lw, depth=not ln.overlay)
        if len(dl.pts):
            r.points(mvp, dl.pts, dl.pt_rgba, ctx.settings.point_size)
        for fn in ctx.extra_draw:
            fn(r, self)
        tool = getattr(ctx, "tool3d", None)
        if tool is not None and hasattr(tool, "draw_gl"):
            tool.draw_gl(r, self)

    def _draw_planes(self, dl, mvp, view) -> None:
        """Image planes: the current camera's plate on a quad in front of it;
        other cameras' planes as outlines."""
        r, ctx = self.r, self.ctx
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        for _cid, verts, active in dl.planes:
            pview = ctx.camera_view(frame=ctx.frame) if active else None
            if pview is not None and r.plate.upload(self._plate_image()):
                tuv = plate_proj.texture_coords(pview, verts)
                r.triangles(mvp, view, verts, tris, (1.0, 1.0, 1.0, 1.0), tuv, 1)
            seg = verts[[0, 1, 1, 2, 2, 3, 3, 0]]
            r.lines(mvp, seg, (0.75, 0.8, 0.85, 0.9) if active else (0.45, 0.55, 0.65, 0.8), 1.0)

    # -------------------------------------------------------------- overlay

    def _draw_overlay(self, p: QPainter, dl) -> None:
        p.setRenderHint(QPainter.Antialiasing, True)
        f = QFont(self.font().family(), 9)
        p.setFont(f)
        if dl is not None and dl.labels:
            pos, ok = self.vc.to_screen(np.array([l[0] for l in dl.labels]))
            for (x, text, col), (sx, sy), good in zip(dl.labels, pos, ok):
                if good and np.isfinite(sx):
                    p.setPen(_qc(col))
                    p.drawText(QPointF(sx + 6, sy - 4), text)
        if self.vc.kind == "perspective" or self.vc.kind == "camera":
            self._gizmo(p)
        p.setPen(QColor(150, 156, 162))
        tool = getattr(self.ctx, "tool3d", None)
        extra = f"   {tool.label}" if tool is not None and getattr(tool, "label", "") else ""
        p.drawText(8, 16, f"{self.title()}   frame {self.ctx.frame}{extra}")
        if self.hover_text:
            p.drawText(8, self.height() - 8, self.hover_text)
        if self._band is not None:
            x0, y0, x1, y1 = self._band
            p.setPen(QPen(QColor(240, 240, 235), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized())
        if not self._gl_ok and self.message:
            p.setPen(QColor(110, 116, 122))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
        if tool is not None and hasattr(tool, "draw_overlay"):
            p.save()
            tool.draw_overlay(p, self)
            p.restore()

    def _gizmo(self, p: QPainter) -> None:
        R = self.vc.view_matrix()[:3, :3]
        o = QPointF(36, self.height() - 36)
        for axis, col, name in ((0, (0.9, 0.3, 0.3, 1), "X"), (1, (0.4, 0.85, 0.35, 1), "Y"),
                                (2, (0.35, 0.55, 1.0, 1), "Z")):
            d = R[:, axis]
            e = QPointF(o.x() + d[0] * 24, o.y() - d[1] * 24)
            p.setPen(QPen(_qc(col), 2))
            p.drawLine(o, e)
            p.drawText(QPointF(e.x() + 2, e.y() + 4), name)

    # --------------------------------------------------------------- picking

    def pick(self, sx: float, sy: float):
        """('point', id) | ('mesh', id, world hit) | ('geo', id) | ('constraint', id)
        | None at a widget pixel. Geo objects and constraints are picked on
        their lines when 3D Orientation allows selecting them."""
        self.sync_camera()
        dl = self._last_dl or build_scene(self.ctx, self.vc)
        s = self.ctx.settings
        if len(dl.pts) and s.select_tracks:
            scr, _ok = self.vc.to_screen(dl.pts)
            k = raycast.nearest_vertex_screen(scr, (sx, sy), PICK_PX)
            if k >= 0:
                return ("point", dl.pt_ids[k])
        line_hit = self._pick_lines(dl, sx, sy)
        if line_hit is not None:
            return line_hit
        o, d = self.vc.ray(sx, sy)
        best = None
        for m in (dl.meshes if s.select_geo else ()):
            node = self.ctx.project.try_find(m.mesh_id)
            if node is not None:      # the model's own chunks: a lidar scan is not tested whole
                hit = heavy.ray_hit(self.ctx.mesh_data(node), self.ctx.mesh_world(node), o, d)
            else:
                hit = raycast.ray_triangles(o, d, m.verts[m.tris])
            if hit is not None and (best is None or hit.t < best[2].t):
                best = ("mesh", m.mesh_id, hit)
        return best

    # ------------------------------------------------------------------ keys

    def _key_action(self, e):
        """What a key does over a 3D view, or None to leave it alone."""
        ctx, k = self.ctx, e.key()
        mods = e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier | Qt.AltModifier)
        tool = ctx.tool3d
        if mods == Qt.ControlModifier:
            return {Qt.Key_D: ctx.duplicate_meshes, Qt.Key_H: ctx.hide_selected}.get(k)
        if mods == Qt.ShiftModifier and k == Qt.Key_H:
            return ctx.show_hidden_meshes
        if k in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) and hasattr(tool, "size"):
            return lambda: (setattr(tool, "size", min(4.0, max(0.25, tool.size * (0.85 if k == Qt.Key_Minus
                                                                                  else 1.18)))), self.update())
        if mods:
            return None
        if k == Qt.Key_Escape and getattr(tool, "drag", None) is not None and hasattr(tool, "cancel"):
            return lambda: (setattr(self, "_drag", None), tool.cancel())
        modes = {Qt.Key_Q: "select", Qt.Key_W: "move", Qt.Key_E: "rotate", Qt.Key_R: "scale"}
        if k in modes:
            return lambda: ctx.key_tool(modes[k])
        return {Qt.Key_A: self.frame_all,       # F is Full Frame / View All (image, curves); O frames the selection
                Qt.Key_Delete: ctx.delete_selected, Qt.Key_Backspace: ctx.delete_selected,
                Qt.Key_4: lambda: ctx.show_meshes("wireframe"), Qt.Key_5: lambda: ctx.show_meshes("shaded"),
                Qt.Key_6: lambda: ctx.set(project_plate=not ctx.settings.project_plate)}.get(k)

    def event(self, e) -> bool:
        # claim the key before a window shortcut with the same letter takes it
        if e.type() == QEvent.ShortcutOverride and self._key_action(e) is not None:
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        act = self._key_action(e)
        if act is None:
            super().keyPressEvent(e)
            return
        self.sync_camera()
        act()
        self.update()

    def enterEvent(self, e) -> None:
        if not typing():
            self.setFocus(Qt.MouseFocusReason)
        super().enterEvent(e)

    # ----------------------------------------------------------------- input

    def wheelEvent(self, e) -> None:
        steps = e.angleDelta().y() / 120.0
        if steps:
            self.sync_camera()
            pos = e.position()
            self.vc.dolly(steps, (pos.x(), pos.y()))
            self.update()

    def mousePressEvent(self, e) -> None:
        self.ctx.last_3d_pane = self
        self.ctx.moving = True            # Performance Rendering: models as boxes while the view moves
        pos = e.position()
        alt = bool(e.modifiers() & Qt.AltModifier)
        b = e.button()
        self.sync_camera()
        if alt and b == Qt.LeftButton:
            self._drag = ("select", pos.x(), pos.y())
            self._band = (pos.x(), pos.y(), pos.x(), pos.y())
        elif b == Qt.MiddleButton:
            self._drag = ("pan", pos.x(), pos.y())
        elif b == Qt.RightButton:
            self._right_moved = 0.0
            self._drag = ("dolly", pos.x(), pos.y())
        elif b == Qt.LeftButton:
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None and tool.press(self, e, pos.x(), pos.y()):
                self._drag = ("tool", pos.x(), pos.y())
            elif self.vc.kind != "camera":
                self._drag = ("orbit", pos.x(), pos.y())
        else:
            super().mousePressEvent(e)

    def _pick_lines(self, dl, sx, sy):
        """Geo objects and constraints under the mouse (on screen, PICK_PX)."""
        from rexjaw.core.geometry.geo import is_geo

        cands = []
        if getattr(self.ctx, "allow_geo", False):
            for m in dl.meshes:
                node = self.ctx.project.try_find(m.mesh_id)
                if node is not None and is_geo(node) and len(m.edges):
                    cands.append(("geo", m.mesh_id, m.verts[m.edges.reshape(-1)]))
        if getattr(self.ctx, "allow_constraints", False):
            cands += [("constraint", cid, seg) for cid, seg in dl.constraint_segs]
        best = None
        for kind, nid, seg in cands:
            scr, ok = self.vc.to_screen(np.asarray(seg).reshape(-1, 3))
            a, b = scr[0::2], scr[1::2]
            good = np.asarray(ok)[0::2] & np.asarray(ok)[1::2]
            ab = b - a
            t = np.clip(np.einsum("ij,ij->i", (sx, sy) - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12),
                        0, 1)
            dist = np.linalg.norm(a + ab * t[:, None] - (sx, sy), axis=1)
            dist = np.where(good, dist, np.inf)
            if len(dist) and dist.min() <= PICK_PX and (best is None or dist.min() < best[0]):
                best = (float(dist.min()), kind, nid)
        return (best[1], best[2]) if best is not None else None

    def _click_select(self, sx, sy, add: bool) -> None:
        hit = self.pick(sx, sy)
        if hit is None:
            if not add:
                self.ctx.mesh_selection = []
                self.ctx.select_points([])
            return
        browser = self.ctx.window.browser
        if add and hit[1] in browser.selected_ids():     # Shift toggles
            browser.select([i for i in browser.selected_ids() if i != hit[1]])
            self.ctx.mesh_selection = [i for i in self.ctx.mesh_selection if i != hit[1]]
            self.ctx.changed.emit()
        elif hit[0] == "point":
            if not add:
                self.ctx.mesh_selection = []
            self.ctx.select_points([hit[1]], add)
        elif hit[0] == "constraint":
            if not add:
                self.ctx.mesh_selection = []
            browser.select(([*browser.selected_ids()] if add else []) + [hit[1]])
        else:
            if not add:
                browser.select([])
            self.ctx.select_meshes([hit[1]], add)

    def _band_select(self, x0, y0, x1, y1, add: bool) -> None:
        """Select the 3D points and the models inside a screen rectangle (as the
        selection toggles allow). A model is in when one of its vertices or
        face centres is inside the rectangle."""
        dl = self._last_dl or build_scene(self.ctx, self.vc)
        s = self.ctx.settings
        lo, hi = np.minimum([x0, y0], [x1, y1]), np.maximum([x0, y0], [x1, y1])
        ids = []
        if len(dl.pts) and s.select_tracks:
            scr, ok = self.vc.to_screen(dl.pts)
            inside = np.asarray(ok) & np.all((scr >= lo) & (scr <= hi), axis=1)
            ids = [pid for pid, k in zip(dl.pt_ids, inside) if k]
        mids = []
        if s.select_geo:
            for m in dl.meshes:
                if not len(m.verts):
                    continue
                probe = m.verts
                if len(m.tris):
                    probe = np.vstack([m.verts, m.verts[m.tris].mean(1)])
                scr, ok = self.vc.to_screen(probe)
                if np.any(np.asarray(ok) & np.all((scr >= lo) & (scr <= hi), axis=1)):
                    mids.append(m.mesh_id)
        if not add:
            self.ctx.mesh_selection = []
        self.ctx.select_points(ids, add)
        if mids:
            self.ctx.select_meshes(mids, add=True)

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if self._drag is None:
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None and hasattr(tool, "hover") and tool.hover(self, e, pos.x(), pos.y()):
                self.update()
            return
        mode, lx, ly = self._drag
        dx, dy = pos.x() - lx, pos.y() - ly
        if mode == "orbit":
            self.vc.orbit(dx, dy)
        elif mode == "pan":
            self.vc.pan(dx, dy)
        elif mode == "dolly":
            self._right_moved += abs(dx) + abs(dy)
            self.vc.dolly(dx / 40.0)
        elif mode == "select":
            self._band = (*self._band[:2], pos.x(), pos.y())
            self.update()
            return
        elif mode == "tool":
            self.ctx.tool3d.move(self, e, pos.x(), pos.y())
        self._drag = (mode, pos.x(), pos.y())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if getattr(self.ctx, "moving", False):
            self.ctx.moving = False
            self.update()
        if self._drag is not None and self._drag[0] == "tool":
            pos = e.position()
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None:
                tool.release(self, e, pos.x(), pos.y())
        elif self._drag is not None and self._drag[0] == "select" and self._band is not None:
            x0, y0 = self._band[:2]
            pos = e.position()
            self._band = None
            self.sync_camera()
            add = bool(e.modifiers() & Qt.ShiftModifier)
            if abs(pos.x() - x0) + abs(pos.y() - y0) < CLICK_PX:
                self._click_select(x0, y0, add)
            else:
                self._band_select(x0, y0, pos.x(), pos.y(), add)
        self._drag = None
        self.update()

    def contextMenuEvent(self, e) -> None:
        if e.modifiers() & Qt.AltModifier or self._right_moved >= CLICK_PX:
            return  # a right drag is a dolly
        builder = getattr(self.ctx, "menu_builder", None)
        if builder is not None:
            menu = builder(self)
            if menu is not None:
                menu.exec(e.globalPos())
