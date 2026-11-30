"""A 3D pane: perspective, top, front, side or through-camera view of the scene.

Navigation: Alt+left drag orbits (perspective; in a through-camera pane it
first leaves the camera at its pose), middle drag or Alt+middle pans, wheel or
Alt+right drag dollies. Left click selects points / meshes (Shift adds), unless
a 3D tool (scene manipulator, lineup picking) takes the click. Right click
opens the pane menu.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from rexjaw.core.geometry import plate_proj, raycast
from rexjaw.ui.view3d.camera3d import LABELS, ViewCamera
from rexjaw.ui.view3d.scene_draw import SELECT, build_scene

log = logging.getLogger("rexjaw.view3d")

PICK_PX = 8.0


def _qc(rgba) -> QColor:
    return QColor.fromRgbF(*[float(np.clip(c, 0, 1)) for c in rgba])


class View3DWidget(QOpenGLWidget):
    kind_changed = Signal(str)

    def __init__(self, ctx, kind: str = "perspective", parent=None):
        super().__init__(parent)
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
        chunks = [dl.pts] + [m.verts for m in dl.meshes]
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
        GL.glClearColor(0.105, 0.115, 0.125, 1.0)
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
        mvp, view = vc.mvp(), vc.view_matrix()
        shot = vc.shot
        # through-camera: the plate behind, undistorted to match the pinhole geometry
        if vc.kind == "camera" and shot is not None and r.plate.upload(self._plate_image()):
            ideal, uv = plate_proj.plate_grid(shot)
            x0, y0, x1, y1 = vc.plate_rect()
            wx = x0 + ideal[:, 0] / shot.width * (x1 - x0)
            wy = y0 + ideal[:, 1] / shot.height * (y1 - y0)
            ndc = np.stack([2 * wx / vc.width - 1, 1 - 2 * wy / vc.height], 1)
            r.image_grid(ndc, uv, 33, 19)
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
            edge_col = SELECT if m.selected else m.rgba
            if m.display in ("shaded", "transparent") or proj_view is not None:
                alpha = 0.35 if m.display == "transparent" else 1.0
                tuv = None
                if proj_view is not None:
                    tuv = plate_proj.texture_coords(proj_view, m.verts)
                r.triangles(mvp, view, m.verts, m.tris, m.rgba[:3] + (alpha,), tuv, 1,
                            write_depth=alpha >= 1.0, blend=alpha < 1.0)
                ec = tuple(c * 0.55 for c in edge_col[:3]) + (1.0,) if not m.selected else edge_col
                r.lines(mvp, m.verts[m.edges.reshape(-1)], ec)
            else:
                r.lines(mvp, m.verts[m.edges.reshape(-1)], edge_col, 1.5 if m.selected else 1.0)
        for ln in rest:
            r.lines(mvp, ln.seg, ln.rgba, ln.width, depth=not ln.overlay)
        if len(dl.pts):
            r.points(mvp, dl.pts, dl.pt_rgba, ctx.settings.point_size)
        tool = getattr(ctx, "tool3d", None)
        if tool is not None and hasattr(tool, "draw_gl"):
            tool.draw_gl(r, self)
        return dl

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
        """('point', id) | ('mesh', id, world hit) | None at a widget pixel."""
        self.sync_camera()
        dl = self._last_dl or build_scene(self.ctx, self.vc)
        if len(dl.pts):
            scr, _ok = self.vc.to_screen(dl.pts)
            k = raycast.nearest_vertex_screen(scr, (sx, sy), PICK_PX)
            if k >= 0:
                return ("point", dl.pt_ids[k])
        o, d = self.vc.ray(sx, sy)
        best = None
        for m in dl.meshes:
            hit = raycast.ray_triangles(o, d, m.verts[m.tris])
            if hit is not None and (best is None or hit.t < best[2].t):
                best = ("mesh", m.mesh_id, hit)
        return best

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
        pos = e.position()
        alt = bool(e.modifiers() & Qt.AltModifier)
        b = e.button()
        self.sync_camera()
        if alt and b == Qt.LeftButton:
            if self.vc.kind == "camera" and self.vc.shot is not None:
                self.vc.take_pose_from(self.vc.shot)
                self.kind_changed.emit(self.vc.kind)
            self._drag = ("orbit", pos.x(), pos.y())
        elif b == Qt.MiddleButton:
            self._drag = ("pan", pos.x(), pos.y())
        elif alt and b == Qt.RightButton:
            self._drag = ("dolly", pos.x(), pos.y())
        elif b == Qt.LeftButton:
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None and tool.press(self, e, pos.x(), pos.y()):
                self._drag = ("tool", pos.x(), pos.y())
            else:
                self._click_select(pos.x(), pos.y(), bool(e.modifiers() & Qt.ShiftModifier))
        else:
            super().mousePressEvent(e)

    def _click_select(self, sx, sy, add: bool) -> None:
        hit = self.pick(sx, sy)
        if hit is None:
            if not add:
                self.ctx.mesh_selection = []
                self.ctx.select_points([])
            return
        if hit[0] == "point":
            if not add:
                self.ctx.mesh_selection = []
            self.ctx.select_points([hit[1]], add)
        else:
            if not add:
                self.ctx.window.browser.select([])
            self.ctx.select_meshes([hit[1]], add)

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
            self.vc.dolly(dx / 40.0)
        elif mode == "tool":
            self.ctx.tool3d.move(self, e, pos.x(), pos.y())
        self._drag = (mode, pos.x(), pos.y())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None and self._drag[0] == "tool":
            pos = e.position()
            tool = getattr(self.ctx, "tool3d", None)
            if tool is not None:
                tool.release(self, e, pos.x(), pos.y())
        self._drag = None
        self.update()

    def contextMenuEvent(self, e) -> None:
        if e.modifiers() & Qt.AltModifier:
            return  # Alt+right drag is dolly
        builder = getattr(self.ctx, "menu_builder", None)
        if builder is not None:
            menu = builder(self)
            if menu is not None:
                menu.exec(e.globalPos())
