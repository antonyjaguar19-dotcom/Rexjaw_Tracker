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
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QMessageBox

from rexjaw.core.commands import SetData
from rexjaw.core.geometry import lineup, plate_proj, raycast, xform
from rexjaw.ui.view3d.context import COMPARE_MODES, OVERLAY_MODES, get_context
from rexjaw.ui.view3d.scene_draw import frustum_lines, hex_rgba, scene_extent

log = logging.getLogger("rexjaw.view3d")

_SEL = QColor(255, 163, 61)


def _qcol(rgba, a=None) -> QColor:
    c = QColor.fromRgbF(*[float(v) for v in rgba[:3]])
    c.setAlphaF(float(rgba[3] if a is None else a))
    return c


class PlateOverlay:
    """viewport overlay fn(painter, xf, frame)."""

    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)
        self.vp = window.viewport
        self.r = None
        self.r_ctx = None
        self.gl_failed = False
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

    # ------------------------------------------------------------ drawing

    def __call__(self, p, xf, frame) -> None:
        ctx = self.ctx
        s = ctx.settings
        cam = ctx.camera()
        if cam is None or not xform.has_motion(cam):
            return
        view = ctx.camera_view(cam, frame)
        mode = s.overlay_mode
        show = mode != "off" and ctx.project.meshes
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
            if mode in ("shaded", "transparent", "projected") or s.compare == "difference":
                drew_gl = self._draw_gl(p, xf, view, mode, clip)
            if mode == "wireframe" or not drew_gl:
                self._draw_wire(p, xf, view)
            elif mode != "projected" and s.compare != "difference":
                self._draw_wire(p, xf, view, alpha=0.5)
            p.restore()
        if s.compare == "wipe" and mode != "off":
            x = xf.ww * float(s.wipe_pos)
            p.setPen(QPen(QColor(232, 163, 61), 1, Qt.DashLine))
            p.drawLine(QPointF(x, 0), QPointF(x, xf.wh))
        if s.show_frustums:
            self._draw_cones(p, xf, view, cam)
        self._draw_lineup(p, xf, view, cam, frame)
        if s.compare != "off" and mode != "off":
            p.setPen(QColor(232, 163, 61))
            p.drawText(8, 34, f"compare: {s.compare}")

    def _draw_wire(self, p, xf, view, alpha=1.0) -> None:
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for m in self.ctx.project.meshes:
            if m.display == "hidden":
                continue
            md = self.ctx.mesh_data(m)
            if not len(md.edges):
                continue
            V = xform.apply(self.ctx.mesh_world(m), md.vertices)
            seg = plate_proj.wire_on_plate(view, V, md.edges)
            if not len(seg):
                continue
            w = self.to_widget(seg.reshape(-1, 2), xf).reshape(-1, 2, 2)
            sel = m.id in self.ctx.mesh_selection
            col = _SEL if sel else _qcol(hex_rgba(m.color), alpha)
            p.setPen(QPen(col, 1.5 if sel else 1.0))
            lines = [(QPointF(a[0], a[1]), QPointF(b[0], b[1])) for a, b in w if np.all(np.isfinite([a, b]))]
            for a, b in lines:
                p.drawLine(a, b)

    def _draw_cones(self, p, xf, view, cam) -> None:
        ext = scene_extent(self.ctx)
        p.setPen(QPen(QColor(140, 200, 255, 150), 1))
        for c in self.ctx.project.cameras:
            if c.id == cam.id or not xform.has_motion(c):
                continue
            other = self.ctx.camera_view(c)
            seg = frustum_lines(other, ext * 0.08).reshape(-1, 2, 3)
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
            if mode == "projected" or diff:
                ref = s.ref_frame or ctx.frame
                ref_view = ctx.camera_view(frame=ref)
                img = self.vp._image if ref == ctx.frame else self._frame_image(ref)
                if img is not None and r.plate.upload(img):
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
            for m in ctx.project.meshes:
                if m.display == "hidden":
                    continue
                md = ctx.mesh_data(m)
                if not len(md.tris):
                    continue
                V = xform.apply(ctx.mesh_world(m), md.vertices)
                px, depth, front = plate_proj.project_vertices(view, V)
                keep = front[md.tris].all(1)
                tris = md.tris[keep]
                if not len(tris):
                    continue
                w = self.to_widget(np.where(np.isfinite(px), px, 0), xf)
                F = ww / 2.0
                d = np.where(front, depth, 1.0)
                P = np.stack([(w[:, 0] - ww / 2) * d / F, -(w[:, 1] - wh / 2) * d / F, -d], 1)
                near = max(float(d[front].min()) * 0.5, 1e-3)
                far = float(d[front].max()) * 2 + 1.0
                mvp = np.array([[1, 0, 0, 0], [0, F / (wh / 2), 0, 0],
                                [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                                [0, 0, -1, 0]], np.float64)
                tuv = plate_proj.texture_coords(ref_view, V) if textured else None
                base = hex_rgba(m.color)
                if m.id in ctx.mesh_selection:
                    base = (1.0, 0.64, 0.24, 1.0)
                alpha = 1.0 if (mode in ("shaded", "projected") or diff) and m.display != "transparent" else 0.4
                r.triangles(mvp, np.eye(4), P, tris, base[:3] + (alpha,), tuv, textured,
                            write_depth=alpha >= 1.0, blend=alpha < 1.0, extra=extra)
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
        V = xform.apply(W, md.vertices)
        scr, _ok = view.vc.to_screen(V)
        k = raycast.nearest_vertex_screen(scr, (sx, sy), 12.0)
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


class LineupPlateTool:
    """2D viewport tool while lineup mode is on."""

    def __init__(self, lu: "Lineup"):
        self.lu = lu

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
            V = xform.apply(self.ctx.mesh_world(m), md.vertices)
            px, front = view.project(V)
            k = raycast.nearest_vertex_screen(np.where(front[:, None], px, np.nan), xy, tol)
            if k >= 0:
                d = float(np.linalg.norm(px[k] - xy))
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
