"""Lineup tools that link 2D points and 3D models.

Project: Project Points on 3D Models gives points the position where the
camera ray of their 2D track meets a model (selected points and models, or all
of them when none is selected). "As Survey" also fixes them there, so the next
calc keeps them. Show Projected Points draws those spots live, on the models
in the 3D views, before anything is changed.

Extract: with Extract Vertex, Extract Edge or Extract Face on, the element under
the mouse lights up in the 2D and 3D views. A click turns its vertex, its two
ends or its corners into points surveyed "lineup" (3DE's Lineup Only Surveyed):
drag them onto the plate in the Lineup view (F5) to line the camera up. Esc, or the same
button again, leaves the tool.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPen, QPolygonF
from PySide6.QtWidgets import QMessageBox

from rexjaw.core.geometry import extract, heavy, point_project, xform
from rexjaw.ui.extensions.track_tools import AltSelects
from rexjaw.ui.view3d.context import get_context

log = logging.getLogger("rexjaw.view3d")

PICK_PX = 14.0
LIGHT = (1.0, 0.82, 0.24, 1.0)
PROJ = (0.35, 0.90, 1.0, 1.0)
LABELS = {"vertex": "Extract Vertex", "edge": "Extract Edge", "face": "Extract Face"}
MAX_LIVE_TRIS = 400_000     # above this the live markers look at the selected models only


class ProjectedPoints:
    """Where the 2D points of this frame land on the models, kept until something changes."""

    def __init__(self, ctx):
        self.ctx = ctx
        self._key = None
        self._found: dict = {}

    def meshes(self):
        ms = [m for m in self.ctx.project.meshes if m.visible]
        if sum(len(self.ctx.mesh_data(m).tris) for m in ms) > MAX_LIVE_TRIS:
            ms = [m for m in ms if m.id in self.ctx.mesh_selection]
        return ms

    def get(self) -> dict:
        ctx = self.ctx
        cam = ctx.camera()
        if cam is None or not ctx.project.meshes or not xform.has_motion(cam):
            return {}
        ms = self.meshes()
        view = ctx.camera_view(cam)
        tracks = [(p, p.tracks[cam.id].at(ctx.frame)) for p in ctx.project.points() if cam.id in p.tracks]
        tracks = [(p, xy) for p, xy in tracks if xy is not None]
        key = (ctx.frame, view.cam2world.tobytes(), view.fx, view.fy, view.cx, view.cy,
               repr(view.lens.distortion) + view.lens.model if view.lens is not None else "",
               tuple((p.id, xy) for p, xy in tracks),
               tuple((m.id, id(ctx.mesh_data(m)), ctx.mesh_world(m).tobytes()) for m in ms))
        pb = getattr(getattr(ctx, "window", None), "playback", None)
        if key != self._key and pb is not None and getattr(pb, "playing", False):
            return {}           # not while the shot plays: worked out again when it stops
        if key != self._key:
            self._key = key
            self._found, _ = point_project.hits(ctx.project, cam, ctx.frame, ms, [p.id for p, _xy in tracks],
                                                False, *ctx.plate_size(cam), world=ctx.mesh_world,
                                                data=ctx.mesh_data) if ms and tracks else ({}, [])
        return self._found

    def draw_gl(self, r, view) -> None:
        found = self.get()
        if not found:
            return
        sel = set(self.ctx.selected_point_ids())
        X = self.ctx.world_preview([v[0] for v in found.values()])
        o = self.ctx.world_preview([self.ctx.camera_view().center])[0]
        mvp = view.vc.mvp()
        rays = [x for pid, x in zip(found, X) if pid in sel]
        if rays and view.vc.kind != "camera":
            seg = np.array([p for x in rays for p in (o, x)])
            r.lines(mvp, seg, PROJ[:3] + (0.55,), 1.0)
        col = np.array([LIGHT if pid in sel else PROJ for pid in found])
        size = self.ctx.settings.point_size
        r.points(mvp, X, (0.05, 0.06, 0.07, 1.0), size + 5.0, depth=False)
        r.points(mvp, X, col, size + 2.0, depth=False)


class Models:
    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)
        self.projected = ProjectedPoints(self.ctx)
        self.kind = ""                 # "", vertex, edge, face
        self.hover: tuple | None = None        # (mesh id, vertex indices)
        self.plate_tool = ExtractPlate(self)
        self.tool3d = Extract3D(self)
        self._prev_tool = None
        window.viewport.overlays.append(self.draw_plate)

    def message(self, text: str, ms: int = 8000) -> None:
        self.w.statusBar().showMessage(text, ms)

    # ------------------------------------------------------------- project

    def targets(self):
        """(point ids, models) the command works on."""
        ctx = self.ctx
        cam = ctx.camera()
        ids = ctx.selected_point_ids()
        if not ids and cam is not None:
            ids = [p.id for p in ctx.project.points() if cam.id in p.tracks]
        meshes = ctx.selected_meshes() or [m for m in ctx.project.meshes if m.visible]
        return ids, meshes

    def project_points(self, survey: bool = True) -> int:
        ctx = self.ctx
        cam = ctx.camera()
        ids, meshes = self.targets()
        why = ("Add a camera first." if cam is None else
               "Calc the camera first: projecting needs to know where the camera is." if not xform.has_motion(cam) else
               "Add or import a 3D model first." if not meshes else
               "Track some 2D points first." if not ids else "")
        if why:
            QMessageBox.information(self.w, "Project Points on 3D Models", why)
            return 0
        cmds, missed = point_project.project_commands(ctx.project, cam, ctx.frame, meshes, ids, survey,
                                                      *ctx.plate_size(cam))
        n = len(ids) - len(missed)
        if cmds:
            ctx.session.batch("Project points on 3D models", cmds)
        self.message(f"Projected {n} of {len(ids)} points on {len(meshes)} model(s)"
                     + (", now exact survey points" if survey and n else ", solved position only")
                     + (f". {len(missed)} do not hit a model." if missed else "."))
        return n

    # ------------------------------------------------------------- extract

    def set_kind(self, kind: str) -> None:
        """Turn an extract tool on; the one that is on again turns it off."""
        on = kind if kind != self.kind else ""
        lu = getattr(self.ctx, "lineup", None)
        if on and lu is not None and lu.active:
            lu.set_active(False)
        vp = self.w.viewport
        if on and not self.ctx.project.meshes:
            QMessageBox.information(self.w, LABELS[on], "Add or import a 3D model first.")
            on = ""
        if on and not self.kind:
            self._prev_tool = vp.tool
        if on:
            vp.set_tool(self.plate_tool)
            self.ctx.tool3d = self.tool3d
            if self.ctx.settings.overlay_mode == "off":
                self.ctx.set(overlay_mode="wireframe")
            self.say_what_a_click_does(on)
        else:
            if vp.tool is self.plate_tool:
                vp.set_tool(self._prev_tool)
            if self.ctx.tool3d is self.tool3d:
                self.ctx.tool3d = None
        self.kind, self.hover = on, None
        self.sync()
        self.ctx.changed.emit()
        vp.update()

    def selected_tracks(self) -> list:
        return [p for p in (self.ctx.project.try_find(i) for i in self.ctx.selected_point_ids())
                if p is not None and extract.is_tracked(p)]

    def say_what_a_click_does(self, kind: str = "") -> None:
        kind = kind or self.kind
        if not kind:
            return
        done = "One pick, then it switches off (as in 3DE); click again or Esc to stop without one."
        tracked = self.selected_tracks() if kind == "vertex" else []
        if tracked:
            who = tracked[0].name if len(tracked) == 1 else f"{len(tracked)} tracks"
            self.message(f"{LABELS[kind]}: {who} selected, a click puts it on the vertex. For a new lineup point "
                         "Alt+click an empty spot of the plate first (selects none).")
        else:
            self.message(f"{LABELS[kind]}: click the {kind} on a model for new lineup points. {done}")

    def sync(self) -> None:
        """Buttons show the tool that is really on (another tool may have replaced it)."""
        if self.kind and self.ctx.tool3d is not self.tool3d and self.w.viewport.tool is not self.plate_tool:
            self.kind, self.hover = "", None
        for k in extract.KINDS:
            self.w.reg[f"lineup.extract_{k}"].setChecked(k == self.kind)

    def extract(self, mesh, vertices) -> list[str]:
        ctx = self.ctx
        if self.kind == "vertex" and len(vertices) == 1:
            tracked = self.selected_tracks()
            if len(tracked) > 1:
                self.message("Select one 3D track to put it on a vertex (or none to make new points)")
                return []
            if tracked:
                return self.assign(tracked[0], mesh, vertices[0])
        group = extract.target_group(ctx.project, mesh, ctx.camera())
        if group is None:
            QMessageBox.information(self.w, "Extract", "Add a point group first.")
            return []
        cmds, ids = extract.extract_commands(ctx.project, mesh, ctx.mesh_data(mesh), ctx.mesh_world(mesh), vertices,
                                             group, ctx.frame)
        if cmds:
            ctx.session.batch(LABELS.get(self.kind, "Extract points"), cmds)
        ctx.select_points(ids)
        new = len(cmds)
        self.message(f"{new} point(s) extracted from {mesh.name}"
                     + (f", {len(ids) - new} already there" if len(ids) > new else "")
                     + ". Lineup (F5): drag a point onto the plate; the camera follows.")
        if ids:
            self._done()
        return ids

    def _done(self) -> None:
        """3DE's extract modes are temporary: after a pick the tool switches off
        (after the click that made it has been handled)."""
        kind = self.kind
        if kind:
            QTimer.singleShot(0, lambda: self.set_kind(kind) if self.kind == kind else None)

    def assign(self, point, mesh, vertex: int) -> list[str]:
        """Extract Vertex with a 3D track selected: the track goes onto the vertex."""
        ctx = self.ctx
        cmds = extract.assign_commands(ctx.project, point, mesh, ctx.mesh_data(mesh), ctx.mesh_world(mesh), vertex,
                                       ctx.frame)
        ctx.session.batch(f"Put {point.name} on a vertex", cmds)
        ctx.select_points([point.id])
        self.message(f"{point.name} is on vertex {vertex} of {mesh.name} (exact survey). "
                     "Select the next track and turn Extract Vertex on again for its vertex.")
        self._done()
        return [point.id]

    # ------------------------------------------------------------- picking

    def _plate_vertices(self, m, md, W, to_screen, key):
        """(vertex indices, world positions, KD-tree of their plate pixels) of a
        model, kept while the camera, frame and project stay as they are: a
        lidar scan is projected once, not on every mouse move."""
        from scipy.spatial import cKDTree

        cache = self.__dict__.setdefault("_plate_px", {})
        full = (key, m.id, np.asarray(W, np.float64).tobytes(), id(md))
        hit = cache.get(m.id)
        if hit is not None and hit[0] == full:
            return hit[1]
        V = xform.apply(W, md.vertices)
        px, ok = to_screen(V)
        px = np.asarray(px, np.float64)
        good = np.asarray(ok, bool) & np.isfinite(px).all(1)
        idx = np.nonzero(good)[0]
        out = (idx, V, cKDTree(px[idx]) if len(idx) else None, px)
        cache.clear() if len(cache) > 8 else None
        cache[m.id] = (full, out)
        return out

    def pick_screen(self, to_screen, center, at, radius=PICK_PX, meshes=None, plate_key=None):
        """(mesh, vertex indices) under a screen spot. `to_screen`: world points to
        (pixels, in-front mask). `center`: the eye, to leave out hidden vertices.
        `plate_key`: the camera state when `to_screen` is the plate's (vertex
        projections are then kept between mouse moves)."""
        best = None
        ms = meshes or [m for m in self.ctx.project.meshes if m.visible]
        for m in ms:
            md = self.ctx.mesh_data(m)
            if not len(md.vertices):
                continue
            W = self.ctx.mesh_world(m)
            if self.kind == "vertex" and plate_key is not None and heavy.is_heavy(md):
                idx, V, tree, px = self._plate_vertices(m, md, W, to_screen, plate_key)
                near = [] if tree is None else tree.query_ball_point(np.asarray(at, np.float64), radius)
                k = idx[np.asarray(near, np.int64)] if len(near) else np.zeros(0, np.int64)
                d = np.linalg.norm(px[k] - at, axis=1)
                order = np.argsort(d)[:6]
                cand = [(float(d[j]), [int(k[j])], V[k[j]]) for j in order]
            elif self.kind == "vertex":
                # a lidar scan: only the vertices of the chunks under the mouse (heavy.py)
                idx, Vc, px = heavy.screen_candidates(md, W, to_screen, at, radius)
                d = np.linalg.norm(px - at, axis=1)
                order = np.argsort(np.where(np.isfinite(d), d, np.inf))[:6]
                cand = [(float(d[k]), [int(idx[k])], Vc[k]) for k in order if d[k] <= radius]
            elif len(md.edges):
                V = xform.apply(W, md.vertices)
                px, ok = to_screen(V)
                px = np.where(ok[:, None], px, np.nan)
                a, b = px[md.edges[:, 0]], px[md.edges[:, 1]]
                cand = []
                alive = np.isfinite(a).all(1) & np.isfinite(b).all(1)
                for _ in range(6):
                    k = extract.nearest_edge_screen(a, b, at, radius, alive)
                    if k < 0:
                        break
                    alive[k] = False
                    cand.append((len(cand) * 1e-3, [int(v) for v in md.edges[k]], V[md.edges[k]].mean(0)))
            else:
                cand = []
            if not cand:
                continue
            # of several vertices on top of each other, the one in front is meant
            solid = m.show_polygons and len(md.tris)
            for dist, verts, X in cand:
                depth = float(np.linalg.norm(X - center)) if center is not None else 0.0
                hidden = bool(solid and center is not None and not heavy.visible(md, W, center, [X])[0])
                key = (hidden, round(dist / 3.0), depth)
                if best is None or key < best[0]:
                    best = (key, m, verts)
        return None if best is None else (best[1], best[2])

    def pick_face(self, origin, direction, meshes=None):
        best = None
        for m in meshes or [m for m in self.ctx.project.meshes if m.visible]:
            md = self.ctx.mesh_data(m)
            if not len(md.tris):
                continue
            h = heavy.ray_hit(md, self.ctx.mesh_world(m), origin, direction)
            if h is not None and (best is None or h.t < best[0]):
                best = (h.t, m, h.tri)
        if best is None:
            return None
        return best[1], extract.face_vertices(self.ctx.mesh_data(best[1]), best[2])

    def pick_plate(self, xy):
        view = self.ctx.camera_view()
        if view is None:
            return None
        xy = np.asarray(xy, np.float64)
        if self.kind == "face":
            o, d = view.ray(xy[None])
            return self.pick_face(o[0], d[0])
        cam = self.ctx.camera()
        key = (getattr(cam, "id", None), self.ctx.frame, getattr(self.ctx.session, "revision", 0),
               view.width, view.height)
        return self.pick_screen(view.project, view.center, xy, PICK_PX / max(self.w.viewport.xf.zoom, 1e-6),
                                plate_key=key)

    def pick_3d(self, pane, sx, sy):
        o, d = pane.vc.ray(sx, sy)
        if self.kind == "face":
            return self.pick_face(o, d)
        return self.pick_screen(pane.vc.to_screen, o, np.array([sx, sy], np.float64))

    def set_hover(self, hit) -> None:
        new = None if hit is None else (hit[0].id, tuple(hit[1]))
        if new != self.hover:
            self.hover = new
            self.ctx.changed.emit()
            self.w.viewport.update()

    def hover_world(self):
        """World positions of the lit element, or None."""
        if self.hover is None:
            return None
        m = self.ctx.project.try_find(self.hover[0])
        if m is None:
            return None
        V = self.ctx.mesh_data(m).vertices
        idx = [i for i in self.hover[1] if i < len(V)]
        return xform.apply(self.ctx.mesh_world(m), V[idx]) if idx else None

    # ------------------------------------------------------------- drawing

    def draw_plate(self, p, xf, frame) -> None:
        if not self.kind:
            return
        self.sync()
        X = self.hover_world()
        view = self.ctx.camera_view()
        if X is None or view is None:
            return
        px, front = view.project(X)
        if not front.all():
            return
        w = self.ctx.plate_overlay.to_widget(px, xf)
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        c = QColor.fromRgbF(*LIGHT)
        p.setPen(QPen(c, 2.0))
        if len(w) > 2:
            f = QColor(c)
            f.setAlpha(70)
            p.setBrush(f)
            p.drawPolygon(QPolygonF([QPointF(*q) for q in w]))
        elif len(w) == 2:
            p.drawLine(QPointF(*w[0]), QPointF(*w[1]))
        p.setBrush(c)
        for q in w:
            p.drawEllipse(QPointF(*q), 4.0, 4.0)
        p.setBrush(Qt.NoBrush)


class ExtractPlate(AltSelects):
    """2D viewport tool while an extract tool is on."""

    def __init__(self, models: Models):
        self.m = models

    def _window(self):
        return self.m.w

    def alt_release(self, e) -> None:
        super().alt_release(e)
        self.m.say_what_a_click_does()       # the selection decides between a new point and the track's

    def _xy(self, ix, iy):
        return self.m.w.viewport.view_to_plate(np.array([[ix, iy]], np.float64))[0]

    def press(self, e, ix, iy) -> bool:
        if e is not None and e.button() != Qt.LeftButton:
            return False
        hit = self.m.pick_plate(self._xy(ix, iy))
        if hit is None:
            self.m.message(f"No {self.m.kind} of a model here", 3000)
            return True
        self.m.extract(*hit)
        return True

    def move(self, e, ix, iy) -> bool:
        self.m.set_hover(self.m.pick_plate(self._xy(ix, iy)))
        return False

    def key(self, e) -> bool:
        if e.key() == Qt.Key_Escape and self.m.kind:
            self.m.set_kind(self.m.kind)
            return True
        return False


class Extract3D:
    """3D pane tool while an extract tool is on. `drag` makes Esc in a 3D view end it."""

    def __init__(self, models: Models):
        self.m = models
        self.drag = True

    @property
    def label(self) -> str:
        return LABELS.get(self.m.kind, "")

    def cancel(self) -> None:
        if self.m.kind:
            self.m.set_kind(self.m.kind)

    def press(self, view, e, sx, sy) -> bool:
        hit = self.m.pick_3d(view, sx, sy)
        if hit is None:
            return False
        self.m.extract(*hit)
        return True

    def hover(self, view, _e, sx, sy) -> bool:
        self.m.set_hover(self.m.pick_3d(view, sx, sy))
        return False

    def move(self, *a) -> None:
        pass

    def release(self, *a) -> None:
        pass

    def draw_gl(self, r, view) -> None:
        X = self.m.hover_world()
        if X is None:
            return
        mvp = view.vc.mvp()
        if len(X) > 1:
            loop = [(X[i], X[(i + 1) % len(X)]) for i in range(len(X) if len(X) > 2 else 1)]
            r.lines(mvp, np.array(loop).reshape(-1, 3), LIGHT, 2.5, depth=False)
        r.points(mvp, X, LIGHT, 10.0, depth=False)


def install(window):
    ctx = get_context(window)
    models = Models(window)
    ctx.models = models
    ctx.extra_draw.append(lambda r, view: models.projected.draw_gl(r, view) if ctx.settings.show_projected else None)
    pb = getattr(window, "playback", None)
    if pb is not None and hasattr(pb, "playing_changed"):     # projected points come back when it stops
        pb.playing_changed.connect(lambda on: None if on else ctx.changed.emit())
    reg = window.reg
    m = window.scene_menu
    m.addSeparator()
    sub = m.addMenu("Project 2D Points")
    sub.addAction(reg.add("lineup.project", "Project Points on 3D Models", lambda: models.project_points(True),
                          "Make the selected points (all when none is selected) exact survey points where their "
                          "camera ray meets a model, as in 3DE: the next calc keeps them on the model"))
    sub.addAction(reg.add("lineup.project_survey", "Project Points (Solved Position Only)",
                          lambda: models.project_points(False),
                          "Move the points' solved positions onto the model, leaving them free (not survey)"))
    show = reg.add("lineup.show_projected", "Show Projected Points",
                   lambda: ctx.set(show_projected=not ctx.settings.show_projected),
                   "Draw where the 2D points of this frame land on the models, in the 3D views")
    show.setCheckable(True)
    show.setChecked(ctx.settings.show_projected)
    sub.addAction(show)
    ex = m.addMenu("Extract Points from 3D Model")
    for k in extract.KINDS:
        a = reg.add(f"lineup.extract_{k}", LABELS[k], lambda k=k: models.set_kind(k),
                    {"vertex": "Click a vertex: one lineup point there. With one 3D track selected, the track "
                               "goes onto the vertex (exact survey)",
                     "edge": "Click an edge: lineup points at its two ends",
                     "face": "Click a face: lineup points at its corners"}[k])
        a.setCheckable(True)
        ex.addAction(a)
    ctx.changed.connect(lambda: (models.sync(), show.setChecked(ctx.settings.show_projected)))

    def section(menu, _widget):
        for title, ids in (("Project 2D Points", ("lineup.project", "lineup.project_survey", "lineup.show_projected")),
                           ("Extract", tuple(f"lineup.extract_{k}" for k in extract.KINDS))):
            s = menu.addMenu(title)
            for aid in ids:
                s.addAction(reg[aid])

    ctx.menu_sections.append(section)
    return models
