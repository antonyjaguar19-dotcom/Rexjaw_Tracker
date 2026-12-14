"""Lineup in the 2D view, as in 3DE's lineup view (Lineup environment, F5).

Drag over the plate to move the camera (or, with "Move Object", the object
point group) while the geometry, grid and solved points follow live:

    Shift + left drag            rotate (pan / tilt); orbit around the pivot
    Shift + right drag           pan: slide the camera across the image plane
    Shift + middle drag          dolly in / out (towards the pivot)
    Shift + Ctrl + left drag     roll (around the pivot's ray)
    Shift + Ctrl + right drag    focal length (zoom)
    left drag on a point         drag a surveyed / lineup point (3DE's lineup
    (or Ctrl + left drag)        point drag): the camera (or its object) follows
                                 so the point goes to the mouse while the other
                                 surveyed points stay on their 2D positions. On
                                 release the dragged point gets a 2D key there
                                 (lineup points always; others when they have no
                                 2D position at the frame), so the next point
                                 dragged keeps it in place.

With "Respect Survey" on (default), the Shift drags keep the surveyed points
(exact, approximate, lineup; e.g. made by Project Points on 3D Models) on
their 2D tracks at this frame: the camera (or object) moves only as far as
they leave it free. One point: it turns and moves about that point; two:
about the line through them; three or more hold it (``LP.held_gesture``).

Release commits one undo step; Esc while dragging cancels. The pivot is the
selected point (solved or surveyed) when "Pivot On Selection" is on: it stays
put on the plate while you rotate, dolly or roll. "Whole Shot" moves the whole
camera path rigidly (a solved path keeps its shape); off, only the current
frame is keyed. "Survey Lineup" lines the camera (or object) up from the
surveyed points that have a 2D position at this frame; "Survey + Focal" also
solves the focal length. "Store Pose" / "Recall Pose" keep a pose to go back to.

Surveyed points (exact, approximate and lineup, as made by Extract Vertex /
Edge / Face) are drawn as diamonds where the survey position projects, with a
line to their 2D track (the survey deviation).

The pose math is in ``rexjaw.core.geometry.lineup_pose``.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF

from rexjaw.core.geometry import lineup_adjust as LA
from rexjaw.core.geometry import lineup_pose as LP
from rexjaw.core.geometry import xform
from rexjaw.core.scene import LINEUP_COLOR
from rexjaw.core.solve import transforms as T
from rexjaw.ui.view3d.context import get_context

log = logging.getLogger("rexjaw.view3d")

_SURVEY = QColor(255, 210, 60)
_LINEUP = QColor(LINEUP_COLOR)
_HINT = ("Shift+LMB rotate  ·  Shift+RMB pan  ·  Shift+MMB dolly  ·  Shift+Ctrl+LMB roll  ·  "
         "Shift+Ctrl+RMB focal  ·  LMB drag a lineup / surveyed point")
_LABELS = {"rotate": "Rotate", "pan": "Pan", "dolly": "Dolly", "roll": "Roll", "focal": "Focal length",
           "survey": "Survey point"}


class LineupNav:
    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)
        self.vp = window.viewport
        self.drag: dict | None = None
        self._preview: list = []
        self.poses: dict = {}          # node id -> stored world pose (4x4)
        self.pose_frames: dict[str, set[int]] = {}
        self.target_object = False
        self.whole_shot = False        # 3DE: lineup changes the current frame only (Options > Whole Shot for every key)
        self.respect_locks = True      # locked channels / frames stay (Calc's rule)
        self.pivot_on = True
        self.respect_survey = True     # Shift drags keep surveyed points on their 2D tracks
        self.survey_kinds = LP.SURVEY_KINDS   # Match Frame Lineup Points Only: ("lineup",)
        self.auto_match = False        # Auto Match Frame: match the frame after a point is dragged

    # ------------------------------------------------------------- state

    def active(self) -> bool:
        return getattr(self.w, "environment", "") == "Lineup"

    @property
    def project(self):
        return self.w.session.project

    def camera(self):
        return self.ctx.camera()

    def frame(self) -> int:
        return int(self.ctx.frame)

    def target_group(self):
        """The object point group moved with "Move Object" (the group of the
        selected points, else the first object group), or None for the camera."""
        if not self.target_object:
            return None
        p = self.project
        for pid in self.ctx.selected_point_ids():
            g = p.group_of(pid)
            if g.kind == "object":
                return g
        return next((g for g in p.groups if g.kind == "object"), None)

    def survey_group(self):
        return self.target_group() or next((g for g in self.project.groups if g.kind == "camera"), None)

    def point_world(self, pt, frame):
        g = self.project.group_of(pt.id)
        G = T.group_to_world(self.project, g, float(frame))
        if pt.solved:
            return xform.apply(G, np.asarray(pt.pos, np.float64).reshape(1, 3))[0]
        if pt.survey in ("exact", "approximate", "lineup"):
            return xform.apply(G, np.asarray(pt.survey_pos, np.float64).reshape(1, 3))[0]
        return None

    def pivot(self, frame):
        if not self.pivot_on:
            return None, None
        for pid in self.ctx.selected_point_ids():
            pt = self.project.try_find(pid)
            if pt is None:
                continue
            X = self.point_world(pt, frame)
            if X is not None:
                return X, pt
        return None, None

    # ------------------------------------------------------------ mapping

    def ideal(self, view, ix, iy) -> np.ndarray:
        """Ideal (undistorted) pixel of a viewport image position."""
        if self.vp.warp is not None:            # the view shows ideal pixels
            return np.array([ix, iy], np.float64)
        return view.undistort(np.array([[ix, iy]], np.float64))[0]

    def ideal_to_widget(self, view, uv, xf):
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        vc = uv if self.vp.warp is not None else view.distort(uv)
        wx, wy = xf.image_to_widget(vc[:, 0], vc[:, 1])
        return np.stack([np.asarray(wx, np.float64), np.asarray(wy, np.float64)], 1)

    # ------------------------------------------------------------- grabber

    def _kind(self, e):
        m = e.modifiers()
        shift, ctrl = bool(m & Qt.ShiftModifier), bool(m & Qt.ControlModifier)
        if m & Qt.AltModifier:
            return None
        b = e.button()
        if shift and ctrl:
            return {Qt.LeftButton: "roll", Qt.RightButton: "focal"}.get(b)
        if shift:
            return {Qt.LeftButton: "rotate", Qt.RightButton: "pan", Qt.MiddleButton: "dolly"}.get(b)
        if b == Qt.LeftButton:
            return "survey"            # only on a point's diamond, see press()
        return None

    def press(self, e, ix, iy) -> bool:
        if not self.active():
            return False
        kind = self._kind(e)
        cam = self.camera()
        if kind is None or cam is None:
            return False
        f = self.frame()
        view = self.ctx.camera_view(cam, f)
        if view is None:
            return False
        d = {"kind": kind, "view": view, "frame": f, "uv0": self.ideal(view, ix, iy), "cmds": [],
             "group": self.target_group(), "x0": e.position().x()}
        if kind == "survey":
            hit = self._survey_hit(view, e.position().x(), e.position().y())
            if hit is None:
                return False               # Ctrl+click elsewhere: the point tool's
            g, pt = hit
            self.ctx.select_points([pt.id])
            d["group"] = None if g.kind == "camera" else g
            d["survey_group"], d["point"] = g, pt
            d["H0"] = LP.rest_to_camera(self.project, cam, f, g)
            d["targets"] = LP.drag_targets(self.project, cam, f, g, pt.id, d["uv0"], view)
        elif kind == "focal":
            d["focal0"] = LA.focal(self.project, cam, f)
        else:
            d["pivot"], d["pivot_pt"] = self.pivot(f)
            d["depth"] = LP.scene_depth(self.project, view, f)
        if self.target_object and d["group"] is None and kind != "survey":
            self.w.statusBar().showMessage("Move Object: no object point group; moving the camera", 4000)
        self.drag = d
        self.ctx.interacting = True        # heavy scans draw their lighter copy while dragging
        return True

    def move(self, e, ix, iy) -> None:
        d = self.drag
        if d is None:
            return
        self._undo_preview()           # commands are computed from the project as it was
        try:
            cmds = self._commands(d, self.ideal(d["view"], ix, iy), e.position().x())
        except Exception:
            log.exception("lineup drag failed")
            cmds = []
        self._show(cmds)
        d["cmds"] = cmds

    def release(self, e, ix, iy) -> None:
        d, self.drag = self.drag, None
        if d is None:
            return
        self.ctx.interacting = False
        self._undo_preview()
        cmds = list(d.get("cmds") or [])
        if d["kind"] == "survey" and cmds:
            cmds += self._key_dropped(d, ix, iy)
        if cmds:
            who = "object" if d.get("group") is not None else "camera"
            self.w.session.batch(f"Lineup {_LABELS[d['kind']].lower()} ({who})", cmds)
            if d["kind"] == "survey" and self.auto_match:      # Options > Auto Match Frame
                self.survey_lineup(False)
        else:
            self.w.session._notify()

    def _key_dropped(self, d, ix, iy) -> list:
        """2D key of the dragged point where it was dropped: always for a lineup
        point (its 2D position is where it was lined up), else only when it has
        no 2D position at the frame, so a real track is never moved."""
        from rexjaw.core.track import data as TD

        pt, cam, f = d["point"], self.camera(), d["frame"]
        t = pt.tracks.get(cam.id)
        if pt.survey != "lineup" and t is not None and t.at(f) is not None:
            return []
        xy = self.vp.view_to_plate(np.array([[ix, iy]], np.float64))[0]
        if not np.all(np.isfinite(xy)):
            return []
        return TD.set_key_cmds(self.project, pt, cam.id, f, (float(xy[0]), float(xy[1])), "Lineup point")

    def cancel(self) -> None:
        self.drag = None
        self.ctx.interacting = False
        self._undo_preview()
        self.w.session._notify()

    # ----------------------------------------------------------- commands

    def _pose_commands(self, d, new_C):
        cam, f = self.camera(), d["frame"]
        g = d.get("group")
        if g is not None:
            return LP.object_commands(self.project, g, cam, f, new_C, self.whole_shot)
        return LP.camera_commands(cam, f, new_C, self.whole_shot)

    def _locked(self, group) -> bool:
        return self.respect_locks and LP.has_locks(self.project, self.camera(), self.frame(), group)

    def _filter(self, cmds):
        return LP.respect_locks(self.project, cmds) if self.respect_locks else cmds

    def _place(self, group, f, pose):
        """Commands giving the camera (camera group) or the object group a pose."""
        cam = self.camera()
        if group is None or group.kind == "camera":
            return LP.camera_commands(cam, f, pose, self.whole_shot)
        return LP.object_pose_commands(self.project, group, f, pose, self.whole_shot)

    def _commands(self, d, uv1, x1):
        return self._filter(self._raw_commands(d, uv1, x1))

    def _raw_commands(self, d, uv1, x1):
        cam, f, view = self.camera(), d["frame"], d["view"]
        kind = d["kind"]
        if kind == "focal":
            if self.respect_locks and LP.focal_locked(self.project, cam, f):
                self.w.statusBar().showMessage("Focal length is locked (Respect Locks is on)", 3000)
                return []
            return LA.focal_commands(self.project, cam, f, d["focal0"] * float(np.exp((x1 - d["x0"]) * 0.003)))
        if kind == "survey":
            cons = [LP.Constraint(c.point_id, c.local, uv1 if c.point_id == d["point"].id else c.uv, c.from_track)
                    for c in d["targets"]]
            g = d["survey_group"]
            if self._locked(g):
                res = LP.solve_pose_locked(self.project, cam, f, g, cons)
                return [] if res is None else self._place(g, f, res[0])
            H, _s, _rms = LP.solve_pose(view, d["H0"], cons)
            if g.kind == "camera":
                return LP.camera_commands(cam, f, T.invert(H), self.whole_shot)
            C = T.camera_to_world(cam, float(f))
            return LP.object_pose_commands(self.project, g, f, C @ H, self.whole_shot)
        new_C = LP.gesture_pose(view, kind, d["uv0"], uv1, pivot=d.get("pivot"), depth=d.get("depth", 100.0))
        g = d.get("group")
        target = g if g is not None else next((x for x in self.project.groups if x.kind == "camera"), None)
        if self.respect_survey and target is not None:
            held = LP.held_gesture(self.project, cam, f, g, new_C, view, d.get("depth", 100.0),
                                   locks=self._locked(target if g is not None else None))
            if held is not None:
                pose, rms, n = held
                d["held"] = (n, rms)
                return self._place(g, f, pose)
        if target is not None and self._locked(target if g is not None else None):
            # locked channels: the free ones move so the plate looks as close as they can to the gesture
            cons = LP.virtual_constraints(self.project, cam, f, g, new_C, view, d.get("depth", 100.0))
            res = LP.solve_pose_locked(self.project, cam, f, target, cons)
            return [] if res is None else self._place(g, f, res[0])
        if g is None and kind in ("pan", "dolly"):
            cmds = self._translate_consistent(cam, f, new_C)
            if cmds is not None:
                return cmds
        return self._pose_commands(d, new_C)

    def _translate_consistent(self, cam, f, new_C):
        """Options > Translate Camera (Lineup window): keep the tracked points on
        their tracks after moving the camera."""
        win = getattr(self.w, "lineup_window", None)
        mode = str(getattr(getattr(win, "o", None), "translate", "keep"))
        res = LA.translate_consistent(self.project, cam, f, new_C, mode)
        if res is None:
            return None
        pose, s = res
        cmds = LP.camera_commands(cam, f, pose, self.whole_shot)
        if mode == "focal" and abs(s - 1.0) > 1e-9:
            cmds += LA.focal_commands(self.project, cam, f, LA.focal(self.project, cam, f) * s, self.whole_shot)
        return cmds

    # ------------------------------------------------------------ preview

    def _undo_preview(self) -> None:
        p = self.project
        for c in reversed(self._preview):
            try:
                c.undo(p)
            except Exception:
                log.exception("lineup preview undo failed")
        self._preview = []

    def _show(self, cmds) -> None:
        p = self.project
        self._undo_preview()
        for c in cmds:
            c.do(p)
        self._preview = list(cmds)
        self._preview_changed()

    def _preview_changed(self) -> None:
        """While dragging, only the views follow: the plate, the 3D panes and the
        lens / rolling-shutter warps. Browsers, editors and the rest hear about it
        once, when the drag is released (one undo step), as in 3DE. Telling every
        panel on each mouse move made the drag crawl with a lidar scan loaded."""
        self.ctx.changed.emit()
        for name in ("lens_view", "rs_view"):
            v = getattr(self.w, name, None)
            if v is not None:
                try:
                    v.update()
                except Exception:
                    log.exception("lineup preview: %s update failed", name)
        self.vp.update()

    # ------------------------------------------------------------ survey

    def _survey_rows(self, view, xf):
        """(group, point, widget xy of the survey position, widget xy of its track or None)."""
        cam = view.camera
        out = []
        groups = [g for g in self.project.groups if g.kind in ("camera", "object")]
        for g in groups:
            pts = LP.surveyed(g)
            if not pts:
                continue
            G = T.group_to_world(self.project, g, float(view.frame))
            X = xform.apply(G, np.array([p.survey_pos for p in pts], np.float64))
            uv, front = view.project_ideal(X)
            W = self.ideal_to_widget(view, uv, xf)
            for pt, w, ok in zip(pts, W, front):
                if not ok or not np.all(np.isfinite(w)):
                    continue
                t = pt.tracks.get(cam.id)
                xy = t.at(int(round(view.frame))) if t is not None else None
                tw = None
                if xy is not None:
                    v = self.vp.plate_to_view(np.array([xy], np.float64))[0]
                    tw = np.array(xf.image_to_widget(float(v[0]), float(v[1])), np.float64)
                out.append((g, pt, w, tw))
        return out

    def _survey_hit(self, view, wx, wy, radius: float = 10.0):
        best, bd = None, radius
        for g, pt, w, _tw in self._survey_rows(view, self.vp.xf):
            dd = float(np.hypot(w[0] - wx, w[1] - wy))
            if dd <= bd:
                best, bd = (g, pt), dd
        return best

    def match_commands(self, f: int, focal: bool = False, whole_shot: bool | None = None):
        """(commands, group, focal scale, rms px, points) lining the camera (or
        object) up with the surveyed points at frame f (3DE's Match Frame), or
        None when no surveyed point has a 2D position there."""
        cam = self.camera()
        g = self.survey_group()
        if cam is None or g is None:
            return None
        whole = self.whole_shot if whole_shot is None else whole_shot
        if self._locked(g):
            view = xform.camera_view(self.project, cam, f)
            cons = LP.survey_constraints(self.project, cam, f, g, view, self.survey_kinds)
            r = LP.solve_pose_locked(self.project, cam, f, g, cons, focal=focal)
            res = None if r is None else (r[0], r[1], r[2], len(cons))
        else:
            res = LP.survey_lineup(self.project, cam, f, g, focal=focal, kinds=self.survey_kinds)
        if res is None:
            return None
        pose, s, rms, n = res
        if g.kind == "camera":
            cmds = LP.camera_commands(cam, f, pose, whole)
        else:
            cmds = LP.object_pose_commands(self.project, g, f, pose, whole)
        if focal and abs(s - 1.0) > 1e-9:
            cmds += LA.focal_commands(self.project, cam, f, LA.focal(self.project, cam, f) * s)
        return self._filter(cmds), g, s, rms, n

    def survey_lineup(self, focal: bool = False) -> None:
        f = self.frame()
        r = self.match_commands(f, focal)
        sb = self.w.statusBar()
        if r is None:
            sb.showMessage("Survey Lineup: no surveyed point has a 2D position at this frame "
                           "(set Survey to exact, approximate or lineup on tracked points, "
                           "or drag a lineup point onto the plate)", 6000)
            return
        cmds, g, s, rms, n = r
        if not cmds:
            sb.showMessage("Survey Lineup: every channel it would change is locked", 6000)
            return
        self.w.session.batch("Survey lineup" + (" + focal" if focal else ""), cmds)
        mode = "turned" if n < 3 else "placed"
        sb.showMessage(f"Survey Lineup: {g.name} {mode} from {n} surveyed point(s), "
                       f"{rms:.2f} px rms" + (f", focal x{s:.4f}" if focal and n >= 4 else ""), 8000)

    # -------------------------------------------------------------- poses

    def _pose_node(self):
        g = self.target_group()
        return (g, "object") if g is not None else (self.camera(), "camera")

    def store_pose(self) -> None:
        node, kind = self._pose_node()
        if node is None:
            return
        f = self.frame()
        M = T.camera_to_world(node, f) if kind == "camera" else T.group_to_world(self.project, node, f)
        self.poses[node.id] = M
        self.pose_frames.setdefault(node.id, set()).add(f)
        if getattr(self.w, "playback_bar", None) is not None:
            self.w.playback_bar.strip.reload()
        self.w.statusBar().showMessage(f"Stored the {kind} pose of {node.name} (frame {f})", 4000)

    def recall_pose(self) -> None:
        node, kind = self._pose_node()
        if node is None or node.id not in self.poses:
            self.w.statusBar().showMessage("Recall Pose: no pose stored for this camera / object", 4000)
            return
        f, M = self.frame(), self.poses[node.id]
        if kind == "camera":
            cmds = LP.camera_commands(node, f, M, self.whole_shot)
        else:
            cmds = LP.object_pose_commands(self.project, node, f, M, self.whole_shot)
        cmds = self._filter(cmds)
        if cmds:
            self.w.session.batch(f"Recall {kind} pose", cmds)

    # ------------------------------------------------------------ overlay

    def draw(self, p, xf, frame) -> None:
        if not self.active():
            return
        cam = self.camera()
        if cam is None:
            return
        view = self.ctx.camera_view(cam, frame)
        if view is None:
            return
        p.save()
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        for _g, pt, w, tw in self._survey_rows(view, xf):
            if tw is not None:
                p.setPen(QPen(QColor(255, 120, 60), 1.0, Qt.DashLine))
                p.drawLine(QPointF(*w), QPointF(*tw))
            p.setPen(QPen(_LINEUP if pt.survey == "lineup" else _SURVEY, 1.4))
            p.setBrush(Qt.NoBrush)
            r = 6.0
            p.drawPolygon(QPolygonF([QPointF(w[0], w[1] - r), QPointF(w[0] + r, w[1]),
                                     QPointF(w[0], w[1] + r), QPointF(w[0] - r, w[1])]))
        X, pt = self.pivot(frame)
        if X is not None:
            uv, front = view.project_ideal(X.reshape(1, 3))
            if front[0]:
                w = self.ideal_to_widget(view, uv, xf)[0]
                if np.all(np.isfinite(w)):
                    p.setPen(QPen(QColor(90, 200, 255), 1.6))
                    p.drawEllipse(QPointF(*w), 9.0, 9.0)
                    p.drawLine(QPointF(w[0] - 13, w[1]), QPointF(w[0] - 6, w[1]))
                    p.drawLine(QPointF(w[0] + 6, w[1]), QPointF(w[0] + 13, w[1]))
        if not self.ctx.settings.lineup_hints:
            p.restore()
            return
        p.setPen(QColor(200, 204, 210, 170))
        fm = p.fontMetrics()
        y = xf.wh - 34
        if self.drag is not None:
            d = self.drag
            who = "object " + d["group"].name if d.get("group") is not None else "camera"
            extra = "" if d["kind"] in ("focal", "survey") else ("  ·  whole shot" if self.whole_shot else "  ·  this frame")
            piv = d.get("pivot_pt")
            text = f"{_LABELS[d['kind']]}: {who}{extra}" + (f"  ·  pivot {piv.name}" if piv is not None else "")
            if d.get("held"):
                n, rms = d["held"]
                text += f"  ·  held by {n} surveyed point{'s' if n != 1 else ''} ({rms:.2f} px)"
            p.setPen(QColor(255, 255, 255))
        else:
            text = _HINT
        p.drawText(QRectF(8, y - fm.height(), xf.ww - 16, fm.height() + 2), Qt.AlignLeft, text)
        p.restore()


def install(window):
    nav = LineupNav(window)
    window.lineup_nav = nav
    window.viewport.grabbers.append(nav)
    window.viewport.overlays.append(nav.draw)
    reg = window.reg

    def toggle(attr, act):
        setattr(nav, attr, act.isChecked())
        window.viewport.update()

    a_obj = reg.add("lineup.target_object", "Move Object",
                    lambda: toggle("target_object", a_obj),
                    "Lineup drags move the object point group (of the selected points) instead of the camera")
    a_obj.setCheckable(True)
    a_whole = reg.add("lineup.whole_shot", "Whole Shot", lambda: toggle("whole_shot", a_whole),
                      "Lineup moves the whole camera / object path rigidly; off: key only this frame")
    a_whole.setCheckable(True)
    a_whole.setChecked(True)
    a_piv = reg.add("lineup.pivot", "Pivot On Selection", lambda: toggle("pivot_on", a_piv),
                    "Rotate, dolly and roll around the selected point, which stays put on the plate")
    a_piv.setCheckable(True)
    a_piv.setChecked(True)
    a_lock = reg.add("lineup.respect_locks", "Respect Locks", lambda: toggle("respect_locks", a_lock),
                     "Lineup moves leave locked channels and locked frames alone (as Calc does); "
                     "the free channels move to match the plate as closely as they can")
    a_lock.setCheckable(True)
    a_lock.setChecked(True)
    a_surv = reg.add("lineup.respect_survey", "Respect Survey", lambda: toggle("respect_survey", a_surv),
                     "Shift drags keep the surveyed points (e.g. projected on a 3D model) on their 2D tracks: "
                     "the camera / object moves only as far as they leave it free")
    a_surv.setCheckable(True)
    a_surv.setChecked(True)
    a_sv = reg.add("lineup.from_survey", "Survey Lineup", lambda: nav.survey_lineup(False),
                   "Line the camera (or object) up from the surveyed points tracked at this frame")
    a_svf = reg.add("lineup.from_survey_focal", "Survey + Focal", lambda: nav.survey_lineup(True),
                    "Survey Lineup that also solves the focal length (4+ surveyed points)")
    a_st = reg.add("lineup.store_pose", "Store Pose", nav.store_pose, "Remember the camera / object pose at this frame")
    a_rc = reg.add("lineup.recall_pose", "Recall Pose", nav.recall_pose, "Go back to the stored pose")
    m = window.scene_menu.addMenu("Lineup")
    for a in (a_obj, a_whole, a_piv, a_lock, a_surv):
        m.addAction(a)
    m.addSeparator()
    for a in (a_sv, a_svf):
        m.addAction(a)
    m.addSeparator()
    for a in (a_st, a_rc):
        m.addAction(a)
    return nav
