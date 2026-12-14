"""2D viewport overlay for tracking: markers, names, boxes, trails, readouts, masks.

Every plate position goes through viewport.plate_to_view, so markers line up
on the plain and on the undistorted plate.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPen, QPolygonF

from rexjaw.core.scene import point_color
from rexjaw.core.track import data as D
from rexjaw.core.track import weights as Wt
from rexjaw.core.track import masks as Mk
from rexjaw.core.track.matcher import box_corners, box_matrix
from rexjaw.ui.extensions.track_tools import _Geo


def _poly(w: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in w])


def splined_at(t, frame: int):
    """Where 3DE shows a point on a frame its track has no entry for: between
    two entries, on the line between them; after the last one, held there.
    Only for tracks made of hand keys alone (a tracked or ended track shows
    nothing outside its frames)."""
    if t is None or not len(t.frames) or not bool(np.all(t.keyed)) or frame < int(t.frames[0]):
        return None
    i = int(np.searchsorted(t.frames, frame))
    if i >= len(t.frames):
        return tuple(float(v) for v in t.xy[-1])
    a, b = int(t.frames[i - 1]), int(t.frames[i])
    u = (frame - a) / max(1, b - a)
    return tuple(float(v) for v in (1 - u) * t.xy[i - 1] + u * t.xy[i])


def held_at(t, frame: int):
    """Where the selected point's boxes wait on a frame its curve has no valid
    position for (past the frame a run lost it, or in a gap): its last valid
    position before the frame, else its first one after. The artist grabs it
    there to enlarge the search area and track on, or to put it down on the
    feature again, as in 3DE. None when the curve has no valid position."""
    if t is None or not len(t.frames):
        return None
    ok = np.nonzero(np.asarray(t.valid, bool))[0]
    if not len(ok):
        return None
    f = np.asarray(t.frames)[ok]
    i = int(np.searchsorted(f, frame, side="right")) - 1
    j = ok[i] if i >= 0 else ok[0]
    return float(t.xy[j, 0]), float(t.xy[j, 1])


class TrackOverlay(_Geo):
    def __init__(self, ctl):
        super().__init__(ctl)
        self.font = QFont()
        self.font.setPointSize(8)

    def draw(self, p, xf, frame) -> None:
        ctl = self.ctl
        vp = self.vp
        if vp.tool is None:   # the point tool is the viewport's default tool
            vp.tool = ctl.point_tool
        cam = ctl.camera()
        if cam is None:
            return
        cam_id, proj = cam.id, ctl.project
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        p.setFont(self.font)
        self._masks(p, cam_id, frame)
        if ctl.point_tool.band is not None:
            x0, y0, x1, y1 = ctl.point_tool.band
            p.setPen(QPen(QColor(235, 235, 228), 1, Qt.DashLine))
            p.setBrush(QColor(235, 235, 228, 30))
            p.drawRect(QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized())
            p.setBrush(Qt.NoBrush)
        ctx3 = getattr(ctl.window, "view3d", None)
        if ctx3 is not None and not ctx3.settings.show_tracks:
            return
        selected = {pt.id for pt in ctl.selected_points()}
        tool = ctl.point_tool
        pv = tool.preview
        mt = getattr(ctl, "mt", None)
        o = (mt.opts or mt.o) if mt is not None else None
        if o is not None and not getattr(o, "show_2d", True):     # Lineup: View > Show 2D Points At All
            return
        group = ctl.target_group() if o is not None and o.show_points == "current" else None
        rows = []   # (point, xy, valid, keyed)
        splined: set[str] = set()
        held: set[str] = set()      # the selected point, waiting where its curve stopped
        cur = ctl.current_point() if len(selected) == 1 else None
        for pt in proj.points():
            if D.is_hidden(proj, pt.id):
                continue
            if o is not None and ((o.show_points == "selected" and pt.id not in selected)
                                  or (group is not None and proj.group_of(pt.id) is not group)):
                continue
            live = ctl.live.get(pt.id) if ctl.live_frame == frame else None
            if pv is not None and pv["id"] == pt.id:
                rows.append((pt, pv["xy"], True, True))
                continue
            if live is not None:
                rows.append((pt, live[0], True, False))
                continue
            t = pt.tracks.get(cam_id)
            if t is None or len(t.frames) == 0:
                continue
            i = int(np.searchsorted(t.frames, frame))
            here = i < len(t.frames) and t.frames[i] == frame
            if here and (t.valid[i] or cur is None or pt.id != cur.id):
                rows.append((pt, tuple(t.xy[i]), bool(t.valid[i]), bool(t.keyed[i])))
            else:
                off = D.is_switched_off(proj, pt.id, cam_id, t, frame)     # after its endframe
                xy = None if here or off else splined_at(t, frame)
                if xy is not None:              # 3DE: between / after hand keys the point is splined
                    splined.add(pt.id)
                    rows.append((pt, xy, True, False))
                elif cur is not None and pt.id == cur.id:
                    # an invalid frame keeps where the run expected the point
                    xy = tuple(float(v) for v in t.xy[i]) if here else held_at(t, frame)
                    if xy is not None:
                        held.add(pt.id)
                        rows.append((pt, xy, True, False))
        if not rows:
            return
        size = (cam.width, cam.height) if cam.width and cam.height else None
        if o is not None and not o.invalid_points:      # View > Show Invalid Points
            rows = [r for r in rows if r[2]]
            if not rows:
                return
        obsolete = {}
        if mt is not None:
            from rexjaw.ui.extensions.track_window import obsolete_frames

            obsolete = {r[0].id for r in rows if frame in obsolete_frames(proj, r[0].id, cam_id)}
        boxes = o.tracking_boxes if o is not None else True
        live = ctl.live if ctl.live_frame == frame else {}
        W = self.to_widget([r[1] for r in rows])
        for (pt, xy, valid, keyed), (wx, wy) in zip(rows, W):
            sel = pt.id in selected
            col = QColor(point_color(pt))
            if not valid:
                col = QColor(140, 140, 140)
            wgt = Wt.frame_weight(pt, cam_id, frame, size) if valid else 1.0
            if valid and wgt < 1.0:
                # low weight on this frame: the marker fades (weight 0: barely visible)
                col.setAlphaF(0.2 + 0.8 * max(wgt, 0.0))
            if ctl.show_trails and (sel or ctl.show_all_boxes):
                self._trail(p, pt, cam_id, frame, col)
            if (sel and boxes) or ctl.show_all_boxes or (o is not None and o.visualize_tracking and pt.id in live):
                self._boxes(p, pt, xy, sel)
            if pt.id in obsolete:              # Set Curve > Obsolete: waiting to be tracked again
                col = col.darker(160)
            pen = QPen(col, (2.0 if sel else 1.2) * (0.6 if valid and wgt < 0.5 else 1.0))
            if not valid or pt.id in obsolete or pt.id in held:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            r = 5.0 if sel else 4.0
            if keyed:
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(wx - r, wy - r, 2 * r, 2 * r))
            p.drawLine(QPointF(wx - r - 2, wy), QPointF(wx - 1.5, wy))
            p.drawLine(QPointF(wx + 1.5, wy), QPointF(wx + r + 2, wy))
            p.drawLine(QPointF(wx, wy - r - 2), QPointF(wx, wy - 1.5))
            p.drawLine(QPointF(wx, wy + 1.5), QPointF(wx, wy + r + 2))
            label = self._label(pt, cam_id, frame, sel)
            if label:
                p.setPen(col if sel else col.darker(115))
                p.drawText(QPointF(wx + r + 4, wy - r - 2), label)
            if sel and mt is not None:
                self._status(p, pt, cam_id, frame, wx, wy, col, pt.id in splined, pt.id in held)

    # ---------------------------------------------------------- pieces

    def _status(self, p, pt, cam_id, frame, wx, wy, col, splined, held=False) -> None:
        """3DE: under the selected point, in its colour and in italics, its name
        in quotes and, on the next line, what the frame is for the point."""
        t = pt.tracks.get(cam_id)
        state = "(Splined)" if splined else ""
        if not state and t is not None and len(t.frames):
            i = int(np.searchsorted(t.frames, frame))
            if i < len(t.frames) and t.frames[i] == frame:
                if not t.valid[i]:
                    state = "(Invalid)"
                elif t.keyed[i]:
                    state = "(Startframe)" if i == 0 else "(Keyframe)"
                else:
                    state = "(Tracked)"
        ends = D.endframes(self.ctl.project, pt.id, cam_id)
        if frame in ends:
            state = "(Endframe)"
        elif t is not None and D.is_switched_off(self.ctl.project, pt.id, cam_id, t, frame):
            state = "(Switched Off)"
        if held and not state:
            state = "(Not Tracked)"
        f = QFont(self.font)
        f.setItalic(True)
        p.save()
        p.setFont(f)
        p.setPen(col)
        fm = p.fontMetrics()
        s = D.settings_for(self.ctl.project, pt.id)
        below = self.to_widget([(0.0, 0.0), (0.0, s.search_h / 2.0)])
        dy = abs(float(below[1][1] - below[0][1])) + fm.height() + 4
        for k, text in enumerate((f'"{pt.name}"', state)):
            if text:
                p.drawText(QPointF(wx - fm.horizontalAdvance(text) / 2, wy + dy + k * fm.height()), text)
        p.restore()

    def _label(self, pt, cam_id, frame, sel) -> str:
        mt = getattr(self.ctl, "mt", None)
        if mt is not None:
            return self._infos(mt.opts or mt.o, pt, cam_id, frame, sel)
        if not (self.ctl.show_names or sel):
            return ""
        parts = [pt.name]
        err = pt.errors.get(cam_id)
        if err is not None and len(err):
            i = int(np.searchsorted(err.frames, frame))
            if i < len(err.frames) and err.frames[i] == frame:
                parts.append(f"{err.values[i]:.2f}px")
        if sel:
            w = Wt.frame_weight(pt, cam_id, frame, (self.ctl.camera().width, self.ctl.camera().height))
            if abs(w - 1.0) > 1e-9:
                parts.append(f"w {w:.2f}")
            q = pt.curves.get(D.quality_channel(cam_id))
            if q is not None and len(q):
                i = int(np.searchsorted(q.frames, frame))
                if i < len(q.frames) and q.frames[i] == frame:
                    parts.append(f"q {q.values[i]:.3f}")
        return "  ".join(parts)

    def _infos(self, o, pt, cam_id, frame, sel) -> str:
        """3DE's point infos: Show Point Infos says for which points,
        Configure Point Infos which pieces."""
        mode = "all" if self.ctl.show_names else o.infos
        if mode == "none" or (mode == "selected" and not sel):
            return ""
        parts = []
        if o.info_names:
            parts.append(pt.name)
        if o.info_deviation:
            err = pt.errors.get(cam_id)
            if err is not None and len(err):
                i = int(np.searchsorted(err.frames, frame))
                if i < len(err.frames) and err.frames[i] == frame:
                    parts.append(f"{err.values[i]:.2f}px")
        if o.info_keyframe:
            t = pt.tracks.get(cam_id)
            i = int(np.searchsorted(t.frames, frame)) if t is not None else 0
            if t is not None and i < len(t.frames) and t.frames[i] == frame:
                from rexjaw.ui.extensions.track_window import obsolete_frames

                parts.append("keyframe" if t.keyed[i] else "invalid" if not t.valid[i] else
                             "obsolete" if frame in obsolete_frames(self.ctl.project, pt.id, cam_id) else "tracked")
        if o.info_survey:
            parts.append(f"survey: {pt.survey}")
        if o.info_weight:
            cam = self.ctl.camera()
            w = Wt.frame_weight(pt, cam_id, frame, (cam.width, cam.height) if cam is not None else None)
            parts.append(f"w {w:.2f}")
        return "  ".join(parts)

    def _boxes(self, p, pt, xy, sel) -> None:
        pv = self.ctl.point_tool.preview
        s = D.settings_for(self.ctl.project, pt.id)
        pw, ph, sw, sh, ang = s.pattern_w, s.pattern_h, s.search_w, s.search_h, s.angle
        if pv is not None and pv["id"] == pt.id:
            (pw, ph), (sw, sh), ang = pv["pattern"], pv["search"], pv["angle"]
        col = QColor(point_color(pt))             # 3DE: the boxes in the point's colour
        if not sel:
            col.setAlpha(110)
        p.setBrush(Qt.NoBrush)
        draw = _spline_box if getattr(s, "spline_boxes", False) else (lambda pp, c: pp.drawPolygon(_poly(c)))
        p.setPen(QPen(col, 1.0))
        draw(p, self.to_widget(box_corners(*xy, pw, ph, ang)))
        p.setPen(QPen(col, 1.0, Qt.DotLine))      # 3DE: the search box dotted
        draw(p, self.to_widget(box_corners(*xy, sw, sh, ang)))
        if sel:
            top = np.array(xy) + box_matrix(ang) @ [0.0, -ph / 2]
            knob = np.array(xy) + box_matrix(ang) @ [0.0, -(ph / 2 + max(4.0, ph * 0.35))]
            a, b = self.to_widget([top, knob])
            p.setPen(QPen(col, 1.0))
            p.drawLine(QPointF(*a), QPointF(*b))
            p.setBrush(QBrush(col))
            p.drawEllipse(QPointF(*b), 3.0, 3.0)
            p.setBrush(Qt.NoBrush)
            for c in self.to_widget(np.vstack([box_corners(*xy, pw, ph, ang), box_corners(*xy, sw, sh, ang)])):
                p.drawRect(QRectF(c[0] - 2.5, c[1] - 2.5, 5, 5))
            self._handle_glyphs(p, col, self.to_widget(box_corners(*xy, sw, sh, ang)))

    @staticmethod
    def _handle_glyphs(p, col, corners) -> None:
        """3DE's handle marks: a curved double arrow at the search box's top-right
        corner (turn / size) and a four-way arrow cross below-left of it (move)."""
        c = np.asarray(corners, float)
        tr = c[np.argmax(c[:, 0] - c[:, 1])]          # top right on screen
        bl = c[np.argmax(c[:, 1] - c[:, 0])]          # bottom left on screen
        p.setPen(QPen(col, 1.2))
        p.setBrush(Qt.NoBrush)
        r = 9.0
        cx, cy = tr[0] + 4.0, tr[1] - 4.0
        p.drawArc(QRectF(cx - r, cy - r, 2 * r, 2 * r), -30 * 16, 150 * 16)
        for deg in (-30.0, 120.0):                    # arrow heads at both ends of the arc
            t = np.radians(deg)
            e = np.array([cx + r * np.cos(t), cy - r * np.sin(t)])
            tang = np.array([-np.sin(t), -np.cos(t)]) * (1 if deg > 0 else -1)
            nrm = np.array([np.cos(t), -np.sin(t)])
            for side in (1, -1):
                q = e + 4.0 * tang + side * 3.0 * nrm
                p.drawLine(QPointF(*e), QPointF(*q))
        mx, my, a = bl[0] - 10.0, bl[1] + 10.0, 6.0
        p.drawLine(QPointF(mx - a, my), QPointF(mx + a, my))
        p.drawLine(QPointF(mx, my - a), QPointF(mx, my + a))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tip = QPointF(mx + dx * a, my + dy * a)
            for side in (1, -1):
                p.drawLine(tip, QPointF(mx + dx * (a - 2.5) + side * 2.5 * dy, my + dy * (a - 2.5) + side * 2.5 * dx))

    def _trail(self, p, pt, cam_id, frame, col) -> None:
        t = pt.tracks.get(cam_id)
        if t is None:
            return
        n = self.ctl.trail_frames
        m = (np.abs(t.frames - frame) <= n) & t.valid
        if m.sum() < 2:
            return
        f = t.frames[m]
        w = self.to_widget(t.xy[m])
        # draw segments only between consecutive frames
        for k in range(len(f) - 1):
            if f[k + 1] != f[k] + 1:
                continue
            a = 1.0 - min(abs(f[k] - frame), n) / (n + 1)
            c = QColor(col)
            c.setAlphaF(0.25 + 0.6 * a)
            p.setPen(QPen(c, 1.0))
            p.drawLine(QPointF(*w[k]), QPointF(*w[k + 1]))

    def _masks(self, p, cam_id, frame) -> None:
        ctl = self.ctl
        tool = ctl.mask_tool
        editing = self.vp.tool is tool
        at = getattr(getattr(ctl.window, "autotracking_window", None), "o", None)
        in_at = getattr(ctl.window, "environment", "") == "Autotracking"
        show_auto = in_at and (at is None or at.show_mask)
        for mid, m in Mk.masks_for(ctl.project, cam_id).items():
            auto = bool(m.get("auto"))
            if (auto and not show_auto) or (not m.get("vis_keys") and not m.get("visible", True)):
                continue
            poly = Mk.mask_polygon(m, frame)
            if tool.edit is not None and tool.edit[0] == mid:
                poly = tool.edit[1]
            if poly is None or len(poly) < 3:
                continue
            active = Mk.mask_shape(m, frame) is not None
            sel = mid in tool.selected
            w = self.to_widget(Mk.outline(m, poly))
            rgb = (90, 170, 235) if auto else (235, 90, 70)
            p.setBrush(QBrush(QColor(*rgb, 60 if active else 20)))
            p.setPen(QPen(QColor(*rgb, 230 if sel else (200 if active else 90)), 2.0 if sel else 1.0,
                          Qt.SolidLine if active else Qt.DotLine))
            p.drawPolygon(_poly(w))
            if editing and auto == tool.auto:
                cv = self.to_widget(poly)
                lin = list(m.get("linear", [])) + [False] * len(cv)
                for k, c in enumerate(cv):
                    if (mid, k) in tool.cv_sel:
                        p.setBrush(QBrush(QColor(255, 255, 255)))
                    else:
                        p.setBrush(Qt.NoBrush)
                    if m.get("spline") and not lin[k]:
                        p.drawEllipse(QPointF(*c), 3.0, 3.0)
                    else:
                        p.drawRect(QRectF(c[0] - 2.5, c[1] - 2.5, 5, 5))
                p.drawText(QPointF(*cv[0]) + QPointF(4, -4), m.get("name", "Mask"))
        p.setBrush(Qt.NoBrush)
        pend = tool.pending
        if editing and (pend or tool.preview_poly is not None):
            pts = tool.preview_poly if tool.preview_poly is not None else np.array(pend)
            w = self.to_widget(pts)
            p.setPen(QPen(QColor(255, 140, 110), 1.0, Qt.DashLine))
            p.drawPolyline(_poly(w))
            for c in w:
                p.drawRect(QRectF(c[0] - 2, c[1] - 2, 4, 4))


def _spline_box(p, corners) -> None:
    """Spline Tracking Boxes: the box drawn as a closed spline through its edge
    midpoints, the corners as control points (a rounded box)."""
    from PySide6.QtGui import QPainterPath

    c = np.asarray(corners, float)
    mid = (c + np.roll(c, -1, axis=0)) / 2.0
    path = QPainterPath(QPointF(*mid[-1]))
    for k in range(len(c)):
        path.quadTo(QPointF(*c[k]), QPointF(*mid[k]))
    path.closeSubpath()
    p.drawPath(path)
