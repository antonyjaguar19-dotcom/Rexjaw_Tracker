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
            if i < len(t.frames) and t.frames[i] == frame:
                rows.append((pt, tuple(t.xy[i]), bool(t.valid[i]), bool(t.keyed[i])))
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
            if not valid or pt.id in obsolete:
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

    # ---------------------------------------------------------- pieces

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
        col = QColor(90, 200, 250) if sel else QColor(90, 200, 250, 110)
        p.setBrush(Qt.NoBrush)
        draw = _spline_box if getattr(s, "spline_boxes", False) else (lambda pp, c: pp.drawPolygon(_poly(c)))
        p.setPen(QPen(col, 1.0))
        draw(p, self.to_widget(box_corners(*xy, pw, ph, ang)))
        p.setPen(QPen(col, 1.0, Qt.DashLine))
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
