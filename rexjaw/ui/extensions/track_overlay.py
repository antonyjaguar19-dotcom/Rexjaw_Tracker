"""2D viewport overlay for tracking: markers, names, boxes, trails, readouts, masks.

Every plate position goes through viewport.plate_to_view, so markers line up
on the plain and on the undistorted plate.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPen, QPolygonF

from rexjaw.core.track import data as D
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
        selected = {pt.id for pt in ctl.selected_points()}
        tool = ctl.point_tool
        pv = tool.preview
        rows = []   # (point, xy, valid, keyed)
        for pt in proj.points():
            if D.is_hidden(proj, pt.id):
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
        W = self.to_widget([r[1] for r in rows])
        for (pt, xy, valid, keyed), (wx, wy) in zip(rows, W):
            sel = pt.id in selected
            col = QColor(pt.color)
            if not valid:
                col = QColor(140, 140, 140)
            if ctl.show_trails and (sel or ctl.show_all_boxes):
                self._trail(p, pt, cam_id, frame, col)
            if sel or ctl.show_all_boxes:
                self._boxes(p, pt, xy, sel)
            pen = QPen(col, 2.0 if sel else 1.2)
            if not valid:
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
        parts = [pt.name] if self.ctl.show_names or sel else []
        err = pt.errors.get(cam_id)
        if err is not None and len(err):
            i = int(np.searchsorted(err.frames, frame))
            if i < len(err.frames) and err.frames[i] == frame:
                parts.append(f"{err.values[i]:.2f}px")
        if sel:
            q = pt.curves.get(D.quality_channel(cam_id))
            if q is not None and len(q):
                i = int(np.searchsorted(q.frames, frame))
                if i < len(q.frames) and q.frames[i] == frame:
                    parts.append(f"q {q.values[i]:.3f}")
        return "  ".join(parts)

    def _boxes(self, p, pt, xy, sel) -> None:
        pv = self.ctl.point_tool.preview
        s = D.settings_for(self.ctl.project, pt.id)
        pw, ph, sw, sh, ang = s.pattern_w, s.pattern_h, s.search_w, s.search_h, s.angle
        if pv is not None and pv["id"] == pt.id:
            (pw, ph), (sw, sh), ang = pv["pattern"], pv["search"], pv["angle"]
        col = QColor(90, 200, 250) if sel else QColor(90, 200, 250, 110)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(col, 1.0))
        p.drawPolygon(_poly(self.to_widget(box_corners(*xy, pw, ph, ang))))
        p.setPen(QPen(col, 1.0, Qt.DashLine))
        p.drawPolygon(_poly(self.to_widget(box_corners(*xy, sw, sh, ang))))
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
        for mid, m in Mk.masks_for(ctl.project, cam_id).items():
            poly = Mk.mask_polygon(m, frame)
            if tool.edit is not None and tool.edit[0] == mid:
                poly = tool.edit[1]
            if poly is None or len(poly) < 3:
                continue
            active = Mk.mask_shape(m, frame) is not None
            w = self.to_widget(poly)
            fill = QColor(235, 90, 70, 60 if active else 20)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(QColor(235, 90, 70, 200 if active else 90), 1.0, Qt.SolidLine if active else Qt.DotLine))
            p.drawPolygon(_poly(w))
            if editing:
                for c in w:
                    p.drawRect(QRectF(c[0] - 2.5, c[1] - 2.5, 5, 5))
                p.drawText(QPointF(*w[0]) + QPointF(4, -4), m.get("name", "Mask"))
        p.setBrush(Qt.NoBrush)
        pend = tool.pending
        if editing and (pend or tool.preview_poly is not None):
            pts = tool.preview_poly if tool.preview_poly is not None else np.array(pend)
            w = self.to_widget(pts)
            p.setPen(QPen(QColor(255, 140, 110), 1.0, Qt.DashLine))
            p.drawPolyline(_poly(w))
            for c in w:
                p.drawRect(QRectF(c[0] - 2, c[1] - 2, 4, 4))
