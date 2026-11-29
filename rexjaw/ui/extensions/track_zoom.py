"""Pattern Zoom: an enlarged view of the tracking image around the current point.

Shows what the tracker sees (the camera's image controls and the point's
channel, at full resolution) with the pattern and search boxes and a cross
at the sub-pixel position. During a run it follows the frame being tracked.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from rexjaw.core.track import data as D
from rexjaw.core.track.image import FrameView, ImageRecipe
from rexjaw.core.track.matcher import box_corners


class ZoomView(QWidget):
    def __init__(self, ctl):
        super().__init__()
        self.ctl = ctl
        self.setMinimumSize(180, 180)
        self.zoom = 0.0          # 0 = fit the search box
        self._lut_cam = None
        self._lut = None
        self._wait = QTimer(self)
        self._wait.setInterval(80)
        self._wait.timeout.connect(self.update)
        ctl.state_changed.connect(self.update)
        ctl.session.subscribe(self.update)
        ctl.window.playback.frame_changed.connect(lambda _f: self.update())

    def wheelEvent(self, e) -> None:
        cur = self.zoom or 8.0
        self.zoom = max(1.0, min(64.0, cur * (1.25 if e.angleDelta().y() > 0 else 0.8)))
        self.update()

    def mouseDoubleClickEvent(self, _e) -> None:
        self.zoom = 0.0
        self.update()

    def state(self):
        """(point, frame, xy, quality) to show, or None."""
        ctl = self.ctl
        pt = ctl.current_point()
        if pt is None or ctl.camera() is None:
            return None
        frame = ctl.frame
        live = ctl.live.get(pt.id)
        if live is not None and ctl.live_frame is not None:
            return pt, ctl.live_frame, live[0], live[1]
        pv = ctl.point_tool.preview
        if pv is not None and pv["id"] == pt.id:
            return pt, frame, pv["xy"], None
        t = pt.tracks.get(ctl.camera_id)
        xy = t.at(frame) if t is not None else None
        if xy is None:
            return None
        q = pt.curves.get(D.quality_channel(ctl.camera_id))
        qv = None
        if q is not None and len(q):
            i = int(np.searchsorted(q.frames, frame))
            if i < len(q.frames) and q.frames[i] == frame:
                qv = float(q.values[i])
        return pt, frame, xy, qv

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 26, 28))
        st = self.state()
        if st is None:
            p.setPen(QColor(120, 126, 132))
            p.drawText(self.rect(), Qt.AlignCenter, "Select a point with a position\non this frame")
            return
        pt, frame, (x, y), quality = st
        cam = self.ctl.camera()
        s = D.settings_for(self.ctl.project, pt.id)
        img = self.ctl.window.plates.frame(cam, frame, 1)
        if img is None:
            self._wait.start()
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, f"Loading frame {frame}...")
            return
        self._wait.stop()
        if self._lut_cam != (cam.id, cam.input_colorspace):
            self._lut, self._lut_cam = self.ctl.display_lut(cam), (cam.id, cam.input_colorspace)
        half = 0.5 * max(s.search_w, s.search_h) * 1.15
        z = self.zoom or max(1.0, min(self.width(), self.height()) / (2 * half))
        hw, hh = self.width() / (2 * z), self.height() / (2 * z)
        x0, y0 = int(np.floor(x - hw)), int(np.floor(y - hh))
        x1, y1 = int(np.ceil(x + hw)) + 1, int(np.ceil(y + hh)) + 1
        crop = FrameView(img, self._lut).crop(x0, y0, x1, y1, ImageRecipe.for_camera(cam, s.image, s.channel))
        g = np.ascontiguousarray((np.clip(crop, 0, 1) * 255).astype(np.uint8))
        qimg = QImage(g.data, g.shape[1], g.shape[0], g.strides[0], QImage.Format_Grayscale8)

        def w(px, py):  # plate -> widget
            return QPointF(self.width() / 2 + (px - x) * z, self.height() / 2 + (py - y) * z)

        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(QRectF(w(x0, y0), w(x1, y1)), qimg)
        p.setRenderHint(QPainter.Antialiasing, True)
        for (bw, bh), style in (((s.pattern_w, s.pattern_h), Qt.SolidLine), ((s.search_w, s.search_h), Qt.DashLine)):
            p.setPen(QPen(QColor(90, 200, 250), 1, style))
            p.drawPolygon(QPolygonF([w(*c) for c in box_corners(x, y, bw, bh, s.angle)]))
        c = w(x, y)
        p.setPen(QPen(QColor(pt.color), 1))
        p.drawLine(c + QPointF(-12, 0), c + QPointF(-3, 0))
        p.drawLine(c + QPointF(3, 0), c + QPointF(12, 0))
        p.drawLine(c + QPointF(0, -12), c + QPointF(0, -3))
        p.drawLine(c + QPointF(0, 3), c + QPointF(0, 12))
        p.setPen(QColor(220, 220, 220))
        txt = f"{pt.name}  frame {frame}  x {x:.3f}  y {y:.3f}"
        if quality is not None:
            txt += f"  q {quality:.3f}"
        p.drawText(6, 14, txt)
