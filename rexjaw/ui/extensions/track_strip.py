"""Track Frames: one strip per selected point across the playback range.

Colours: not tracked (light), tracked frames (dark, paler where the match quality
is lower), ended or invalid frames (blue), keyed frames (yellow tick), current
frame (white line).

Mouse: left-drag paints frames valid or invalid (the opposite of the frame
where the drag starts), committed as one undo step on release. Right-drag or
middle-drag scrubs the playhead.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from rexjaw.ui import theme
from rexjaw.core.track import data as D

ROW_H = 14
NAME_W = 90
MAX_ROWS = 16


class FrameStrip(QWidget):
    def __init__(self, ctl):
        super().__init__()
        self.ctl = ctl
        self.setMinimumHeight(ROW_H + 6)
        self.setMouseTracking(True)
        self._paint: dict | None = None   # {"row", "point", "frames": set, "valid"}
        ctl.state_changed.connect(self._changed)
        ctl.session.subscribe(self.update)
        ctl.window.playback.frame_changed.connect(lambda _f: self.update())
        ctl.window.playback.range_changed.connect(lambda *_: self.update())

    def sizeHint(self) -> QSize:
        return QSize(600, ROW_H * 4 + 6)

    def _changed(self) -> None:
        n = max(1, min(MAX_ROWS, len(self.ctl.selected_points())))
        self.setMinimumHeight(n * ROW_H + 6)
        self.update()

    def rows(self):
        return self.ctl.selected_points()[:MAX_ROWS]

    # ----------------------------------------------------------- mapping

    def _span(self) -> tuple[int, int, float]:
        first, last = self.ctl.frame_range()
        n = max(1, last - first + 1)
        return first, last, (self.width() - NAME_W - 4) / n

    def frame_at(self, x: float) -> int:
        first, last, w = self._span()
        return int(min(max(first + (x - NAME_W) // max(w, 1e-6), first), last))

    def row_at(self, y: float) -> int:
        return int((y - 3) // ROW_H)

    # ------------------------------------------------------------ paint

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        theme.paint_well(p, self.rect(), "#242524")
        first, last, w = self._span()
        cam_id = self.ctl.camera_id
        p.setFont(QFont(self.font().family(), 8))
        for r, pt in enumerate(self.rows()):
            y = 3 + r * ROW_H
            p.setPen(QColor(pt.color))
            p.drawText(QRectF(2, y, NAME_W - 4, ROW_H), Qt.AlignVCenter | Qt.AlignLeft, pt.name)
            p.fillRect(QRectF(NAME_W, y + 1, w * (last - first + 1), ROW_H - 2), QColor(176, 177, 171))
            t = pt.tracks.get(cam_id)
            if t is None:
                continue
            q = pt.curves.get(D.quality_channel(cam_id))
            qd = dict(zip(q.frames.tolist(), q.values.tolist())) if q is not None else {}
            m = (t.frames >= first) & (t.frames <= last)
            paint = self._paint if self._paint and self._paint["row"] == r else None
            for f, valid, keyed in zip(t.frames[m], t.valid[m], t.keyed[m]):
                f = int(f)
                if paint is not None and f in paint["frames"]:
                    valid = paint["valid"]
                x = NAME_W + (f - first) * w
                if valid:
                    qv = qd.get(f, 1.0)
                    g = int(128 - 68 * max(0.0, min(1.0, (qv - 0.5) * 2)))   # darker = better match
                    c = QColor(g + 4, g + 14, g + 22)
                else:
                    c = QColor(74, 122, 178)
                p.fillRect(QRectF(x, y + 2, max(1.0, w), ROW_H - 4), c)
                if keyed:
                    p.fillRect(QRectF(x, y + 1, max(1.5, min(3.0, w)), ROW_H - 2), QColor(240, 207, 74))
        x = NAME_W + (self.ctl.frame - first + 0.5) * w
        p.setPen(QPen(QColor(235, 235, 235), 1))
        p.drawLine(int(x), 0, int(x), self.height())
        if not self.rows():
            p.setPen(QColor(120, 126, 132))
            p.drawText(self.rect(), Qt.AlignCenter, "Select points to see their tracked frames")

    # ------------------------------------------------------------ mouse

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.ctl.window.playback.seek(self.frame_at(pos.x()))
            return
        if e.button() != Qt.LeftButton or pos.x() < NAME_W:
            return
        r = self.row_at(pos.y())
        rows = self.rows()
        if not 0 <= r < len(rows):
            return
        pt = rows[r]
        t = pt.tracks.get(self.ctl.camera_id)
        f = self.frame_at(pos.x())
        if t is None or D.is_locked(pt):
            return
        i = int(np.searchsorted(t.frames, f))
        start_valid = bool(t.valid[i]) if i < len(t.frames) and t.frames[i] == f else False
        self._paint = {"row": r, "point": pt.id, "frames": {f}, "valid": not start_valid, "last": f}
        self.update()

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if e.buttons() & (Qt.RightButton | Qt.MiddleButton):
            self.ctl.window.playback.seek(self.frame_at(pos.x()))
            return
        if self._paint is not None:
            f = self.frame_at(pos.x())
            a, b = sorted((f, self._paint["last"]))
            self._paint["frames"].update(range(a, b + 1))
            self._paint["last"] = f
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        paint, self._paint = self._paint, None
        if paint is None:
            return
        pt = self.ctl.project.try_find(paint["point"])
        if pt is not None:
            label = "Set frames valid" if paint["valid"] else "Set frames invalid"
            self.ctl.batch(label, D.set_valid_cmds(self.ctl.project, pt, self.ctl.camera_id,
                                                  sorted(paint["frames"]), paint["valid"], label))
        self.update()
