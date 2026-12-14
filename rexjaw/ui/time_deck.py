"""The time deck: one strip that is the scrubber and shows where a shot is weak.

Each frame is a column. Its height is the number of points tracked on that
frame. Frames with enough points for a moving camera are grey; yellow has fewer
than 12, red fewer than 6. After a solve the light line is the average deviation
per frame. The bar below belongs to the selected points: light not tracked, dark
tracked, blue ended, yellow a key. The thin line at the bottom marks cached frames.

As in 3DE the deck spans the whole shot and two flags on the ruler mark the
playback range: drag the left or right flag to set it (playback, caching and
tracking runs stay inside it); frames outside it are dimmed. Right-click for
"Use Playback Range for Calculation" (the camera's Frame Range Calculation).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from rexjaw.core.track import weights as W_
from rexjaw.ui import theme

RULER, BAR, CACHE, PAD = 15, 8, 3, 6
ENOUGH, MINIMUM = 12, 6


def coverage(project, camera_id: str) -> dict[int, int]:
    """Frame -> number of active points with a valid position."""
    out: dict[int, int] = {}
    for p in project.points():
        t = p.tracks.get(camera_id)
        if t is None or W_.excluded(p):
            continue
        for f in t.frames[t.valid].tolist():
            out[f] = out.get(f, 0) + 1
    return out


def deviation(project, camera_id: str) -> dict[int, float]:
    """Frame -> average deviation (px) of the solved points."""
    acc: dict[int, list[float]] = {}
    for p in project.points():
        e = p.errors.get(camera_id)
        if e is None or not p.solved or p.passive:
            continue
        for f, v in zip(e.frames.tolist(), e.values.tolist()):
            acc.setdefault(f, []).append(v)
    return {f: float(np.mean(v)) for f, v in acc.items()}


def track_states(points, camera_id: str) -> dict[int, str]:
    """Frame -> tracked | ended | key over the given points (the best state wins)."""
    rank = {"ended": 0, "tracked": 1, "key": 2}
    out: dict[int, str] = {}
    for p in points:
        t = p.tracks.get(camera_id)
        if t is None:
            continue
        for f, valid, keyed in zip(t.frames.tolist(), t.valid.tolist(), t.keyed.tolist()):
            s = "key" if keyed and valid else "tracked" if valid else "ended"
            if f not in out or rank[s] > rank[out[f]]:
                out[f] = s
    return out


def tick_step(frames: int, width: float, label_px: float = 46.0) -> int:
    """Frames between labelled ticks (1, 2, 5, 10, 20, 50 ...)."""
    want = max(1.0, frames * label_px / max(1.0, width))
    p = 1
    while True:
        for m in (1, 2, 5):
            if m * p >= want:
                return m * p
        p *= 10


FLAG_W = 7          # half width of a range flag's grab area, widget pixels


class TimeDeck(QWidget):
    seek = Signal(int)
    drag_state = Signal(bool)
    range_drag = Signal(int, int)       # a flag moved: the new playback range
    range_done = Signal(int, int)       # a flag let go
    calc_range = Signal(int, int)       # Use Playback Range for Calculation

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(64)
        self.setMinimumWidth(160)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)          # the cursor shows when a range flag is under it
        self.first, self.last, self.frame = 1, 100, 1     # the span drawn (the whole shot)
        self.r0, self.r1 = 1, 100                         # the playback range (the flags)
        self.full_range = None                            # () -> (first, last) of the shot
        self._flag = None                                 # "left" / "right" while dragging a flag
        self._hover_flag = None                           # the flag under the mouse (its frame is shown)
        self.cached: set[int] = set()
        self.counts: dict[int, int] = {}
        self.errors: dict[int, float] = {}
        self.states: dict[int, str] = {}
        self.rootframes: tuple[int | None, int | None] = (None, None)
        self.pose_frames: set[int] = set()
        self._dragging = False
        self._win = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.reload)
        self.setToolTip("Column height: points tracked on the frame. Red: fewer than 6, too few for a moving camera. "
                        "Yellow: fewer than 12. Light line: average deviation.")

    # --------------------------------------------------------------- data

    def bind(self, window) -> None:
        self._win = window
        window.session.subscribe(self._timer.start)
        window.active_camera_changed.connect(lambda _c: self._timer.start())
        window.browser.selection_changed.connect(lambda _ids: self._timer.start())
        self.reload()

    def reload(self) -> None:
        cam = self._win.active_camera() if self._win is not None else None
        proj = self._win.session.project if self._win is not None else None
        self.counts = coverage(proj, cam.id) if cam is not None else {}
        self.errors = deviation(proj, cam.id) if cam is not None else {}
        from rexjaw.core.scene import Point

        sel = [proj.try_find(i) for i in self._win.browser.selected_ids()] if cam is not None else []
        self.states = track_states([n for n in sel if isinstance(n, Point)], cam.id) if cam is not None else {}
        if cam is not None:
            from rexjaw.core.scene import NO_FRAME

            ra = cam.rootframe_a if getattr(cam, "rootframe_a", NO_FRAME) != NO_FRAME else None
            rb = cam.rootframe_b if getattr(cam, "rootframe_b", NO_FRAME) != NO_FRAME else None
            self.rootframes = (ra, rb)
            nav = getattr(self._win, "lineup_nav", None)
            self.pose_frames = set(getattr(nav, "pose_frames", {}).get(cam.id, ()))
        else:
            self.rootframes = (None, None)
            self.pose_frames = set()
        self.update()

    def update(self, *a) -> None:
        self._bg = None                      # counts, errors, keys changed: draw them again
        super().update(*a)

    def set_state(self, first: int, last: int, cached: set[int]) -> None:
        self.cached = cached
        rng = (int(first), int(max(first, last)))
        span = rng
        if self.full_range is not None:
            try:
                a, b = self.full_range()
                span = (min(int(a), rng[0]), max(int(b), rng[1]))
            except Exception:
                pass
        if span != (self.first, self.last) or rng != (self.r0, self.r1):
            self.first, self.last = span
            self.r0, self.r1 = rng
            self.update()
        else:
            QWidget.update(self)             # only the cache bar changed

    def set_frame(self, f: int) -> None:
        self.frame = f
        QWidget.update(self)                 # only the playhead moves

    # ------------------------------------------------------------ mapping

    def _col(self) -> float:
        return (self.width() - 2 * PAD) / max(1, self.last - self.first + 1)

    def x_of(self, f: float) -> float:
        return PAD + (f - self.first) * self._col()

    def frame_at(self, x: float) -> int:
        f = self.first + int((x - PAD) // max(1e-6, self._col()))
        return min(max(f, self.first), self.last)

    # -------------------------------------------------------------- paint

    def invalidate_look(self) -> None:
        """The look changed: draw the cached background again."""
        self._bg = None
        self.update()

    def paintEvent(self, _e) -> None:
        dpr = self.devicePixelRatioF()
        size = self.size() * dpr
        if getattr(self, "_bg", None) is None or self._bg.size() != size:
            pm = QPixmap(size)
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.transparent)
            bp = QPainter(pm)
            self._paint_static(bp)
            bp.end()
            self._bg = pm
        p = QPainter(self)
        p.drawPixmap(0, 0, self._bg)
        w = self._col()
        for f in self.cached:
            if self.first <= f <= self.last:
                p.fillRect(QRectF(self.x_of(f), self.height() - CACHE, max(1.0, w + 0.5), CACHE), QColor(theme.MUTED))
        self._flags(p)
        self._playhead(p, w)
        self._readout(p)
        p.end()

    def _paint_static(self, p: QPainter) -> None:
        theme.paint_well(p, self.rect())
        p.fillRect(QRectF(0, 0, self.width(), RULER), QColor(theme.PANEL if not theme.studio() else "#00000000"))
        w, top, bottom = self._col(), RULER + 3, self.height() - CACHE - BAR - 3
        n = self.last - self.first + 1
        self._ruler(p, n)
        tallest = max(ENOUGH, max(self.counts.values(), default=0))
        for f, c in self.counts.items():
            if not self.first <= f <= self.last:
                continue
            col = QColor(theme.INVALID if c < MINIMUM else theme.KEY if c < ENOUGH else "#686a66")
            if c < ENOUGH:
                col.setAlpha(205)
            h = (bottom - top) * c / tallest
            p.fillRect(QRectF(self.x_of(f), bottom - h, max(1.0, w - (1 if w > 4 else 0)), h), col)
        self._errors(p, top, bottom, w)
        self._outside_range(p)
        self._rootframes(p, w)
        self._track_bar(p, w)
        self._poses(p, w)

    def _ruler(self, p: QPainter, n: int) -> None:
        step = tick_step(n, self.width())
        p.setFont(theme.ui_font(8))
        p.setPen(QColor(theme.MUTED))
        start = (self.first + step - 1) // step * step
        for f in range(start, self.last + 1, step):
            x = self.x_of(f + 0.5)
            p.drawLine(QPointF(x, RULER - 3), QPointF(x, RULER))
            p.drawText(QRectF(x - 24, 0, 48, RULER - 2), Qt.AlignCenter, str(f))

    def _errors(self, p: QPainter, top: float, bottom: float, w: float) -> None:
        pts = [(f, v) for f, v in sorted(self.errors.items()) if self.first <= f <= self.last]
        if len(pts) < 2:
            return
        scale = max(1.0, max(v for _f, v in pts))       # 1 px fills the strip until something is worse
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(theme.PLAYHEAD), 1.3))
        p.drawPolyline(QPolygonF([QPointF(self.x_of(f) + w / 2, bottom - (bottom - top) * v / scale)
                                  for f, v in pts]))
        p.setRenderHint(QPainter.Antialiasing, False)

    def _track_bar(self, p: QPainter, w: float) -> None:
        if not self.states:
            return
        y = self.height() - CACHE - BAR - 1
        modern = theme.modern()
        p.fillRect(QRectF(PAD, y, self.width() - 2 * PAD, BAR), QColor("#2c3139" if modern else "#b0b1ab"))
        for f, s in self.states.items():
            if self.first <= f <= self.last:
                p.fillRect(QRectF(self.x_of(f), y, w + 0.5, BAR),
                           QColor(("#4a68a0" if modern else "#4a7ab2") if s == "ended"
                                  else ("#307e76" if modern else "#5c6870")))
        for f, s in self.states.items():
            if s == "key" and self.first <= f <= self.last:
                p.fillRect(QRectF(self.x_of(f) + w / 2 - 1.5, y, 3, BAR), QColor(theme.KEY))

    def _rootframes(self, p: QPainter, w: float) -> None:
        h = self.height() - CACHE - BAR - 1 - RULER
        for idx, rf in enumerate(self.rootframes):
            if rf is not None and self.first <= rf <= self.last:
                x = self.x_of(rf) + w / 2 - 1.5
                p.fillRect(QRectF(x, RULER, 3.0, h), QColor("#3a9c46"))
                p.setPen(QColor("#52c462"))
                p.setFont(theme.ui_font(7, True))
                p.drawText(QPointF(x + 4, RULER + 9), "A" if idx == 0 else "B")

    def _poses(self, p: QPainter, w: float) -> None:
        if not self.pose_frames:
            return
        y = self.height() - CACHE - BAR - 1
        for f in self.pose_frames:
            if self.first <= f <= self.last:
                p.fillRect(QRectF(self.x_of(f) + w / 2 - 1.5, y, 3.0, BAR), QColor("#d94038"))

    def _outside_range(self, p: QPainter) -> None:
        """Frames outside the playback range dimmed, as 3DE greys them."""
        shade = QColor(0, 0, 0, 120)
        if self.r0 > self.first:
            p.fillRect(QRectF(PAD, RULER, self.x_of(self.r0) - PAD, self.height() - RULER), shade)
        if self.r1 < self.last:
            x = self.x_of(self.r1 + 1)
            p.fillRect(QRectF(x, RULER, self.width() - PAD - x, self.height() - RULER), shade)

    def flag_x(self, which: str) -> float:
        return self.x_of(self.r0) if which == "left" else self.x_of(self.r1 + 1)

    def _flags(self, p: QPainter) -> None:
        """3DE's playback range flags: a post at each end of the range with a
        small pennant on the ruler pointing into the range."""
        col = QColor(theme.ACCENT_UI if theme.modern() else theme.KEY)
        p.setRenderHint(QPainter.Antialiasing, True)
        for which in ("left", "right"):
            x = self.flag_x(which)
            p.setPen(QPen(col, 1.5))
            p.drawLine(QPointF(x, 1), QPointF(x, self.height()))
            d = 1 if which == "left" else -1
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon(QPolygonF([QPointF(x, 1), QPointF(x + d * 8, 5), QPointF(x, 10)]))
        p.setBrush(Qt.NoBrush)
        p.setRenderHint(QPainter.Antialiasing, False)
        shown = self._flag or self._hover_flag
        if shown is not None:
            self._flag_label(p, shown)

    def _flag_label(self, p: QPainter, which: str) -> None:
        """The frame a range flag stands on, in a box beside it (into the
        range), while it is dragged or under the mouse."""
        frame = self.r0 if which == "left" else self.r1
        x = self.flag_x(which)
        p.setFont(theme.ui_font(9, True))
        text = str(frame)
        tw = p.fontMetrics().horizontalAdvance(text) + 8
        bx = x + 9 if which == "left" else x - 9 - tw
        bx = min(max(0.0, bx), self.width() - tw)
        box = QRectF(bx, RULER + 2, tw, 16)
        p.fillRect(box, QColor(theme.ACCENT_UI if theme.modern() else theme.KEY))
        p.setPen(QColor("#0e0f0e"))
        p.drawText(box, Qt.AlignCenter, text)

    def flag_at(self, x: float) -> str | None:
        """The range flag under widget x (the nearer one), or None."""
        dl, dr = abs(x - self.flag_x("left")), abs(x - self.flag_x("right"))
        if min(dl, dr) > FLAG_W:
            return None
        return "left" if dl <= dr else "right"

    def _playhead(self, p: QPainter, w: float) -> None:
        if not self.first <= self.frame <= self.last:
            return
        x = self.x_of(self.frame) + w / 2
        p.setPen(QPen(QColor(theme.PLAYHEAD), 1))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.setFont(theme.ui_font(9, True))
        text = str(self.frame)
        tw = p.fontMetrics().horizontalAdvance(text) + 8
        box = QRectF(min(max(0.0, x - tw / 2), self.width() - tw), 0, tw, RULER)
        p.fillRect(box, QColor(theme.PLAYHEAD))
        p.setPen(QColor("#0e0f0e"))
        p.drawText(box, Qt.AlignCenter, text)

    def _readout(self, p: QPainter) -> None:
        """What the current frame has, at the right end."""
        if not self.counts:
            return
        c = self.counts.get(self.frame, 0)
        text = f"{c} point{'' if c == 1 else 's'}"
        if self.frame in self.errors:
            text += f"   {self.errors[self.frame]:.2f} px"
        p.setFont(theme.ui_font(9, True))
        tw = p.fontMetrics().horizontalAdvance(text) + 12
        box = QRectF(self.width() - tw - 2, RULER + 2, tw, 17)
        back = QColor(theme.BASE)
        back.setAlpha(215)
        p.fillRect(box, back)
        p.setPen(QColor(theme.INVALID if c < MINIMUM else theme.KEY if c < ENOUGH else theme.TEXT))
        p.drawText(box, Qt.AlignCenter, text)

    # -------------------------------------------------------------- mouse

    def _flag_range(self, x: float) -> tuple[int, int]:
        """The playback range with the dragged flag at widget x."""
        if self._flag == "left":
            f = self.first + int(round((x - PAD) / max(1e-6, self._col())))
            return min(max(f, self.first), self.r1), self.r1
        f = self.first + int(round((x - PAD) / max(1e-6, self._col()))) - 1
        return self.r0, max(min(f, self.last), self.r0)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            x = e.position().x()
            self._flag = self.flag_at(x)
            if self._flag is not None:       # drag a range flag
                return
            self._dragging = True
            self.drag_state.emit(True)
            self.seek.emit(self.frame_at(x))

    def mouseMoveEvent(self, e) -> None:
        x = e.position().x()
        if self._flag is not None and e.buttons() & Qt.LeftButton:
            r = self._flag_range(x)
            if r != (self.r0, self.r1):
                self.range_drag.emit(*r)
            return
        if e.buttons() & Qt.LeftButton:
            self.seek.emit(self.frame_at(x))
            return
        hover = self.flag_at(x)
        if hover != self._hover_flag:
            self._hover_flag = hover
            self.update()
        self.setCursor(Qt.SizeHorCursor if hover else Qt.PointingHandCursor)

    def leaveEvent(self, e) -> None:
        if self._hover_flag is not None:
            self._hover_flag = None
            self.update()
        super().leaveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._flag is not None:
            self._flag = None
            self._hover_flag = self.flag_at(e.position().x())
            self.range_done.emit(self.r0, self.r1)
            self.update()
            return
        if e.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self.drag_state.emit(False)

    def contextMenuEvent(self, e) -> None:
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        use = m.addAction(f"Use Playback Range for Calculation ({self.r0} - {self.r1})")
        whole = m.addAction("Reset Playback Range (Whole Shot)")
        act = m.exec(e.globalPos())
        if act is use:
            self.calc_range.emit(self.r0, self.r1)
        elif act is whole:
            self.range_done.emit(self.first, self.last)
