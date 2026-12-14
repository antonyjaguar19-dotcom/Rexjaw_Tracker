"""Curve view: draws channels against frames and edits their keys.

Mouse
  wheel                 zoom about the cursor (Ctrl: frames only, Shift: values only)
  middle drag           pan;  right drag   zoom
  Ctrl+middle           set the current frame
  Alt+left drag         box-select keys; in the deviation view it selects the
                        points whose curves run through the box (Shift: add)
  click a key           select it (Shift: add / remove)
  drag on empty space   box-select keys (Shift: add)
  drag selected keys    move them (Move tool) or scale them about the selection
                        centre (Scale tool); hold Shift to keep to one axis
  drag a tangent handle set that slope (a broken key changes only that side)
  Ctrl+click            insert a key on the nearest editable curve at the cursor
  click / drag in the frame ruler (top strip)   set the current frame
  right click (no drag) context menu (supplied by the graph editor)

A drag is drawn from a private copy and written once on release, so one drag
is one undo step. Locked and read-only channels are drawn dashed and their
keys cannot be selected.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from rexjaw.core.curves import keys as K
from rexjaw.core.curves.channels import (
    ChannelData, ChannelRef, channel_color, channel_label, commit, is_locked, read,
)
from rexjaw.ui import theme

RULER_H = 20
HIT_PX = 6
HANDLE_PX = 40
MODES = ("normal", "normalised", "stacked", "deviation")
MODE_LABELS = {"normal": "Curves", "normalised": "Normalised", "stacked": "Stacked", "deviation": "Deviation"}


def nice_step(span: float, pixels: float, min_px: float = 60.0) -> float:
    """Grid step (1, 2, 5 x 10^n) so lines are at least min_px apart."""
    if span <= 0 or pixels <= 0:
        return 1.0
    raw = span * min_px / pixels
    e = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * e >= raw:
            return m * e
    return 10 * e


class CurveView(QWidget):
    frame_requested = Signal(int)
    selection_changed = Signal()
    edited = Signal(object)          # CommitResult of a drag or click edit
    context_menu_requested = Signal(object)  # global QPoint
    points_picked = Signal(list, bool)       # point ids, add (Alt+left in the deviation view)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setMinimumSize(300, 160)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.refs: list[ChannelRef] = []
        self.data: dict[ChannelRef, ChannelData] = {}
        self.preview: dict[ChannelRef, ChannelData] | None = None
        self.override: dict[ChannelRef, ChannelData] = {}   # live drag
        self.selected: dict[ChannelRef, set[int]] = {}
        self.mode = "normal"
        self.tool = "move"   # "move" | "scale"
        self.frame = 1
        self.x0, self.x1 = 0.0, 100.0
        self.y0, self.y1 = -1.0, 1.0
        self.deviation_refs: list[ChannelRef] = []   # err: channels for the deviation view
        self.threshold = 1.0
        self.over_threshold: set[int] = set()   # frames marked red in the deviation view (last paint)
        self._xf: dict[ChannelRef, tuple[float, float]] = {}  # display = a * value + b
        self._drag: dict | None = None
        self._fitted = False

    # ------------------------------------------------------------------ state

    def set_channels(self, refs: list[ChannelRef]) -> None:
        self.refs = list(dict.fromkeys(refs))
        self.selected = {r: s for r, s in self.selected.items() if r in self.refs}
        self.reload()

    def reload(self) -> None:
        """Re-read channel data from the project (after any change)."""
        p = self.session.project
        self.data = {}
        for r in list(self.refs) + list(self.deviation_refs):
            d = read(p, r)
            if d is not None:
                self.data[r] = d
        for r in list(self.selected):
            d = self.data.get(r)
            if d is None:
                self.selected.pop(r)
            else:
                self.selected[r] &= set(int(f) for f in d.frames)
                if not self.selected[r]:
                    self.selected.pop(r)
        self.override = {}
        self._update_transforms()
        if not self._fitted and self.data:
            self.frame_all()
        self.update()

    def shown(self, r: ChannelRef) -> ChannelData | None:
        if r in self.override:
            return self.override[r]
        if self.preview is not None and r in self.preview:
            return self.preview[r]
        return self.data.get(r)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._update_transforms()
        self.frame_all()

    def set_frame(self, f: int) -> None:
        self.frame = int(f)
        self.update()

    def set_preview(self, changes: dict[ChannelRef, ChannelData] | None) -> None:
        self.preview = changes
        self._update_transforms()
        self.update()

    def editable(self, r: ChannelRef) -> bool:
        return self.mode != "deviation" and not r.readonly and not is_locked(self.session.project, r)

    def selection(self) -> dict[ChannelRef, set[int]]:
        return {r: set(s) for r, s in self.selected.items() if s}

    def select_all(self) -> None:
        self.selected = {r: set(int(f) for f in d.frames) for r, d in self.data.items() if self.editable(r)}
        self.selection_changed.emit()
        self.update()

    def clear_selection(self) -> None:
        self.selected = {}
        self.selection_changed.emit()
        self.update()

    def invert_selection(self) -> None:
        out: dict[ChannelRef, set[int]] = {}
        for r, d in self.data.items():
            if not self.editable(r) or r not in self._visible_refs():
                continue
            cur = self.selected.get(r, set())
            inv = {int(f) for f in d.frames} - cur
            if inv:
                out[r] = inv
        self.selected = out
        self.selection_changed.emit()
        self.update()

    # -------------------------------------------------------------- mapping

    def _visible_refs(self) -> list[ChannelRef]:
        if self.mode == "deviation":
            return [r for r in self.deviation_refs if r in self.data]
        return [r for r in self.refs if r in self.data]

    def _update_transforms(self) -> None:
        from rexjaw.ui.attribute_editor import channel_display_factor

        refs = self._visible_refs()
        self._xf = {}
        n = len(refs)
        for i, r in enumerate(refs):
            d = self.shown(r)
            if self.mode == "normal":
                scale, _ = channel_display_factor(r.channel)
                self._xf[r] = (scale, 0.0)
                continue
            if self.mode == "deviation" or d is None or not len(d):
                self._xf[r] = (1.0, 0.0)
                continue
            base = self.data.get(r, d)
            v = base.values[base.valid] if len(base) else base.values
            lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 1.0)
            half = (hi - lo) / 2 or 1.0
            a = 1.0 / half
            b = -(lo + hi) / 2 * a
            if self.mode == "stacked":
                a *= 0.42
                b = b * 0.42 + (n - 1 - i)   # lane i, top to bottom
            self._xf[r] = (a, b)

    def to_disp(self, r: ChannelRef, v):
        a, b = self._xf.get(r, (1.0, 0.0))
        return a * np.asarray(v, np.float64) + b

    def from_disp(self, r: ChannelRef, y):
        a, b = self._xf.get(r, (1.0, 0.0))
        return (np.asarray(y, np.float64) - b) / a

    def _plot_rect(self) -> QRectF:
        return QRectF(0, RULER_H, max(1, self.width()), max(1, self.height() - RULER_H))

    def sx(self, f):
        r = self._plot_rect()
        return (np.asarray(f, np.float64) - self.x0) / (self.x1 - self.x0) * r.width()

    def sy(self, y):
        r = self._plot_rect()
        return r.bottom() - (np.asarray(y, np.float64) - self.y0) / (self.y1 - self.y0) * r.height()

    def fx(self, px: float) -> float:
        return self.x0 + px / self._plot_rect().width() * (self.x1 - self.x0)

    def fy(self, py: float) -> float:
        r = self._plot_rect()
        return self.y0 + (r.bottom() - py) / r.height() * (self.y1 - self.y0)

    # -------------------------------------------------------------- framing

    def _fit(self, pairs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        fs = [f for f, _ in pairs if len(f)]
        ys = [y[np.isfinite(y)] for _, y in pairs if len(y)]
        ys = [y for y in ys if len(y)]
        if not fs:
            return
        fa = np.concatenate(fs)
        f0, f1 = float(fa.min()), float(fa.max())
        if f1 - f0 < 2:
            f0, f1 = f0 - 5, f1 + 5
        pad = (f1 - f0) * 0.04
        self.x0, self.x1 = f0 - pad, f1 + pad
        if ys:
            ya = np.concatenate(ys)
            y0, y1 = float(ya.min()), float(ya.max())
        else:
            y0, y1 = -1.0, 1.0
        if self.mode == "deviation":
            y0, y1 = 0.0, max(y1, self.threshold * 1.2)
        if y1 - y0 < 1e-9:
            y0, y1 = y0 - 1, y1 + 1
        pad = (y1 - y0) * 0.08
        self.y0, self.y1 = y0 - pad, y1 + pad
        self._fitted = True
        self.update()

    def frame_all(self) -> None:
        pairs = []
        for r in self._visible_refs():
            d = self.shown(r)
            if d is not None and len(d):
                pairs.append((d.frames, self.to_disp(r, d.values)))
        if not pairs:
            self.update()
            return
        self._fit(pairs)
        if self.mode == "stacked":
            self.y0, self.y1 = -0.6, len(self._visible_refs()) - 0.4

    def frame_selected(self) -> None:
        pairs = []
        for r, sel in self.selected.items():
            d = self.shown(r)
            if d is None:
                continue
            m = np.isin(d.frames, list(sel))
            if m.any():
                pairs.append((d.frames[m], self.to_disp(r, d.values[m])))
        if pairs:
            self._fit(pairs)
        else:
            self.frame_all()

    # -------------------------------------------------------------- drawing

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        theme.paint_well(p, self.rect())
        p.setRenderHint(QPainter.Antialiasing, True)
        self._update_transforms()
        self._draw_grid(p)
        if self.mode == "deviation":
            self._draw_deviation(p)
        else:
            self._draw_frame_locks(p)
            for r in self._visible_refs():
                self._draw_channel(p, r)
            self._draw_handles(p)
        self._draw_ruler(p)
        if getattr(self, "show_value", False) and self.mode != "deviation":
            self._draw_values(p)
        self._draw_legend(p)
        if self._drag and self._drag.get("kind") == "box":
            p.setPen(QPen(QColor(theme.ACCENT), 1, Qt.DashLine))
            p.setBrush(QColor(235, 235, 228, 30))
            p.drawRect(QRectF(self._drag["start"], self._drag["pos"]).normalized())
        if not self._visible_refs():
            p.setPen(QColor(theme.MUTED))
            msg = ("No solve errors for these points yet" if self.mode == "deviation"
                   else "Select channels in the list to show their curves")
            p.drawText(self._plot_rect(), Qt.AlignCenter, msg)
        p.end()

    def _draw_values(self, p: QPainter) -> None:
        """3DE's View > Show Curve Value: each curve's value at the current frame."""
        from rexjaw.ui.attribute_editor import channel_display_factor

        f = float(getattr(self, "frame", 0))
        p.setFont(QFont(self.font().family(), 8))
        x = self.sx(f) + 6
        for r in self._visible_refs():
            d = self.shown(r)
            if d is None or not len(d.frames):
                continue
            v = float(np.interp(f, d.frames, d.values))
            y = float(self.sy(float(self.to_disp(r, np.array([v]))[0])))
            scale, unit = channel_display_factor(r.channel)
            p.setPen(self._pen(r).color())
            txt = f"{v * scale:.4f}" + (f" {unit}" if unit else "")
            p.drawText(QPointF(x, y - 4), txt)

    def _draw_grid(self, p: QPainter) -> None:
        r = self._plot_rect()
        p.setFont(QFont(self.font().family(), 8))
        grid = QColor(48, 53, 58)
        label = QColor(theme.MUTED)
        step = max(1.0, nice_step(self.x1 - self.x0, r.width(), 70))
        f = math.ceil(self.x0 / step) * step
        while f <= self.x1:
            x = float(self.sx(f))
            p.setPen(QPen(grid, 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            f += step
        if self.mode == "stacked":
            refs = self._visible_refs()
            for i, ref in enumerate(refs):
                y = float(self.sy(len(refs) - 1 - i))
                p.setPen(QPen(grid, 1))
                p.drawLine(QPointF(0, y), QPointF(r.width(), y))
                yb = float(self.sy(len(refs) - 1 - i - 0.5))
                p.setPen(QPen(QColor(60, 66, 72), 1, Qt.DotLine))
                p.drawLine(QPointF(0, yb), QPointF(r.width(), yb))
            return
        step = nice_step(self.y1 - self.y0, r.height(), 40)
        y = math.ceil(self.y0 / step) * step
        while y <= self.y1:
            py = float(self.sy(y))
            p.setPen(QPen(grid if abs(y) > step * 1e-6 else QColor(70, 76, 82), 1))
            p.drawLine(QPointF(0, py), QPointF(r.width(), py))
            if self.mode != "normalised":
                p.setPen(label)
                p.drawText(QPointF(r.width() - 70, py - 2), f"{y:.6g}")
            y += step

    def _draw_frame_locks(self, p: QPainter) -> None:
        """Locked frame ranges of the shown camera / object channels: a hatched
        band in the channel's colour (core/curves/frame_locks.py)."""
        from rexjaw.core.curves.frame_locks import ranges

        r = self._plot_rect()
        refs = self._visible_refs()
        for i, ref in enumerate(refs):
            node = self.session.project.try_find(ref.node_id)
            rs = ranges(node, ref.channel) if node is not None else []
            if not rs:
                continue
            col = QColor(channel_color(ref.channel))
            col.setAlpha(40)
            if self.mode == "stacked":
                top, bot = float(self.sy(len(refs) - i - 0.5)), float(self.sy(len(refs) - 1 - i - 0.5))
            else:
                top, bot = r.top(), r.bottom()
            for a, b in rs:
                x0, x1 = float(self.sx(a - 0.5)), float(self.sx(b + 0.5))
                band = QRectF(QPointF(x0, min(top, bot)), QPointF(x1, max(top, bot)))
                p.fillRect(band, QBrush(col, Qt.BDiagPattern))
                edge = QColor(col)
                edge.setAlpha(140)
                p.setPen(QPen(edge, 1, Qt.DashLine))
                p.drawLine(QPointF(x0, band.top()), QPointF(x0, band.bottom()))
                p.drawLine(QPointF(x1, band.top()), QPointF(x1, band.bottom()))

    def _draw_ruler(self, p: QPainter) -> None:
        w = self.width()
        p.fillRect(QRectF(0, 0, w, RULER_H), QColor(theme.PANEL))
        p.setPen(QColor(theme.MUTED))
        step = max(1.0, nice_step(self.x1 - self.x0, w, 70))
        f = math.ceil(self.x0 / step) * step
        while f <= self.x1:
            x = float(self.sx(f))
            p.drawLine(QPointF(x, RULER_H - 5), QPointF(x, RULER_H))
            p.drawText(QPointF(x + 3, RULER_H - 6), f"{int(f)}")
            f += step
        x = float(self.sx(self.frame))
        p.setPen(QPen(QColor(theme.ACCENT), 1))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.fillRect(QRectF(x - 14, 1, 28, RULER_H - 3), QColor(theme.ACCENT))
        p.setPen(QColor("#151515"))
        p.drawText(QRectF(x - 14, 1, 28, RULER_H - 3), Qt.AlignCenter, str(self.frame))

    def _pen(self, r: ChannelRef, ghost: bool = False) -> QPen:
        col = QColor(channel_color(r.channel))
        locked = not self.editable(r)
        if ghost:
            col.setAlpha(70)
        pen = QPen(col, 1.0 if locked or ghost else 1.5)
        if locked and self.mode != "deviation":
            pen.setStyle(Qt.DashLine)
        return pen

    def _curve_path(self, r: ChannelRef, d: ChannelData) -> QPainterPath:
        path = QPainterPath()
        if not len(d):
            return path
        rect = self._plot_rect()
        if d.is_track:
            m = d.valid & (d.frames >= self.x0 - 2) & (d.frames <= self.x1 + 2)
            f = d.frames[m]
            xs, ys = self.sx(f), self.sy(self.to_disp(r, d.values[m]))
            brk = np.nonzero(np.diff(f) != 1)[0] + 1
            for seg in np.split(np.arange(len(f)), brk):
                if not len(seg):
                    continue
                path.moveTo(xs[seg[0]], ys[seg[0]])
                for i in seg[1:]:
                    path.lineTo(xs[i], ys[i])
            return path
        a = max(self.x0, float(d.frames[0]))
        b = min(self.x1, float(d.frames[-1]))
        if b < a:
            return path
        n = int(max(2, min(4000, (self.sx(b) - self.sx(a)) / 2)))
        x = np.linspace(a, b, n)
        x = np.union1d(x, d.frames[(d.frames >= a) & (d.frames <= b)])
        if d.interp == "step" or (d.tangents is not None and (d.tangents == 4).any()):
            x = np.union1d(x, d.frames[(d.frames >= a) & (d.frames <= b)] - 1e-6)
        ys = self.sy(self.to_disp(r, d.evaluate(x)))
        xs = self.sx(x)
        ys = np.clip(ys, rect.top() - 1e5, rect.bottom() + 1e5)
        path.moveTo(xs[0], ys[0])
        for i in range(1, len(x)):
            path.lineTo(xs[i], ys[i])
        return path

    def _draw_channel(self, p: QPainter, r: ChannelRef) -> None:
        d = self.shown(r)
        if d is None:
            return
        p.setBrush(Qt.NoBrush)
        if (self.preview is not None and r in self.preview) or r in self.override:
            p.setPen(self._pen(r, ghost=True))
            p.drawPath(self._curve_path(r, self.data[r]))
        p.setPen(self._pen(r))
        p.setBrush(Qt.NoBrush)
        p.drawPath(self._curve_path(r, d))
        # keys
        if not len(d):
            return
        vis = (d.frames >= self.x0) & (d.frames <= self.x1)
        if not vis.any():
            return
        px_per_key = self._plot_rect().width() / max(1, vis.sum())
        sel = self.selected.get(r, set())
        f = d.frames[vis]
        xs, ys = self.sx(f), self.sy(self.to_disp(r, d.values[vis]))
        col = QColor(channel_color(r.channel))
        if not self.editable(r):
            col.setAlpha(90)   # locked / read-only: keys dimmed and not selectable
        p.setRenderHint(QPainter.Antialiasing, False)
        selmask = np.isin(f, list(sel)) if sel else np.zeros(len(f), bool)
        draw_all = px_per_key > 5 or not d.is_track
        valid = d.valid[vis]
        keyed = d.keyed[vis]
        for i in range(len(f)):
            if not (draw_all or selmask[i] or keyed[i] or not valid[i]):
                continue
            if not valid[i]:
                p.setPen(QPen(QColor(theme.MUTED), 1))
                p.drawLine(QPointF(xs[i] - 2, ys[i] - 2), QPointF(xs[i] + 2, ys[i] + 2))
                p.drawLine(QPointF(xs[i] - 2, ys[i] + 2), QPointF(xs[i] + 2, ys[i] - 2))
                continue
            s = 3 if selmask[i] else 2
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.ACCENT) if selmask[i] else (QColor("#ffe08a") if keyed[i] else col))
            p.drawRect(QRectF(xs[i] - s, ys[i] - s, 2 * s, 2 * s))
        p.setRenderHint(QPainter.Antialiasing, True)

    def _handle_points(self):
        """(ref, frame, side, key screen pos, handle screen pos) of every tangent
        handle shown: selected keys of editable curve channels."""
        out = []
        for r, sel in self.selected.items():
            d = self.shown(r)
            if d is None or d.is_track or len(d) < 2 or not self.editable(r) or len(sel) > 50:
                continue
            s_in, s_out = K.handle_slopes(d)
            a, _ = self._xf.get(r, (1.0, 0.0))
            rect = self._plot_rect()
            kx = rect.width() / (self.x1 - self.x0)          # px per frame
            ky = rect.height() / (self.y1 - self.y0) * a     # px per value
            for i, f in enumerate(d.frames):
                if int(f) not in sel:
                    continue
                mode = int(d.full_tangents()[i])
                if mode in (1, 4) or (mode == 0 and d.interp != "spline"):
                    continue   # linear / step: no handles
                k = (float(self.sx(f)), float(self.sy(self.to_disp(r, d.values[i]))))
                for side, slope in ((0, s_in[i]), (1, s_out[i])):
                    dx, dy = kx, -ky * slope
                    n = math.hypot(dx, dy) or 1.0
                    sgn = -1 if side == 0 else 1
                    h = (k[0] + sgn * dx / n * HANDLE_PX, k[1] + sgn * dy / n * HANDLE_PX)
                    out.append((r, int(f), side, k, h))
        return out

    def _draw_handles(self, p: QPainter) -> None:
        if not getattr(self, "show_tangents", True):     # 3DE: View > Show Tangents
            return
        p.setPen(QPen(QColor(200, 204, 208), 1))
        for _r, _f, _side, k, h in self._handle_points():
            p.drawLine(QPointF(*k), QPointF(*h))
            p.setBrush(QColor(theme.BASE))
            p.drawEllipse(QPointF(*h), 3.5, 3.5)

    def _draw_deviation(self, p: QPainter) -> None:
        rect = self._plot_rect()
        ty = float(self.sy(self.threshold))
        p.setPen(QPen(QColor("#f47067"), 1, Qt.DashLine))
        p.drawLine(QPointF(0, ty), QPointF(rect.width(), ty))
        p.drawText(QPointF(4, ty - 3), f"threshold {self.threshold:g} px")
        over_frames: set[int] = set()
        for r in self._visible_refs():
            d = self.data[r]
            p.setPen(QPen(QColor(channel_color(r.channel)), 1.4))
            p.setBrush(Qt.NoBrush)
            p.drawPath(self._curve_path(r, d))
            over = d.values > self.threshold
            over_frames.update(int(f) for f in d.frames[over])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ff3b30"))
            for f, v in zip(d.frames[over], d.values[over]):
                p.drawEllipse(QPointF(float(self.sx(f)), float(self.sy(v))), 3, 3)
        mean = self.deviation_average()
        if mean is not None:
            f, v = mean
            p.setPen(QPen(QColor(theme.GOOD), 2.4))
            pts = [QPointF(float(self.sx(a)), float(self.sy(b))) for a, b in zip(f, v)]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
            text = f"Average deviation {float(np.mean(v)):.3f} px  ({len(self._visible_refs())} curves)"
            p.setFont(QFont(self.font().family(), 9, QFont.Bold))
            p.drawText(QPointF(rect.width() - p.fontMetrics().horizontalAdvance(text) - 10, rect.top() + 16), text)
        w = max(1.0, rect.width() / (self.x1 - self.x0))
        for f in over_frames:
            x = float(self.sx(f))
            p.fillRect(QRectF(x - w / 2, rect.bottom() - 6, w, 6), QColor(255, 59, 48, 200))
        self.over_threshold = over_frames

    def deviation_average(self):
        """(frames, mean deviation) over the curves shown, or None."""
        tot: dict[int, list[float]] = {}
        for r in self._visible_refs():
            d = self.data[r]
            for f, v in zip(d.frames, d.values):
                tot.setdefault(int(f), []).append(float(v))
        if not tot:
            return None
        frames = sorted(tot)
        return np.array(frames), np.array([sum(tot[f]) / len(tot[f]) for f in frames])

    def _draw_legend(self, p: QPainter) -> None:
        refs = self._visible_refs()
        if not refs or (self.mode == "deviation" and len(refs) > 6):
            return
        proj = self.session.project
        p.setFont(QFont(self.font().family(), 8))
        fm = p.fontMetrics()
        lines = refs[:14]
        h = fm.height()
        x, y = 8, RULER_H + 6
        if self.mode == "stacked":
            for i, r in enumerate(refs):
                cy = float(self.sy(len(refs) - 1 - i + 0.38))
                self._legend_row(p, r, 8, cy, proj, fm)
            return
        wmax = max(fm.horizontalAdvance(channel_label(proj, r)) for r in lines) + 40
        p.fillRect(QRectF(x - 4, y - 2, wmax, h * (len(lines) + (len(refs) > 14)) + 4), QColor(28, 31, 34, 210))
        for r in lines:
            self._legend_row(p, r, x, y, proj, fm)
            y += h
        if len(refs) > 14:
            p.setPen(QColor(theme.MUTED))
            p.drawText(QPointF(x, y + fm.ascent()), f"... {len(refs) - 14} more")

    def _legend_row(self, p, r, x, y, proj, fm) -> None:
        p.fillRect(QRectF(x, y + 3, 14, 3), QColor(channel_color(r.channel)))
        p.setPen(QColor(theme.TEXT) if self.editable(r) else QColor(theme.MUTED))
        tag = "" if self.editable(r) else ("  (read-only)" if r.readonly else "  (locked)")
        p.drawText(QPointF(x + 20, y + fm.ascent()), channel_label(proj, r) + tag)

    # ---------------------------------------------------------------- hits

    def key_at(self, pos: QPointF) -> tuple[ChannelRef, int] | None:
        best, best_d = None, HIT_PX
        for r in self._visible_refs():
            if not self.editable(r):
                continue
            d = self.shown(r)
            if d is None or not len(d):
                continue
            m = (d.frames >= self.fx(pos.x() - HIT_PX)) & (d.frames <= self.fx(pos.x() + HIT_PX))
            if not m.any():
                continue
            xs, ys = self.sx(d.frames[m]), self.sy(self.to_disp(r, d.values[m]))
            dist = np.hypot(xs - pos.x(), ys - pos.y())
            i = int(np.argmin(dist))
            if dist[i] <= best_d:
                best, best_d = (r, int(d.frames[m][i])), dist[i]
        return best

    def handle_at(self, pos: QPointF):
        for r, f, side, _k, h in self._handle_points():
            if math.hypot(h[0] - pos.x(), h[1] - pos.y()) <= HIT_PX:
                return r, f, side
        return None

    def nearest_editable(self, pos: QPointF) -> ChannelRef | None:
        f = self.fx(pos.x())
        best, best_d = None, 1e9
        for r in self._visible_refs():
            if not self.editable(r):
                continue
            d = self.shown(r)
            v = d.evaluate([f])[0] if d is not None and len(d) else np.nan
            dist = abs(float(self.sy(self.to_disp(r, v))) - pos.y()) if np.isfinite(v) else 1e8
            if dist < best_d:
                best, best_d = r, dist
        return best

    # ---------------------------------------------------------------- mouse

    def wheelEvent(self, e) -> None:
        steps = e.angleDelta().y() / 120.0
        if not steps:
            return
        k = 0.85 ** steps
        pos = e.position()
        mods = e.modifiers()
        if not (mods & Qt.ShiftModifier):
            f = self.fx(pos.x())
            self.x0, self.x1 = f + (self.x0 - f) * k, f + (self.x1 - f) * k
        if not (mods & Qt.ControlModifier):
            y = self.fy(pos.y())
            self.y0, self.y1 = y + (self.y0 - y) * k, y + (self.y1 - y) * k
        self.update()

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        b = e.button()
        alt = bool(e.modifiers() & Qt.AltModifier)
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        if b == Qt.MiddleButton:
            if ctrl:
                self._drag = {"kind": "scrub"}
                self.frame_requested.emit(int(round(self.fx(pos.x()))))
            else:
                self._drag = {"kind": "pan", "last": pos}
            return
        if b == Qt.RightButton:
            self._drag = {"kind": "zoom", "start": pos, "last": pos, "alt": alt,
                          "anchor": (self.fx(pos.x()), self.fy(pos.y()))}
            return
        if alt and b == Qt.LeftButton:
            self._drag = {"kind": "box", "start": pos, "pos": pos, "add": shift}
            return
        if b != Qt.LeftButton:
            return
        if pos.y() < RULER_H:
            self._drag = {"kind": "scrub"}
            self.frame_requested.emit(int(round(self.fx(pos.x()))))
            return
        if self.mode == "deviation":
            self.frame_requested.emit(int(round(self.fx(pos.x()))))
            return
        h = self.handle_at(pos)
        if h is not None:
            self._drag = {"kind": "handle", "ref": h[0], "frame": h[1], "side": h[2]}
            return
        if ctrl:
            hit = None if shift else self.key_at(pos)
            if hit is not None:
                r, f = hit
                cur = self.selected.get(r, set()) ^ {f}
                if cur:
                    self.selected[r] = cur
                else:
                    self.selected.pop(r, None)
                self.selection_changed.emit()
                self.update()
                return
            r = self.nearest_editable(pos)
            if r is not None:
                self.insert_at(r, int(round(self.fx(pos.x()))), float(self.from_disp(r, self.fy(pos.y()))))
            return
        hit = self.key_at(pos)
        if hit is not None:
            r, f = hit
            cur = self.selected.get(r, set())
            if shift:
                cur = cur ^ {f}
                self.selected[r] = cur
            elif f not in cur:
                self.selected = {r: {f}}
            self.selection_changed.emit()
            if f in self.selected.get(r, set()):
                self._drag = {"kind": "keys", "start": pos, "moved": False}
            self.update()
            return
        self._drag = {"kind": "box", "start": pos, "pos": pos, "add": shift}

    def mouseMoveEvent(self, e) -> None:
        if not self._drag:
            return
        pos = e.position()
        k = self._drag["kind"]
        if k == "pan":
            last = self._drag["last"]
            df = self.fx(last.x()) - self.fx(pos.x())
            dy = self.fy(last.y()) - self.fy(pos.y())
            self.x0 += df
            self.x1 += df
            self.y0 += dy
            self.y1 += dy
            self._drag["last"] = pos
        elif k == "zoom":
            last = self._drag["last"]
            fa, ya = self._drag["anchor"]
            kx = 0.99 ** (pos.x() - last.x())
            ky = 0.99 ** (last.y() - pos.y())
            self.x0, self.x1 = fa + (self.x0 - fa) * kx, fa + (self.x1 - fa) * kx
            self.y0, self.y1 = ya + (self.y0 - ya) * ky, ya + (self.y1 - ya) * ky
            self._drag["last"] = pos
        elif k == "scrub":
            self.frame_requested.emit(int(round(self.fx(pos.x()))))
        elif k == "box":
            self._drag["pos"] = pos
        elif k == "keys":
            self._drag_keys(pos, bool(e.modifiers() & Qt.ShiftModifier))
        elif k == "handle":
            self._drag_handle(pos)
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d = self._drag
        self._drag = None
        if not d:
            return
        if d["kind"] == "zoom":
            if (e.position() - d["start"]).manhattanLength() < HIT_PX and not d["alt"]:
                self.context_menu_requested.emit(e.globalPosition().toPoint())
        elif d["kind"] == "box" and self.mode == "deviation":
            self._pick_points(QRectF(d["start"], d["pos"]).normalized(), d["add"])
        elif d["kind"] == "box":
            self._box_select(QRectF(d["start"], d["pos"]).normalized(), d["add"])
        elif d["kind"] in ("keys", "handle") and self.override:
            label = {"keys": "Scale keys" if self.tool == "scale" else "Move keys", "handle": "Edit tangent"}
            changes = dict(self.override)
            new_sel = d.get("new_sel")
            res = commit(self.session, changes, label[d["kind"]])
            self.override = {}
            if new_sel is not None:
                self.selected = new_sel
            self.reload()
            self.edited.emit(res)
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and e.position().y() >= RULER_H:
            self.frame_selected()

    # ------------------------------------------------------------- editing

    def _drag_keys(self, pos: QPointF, constrain: bool) -> None:
        start = self._drag["start"]
        dxp, dyp = pos.x() - start.x(), pos.y() - start.y()
        if constrain:
            if abs(dxp) >= abs(dyp):
                dyp = 0.0
            else:
                dxp = 0.0
        self.override = {}
        new_sel: dict[ChannelRef, set[int]] = {}
        if self.tool == "scale":
            sx = math.exp(dxp / 150.0)
            sy = math.exp(-dyp / 150.0)
            for r, sel in self.selected.items():
                d = self.data.get(r)
                if d is None or not self.editable(r):
                    continue
                m = np.isin(d.frames, list(sel))
                pf = float(np.mean(d.frames[m])) if m.any() else 0.0
                pv = float(np.mean(d.values[m])) if m.any() else 0.0
                self.override[r], new_sel[r] = K.scale_keys(d, sel, sx, sy, pf, pv)
        else:
            dframe = int(round(self.fx(start.x() + dxp) - self.fx(start.x())))
            for r, sel in self.selected.items():
                d = self.data.get(r)
                if d is None or not self.editable(r):
                    continue
                dv = float(self.from_disp(r, self.fy(start.y() + dyp)) - self.from_disp(r, self.fy(start.y())))
                self.override[r], new_sel[r] = K.move_keys(d, sel, dframe, dv)
        self._drag["new_sel"] = new_sel

    def _drag_handle(self, pos: QPointF) -> None:
        r, f, side = self._drag["ref"], self._drag["frame"], self._drag["side"]
        d = self.data.get(r)
        if d is None:
            return
        i = np.nonzero(d.frames == f)[0]
        if not len(i):
            return
        kx, ky = float(self.sx(f)), float(self.sy(self.to_disp(r, d.values[i[0]])))
        dxp = pos.x() - kx
        if side == 0:
            dxp = min(dxp, -1.0)
        else:
            dxp = max(dxp, 1.0)
        a, _ = self._xf.get(r, (1.0, 0.0))
        rect = self._plot_rect()
        dframes = dxp / rect.width() * (self.x1 - self.x0)
        dvalue = -(pos.y() - ky) / rect.height() * (self.y1 - self.y0) / a
        self.override = {r: K.set_slope(d, f, dvalue / dframes, side)}

    def _box_select(self, rect: QRectF, add: bool) -> None:
        if not add:
            self.selected = {}
        for r in self._visible_refs():
            d = self.shown(r)
            if d is None or not self.editable(r) or not len(d):
                continue
            xs, ys = self.sx(d.frames), self.sy(self.to_disp(r, d.values))
            m = (xs >= rect.left()) & (xs <= rect.right()) & (ys >= rect.top()) & (ys <= rect.bottom())
            if m.any():
                self.selected.setdefault(r, set()).update(int(f) for f in d.frames[m])
        self.selection_changed.emit()

    def _points_in_rect(self, rect: QRectF) -> list[str]:
        is_click = max(rect.width(), rect.height()) < HIT_PX
        cx, cy = rect.center().x(), rect.center().y()
        if is_click:
            rect = rect.adjusted(-HIT_PX, -HIT_PX, HIT_PX, HIT_PX)
        hits: list[tuple[float, str]] = []
        for r in self._visible_refs():
            d = self.shown(r)
            if d is None or not len(d):
                continue
            xs, ys = self.sx(d.frames), self.sy(self.to_disp(r, d.values))
            # look between the frames too, so a steep or stretched curve is not missed
            fine = np.linspace(rect.left(), rect.right(), 16)
            fine = fine[(fine >= xs[0]) & (fine <= xs[-1])]
            yf = np.interp(fine, xs, ys)
            m = (xs >= rect.left()) & (xs <= rect.right()) & (ys >= rect.top()) & (ys <= rect.bottom())
            if m.any() or ((yf >= rect.top()) & (yf <= rect.bottom())).any():
                if is_click:
                    d_pts = float(np.hypot(xs - cx, ys - cy).min())
                    y_here = float(np.interp(cx, xs, ys)) if xs[0] <= cx <= xs[-1] else float("inf")
                    hits.append((min(d_pts, abs(y_here - cy)), r.node_id))
                else:
                    hits.append((0.0, r.node_id))
        if is_click and hits:
            best = min(hits, key=lambda x: x[0])
            return [best[1]]
        return list(dict.fromkeys(nid for _d, nid in hits))

    def _pick_points(self, rect: QRectF, add: bool) -> None:
        """Points whose deviation curve passes through the box (a click picks the nearest one)."""
        self.points_picked.emit(self._points_in_rect(rect), add)

    def insert_at(self, r: ChannelRef, frame: int, value: float | None) -> None:
        from rexjaw.core.curves.channels import empty_data, static_value

        d = self.data.get(r)
        if d is None:
            d = empty_data(r)
            if value is None:
                value = static_value(self.session.project, r, frame)
        res = commit(self.session, {r: K.insert_key(d, frame, value)}, "Insert key")
        self.selected = {r: {int(frame)}}
        self.reload()
        self.edited.emit(res)
