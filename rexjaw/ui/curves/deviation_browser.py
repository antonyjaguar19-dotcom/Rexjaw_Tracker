"""The Deviation Browser, as 3DEqualizer's: a graph of the solve deviation of
the points of the current point group, tracked in the current camera, with
the (green) average deviation curve of the group and, on request, the weight
curve of each point.

Menus (in the panel header, 3DE's names and order):

    Deviation Browser   Reset View
                        Show Point Deviation Curves > None / Selected Points Only /
                            Active Points Only / Non-Hidden Points Only / All Points
                        Show Point Weight Curves > None / Selected Points Only / All Points
                        Show Average Deviation Curve
                        Show Deviation Value
                        Recalculate Point Deviation..., Reset Deviation Curves... (orange)
    Edit                Delete CVs, Set CVs to > Smooth / Broken / Linear,
                        Flatten Tangents, Smooth Tangents
                        (on the weight curves of points whose weighting is
                        "Dynamic", i.e. the keyframed curve is on)
                        Edit Curve Keys... (orange)
    Options             Synchronize With Other Panes,
                        View All (toggle: always keep the whole graph in view)
    Config              Add Horizontal Pane, Add Vertical Pane
    Find                Point Max Deviation (orange)

The orange entries are 3DE's bundled scripts; RexJaw does them in its own code.

Mouse: wheel zooms, middle drag pans, right drag zooms, left click / drag
sets the frame (or, on a dynamic weight curve, selects and moves its CVs;
Ctrl+click adds one), Alt + left drag selects the points whose deviation or
weight curve runs through the box (Shift: add). "View All" sits at the
bottom right; the number above it is the group's average deviation over the
shot, the one next to the yellow frame cursor that of the current frame.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QToolButton, QWidget

from rexjaw.core.curves import edit
from rexjaw.core.curves import keys as K
from rexjaw.core.curves import tangents as tg
from rexjaw.core.curves.channels import ERROR, WEIGHT, WKEY, ChannelRef, CommitResult, error_channel
from rexjaw.core.scene import Point
from rexjaw.ui import theme
from rexjaw.ui.curves.curve_view import HIT_PX, CurveView, nice_step

POINT_CURVES = ("none", "selected", "active", "non_hidden", "all")
POINT_CURVE_LABELS = {"none": "None", "selected": "Selected Points Only", "active": "Active Points Only",
                      "non_hidden": "Non-Hidden Points Only", "all": "All Points"}
WEIGHT_CURVES = ("none", "selected", "all")
WEIGHT_CURVE_LABELS = {"none": "None", "selected": "Selected Points Only", "all": "All Points"}

CURSOR = QColor("#ffd200")          # 3DE's yellow frame cursor
AVERAGE = QColor("#4fd65a")         # the green average deviation curve
LEFT, BOTTOM, TOP, RIGHT = 46, 22, 10, 70     # margins of the graph (labels, View All)
DEFAULT_SPAN = 0.10                 # an empty browser shows 0.00 .. 0.10 px, as 3DE


def _italic(size: float) -> QFont:
    """3DE's italic graph lettering; upright in the RexJaw look."""
    f = theme.ui_font(size)
    f.setItalic(not theme.modern())
    return f


def _cursor() -> QColor:
    """The frame cursor and its value: 3DE's yellow, the accent in the RexJaw look."""
    return QColor(theme.ACCENT) if theme.modern() else CURSOR


class DeviationView(CurveView):
    """The graph. ``deviation_refs`` are err: channels (drawn in the point's
    colour); ``refs`` are weight channels: ``wkey:`` (dynamic, editable) or
    ``weight:`` (the resulting weight, read-only)."""

    range_changed = Signal()

    def __init__(self, session, parent=None):
        super().__init__(session, parent)
        self.setProperty("hotkey_scope", "deviation")
        self.mode = "normal"                 # one scale for every curve
        self._bg: QPixmap | None = None      # every curve drawn once; playback only moves the cursor
        self.selected_points: set[str] = set()
        self.average: tuple[np.ndarray, np.ndarray] | None = None
        self.show_average = True
        self.show_value = True
        self.shot_range: tuple[int, int] | None = None
        self.y0, self.y1 = 0.0, DEFAULT_SPAN

    # ------------------------------------------------------------ mapping

    def _visible_refs(self) -> list[ChannelRef]:
        return [r for r in list(self.deviation_refs) + list(self.refs) if r in self.data]

    def _plot_rect(self) -> QRectF:
        return QRectF(LEFT, TOP, max(1, self.width() - LEFT - RIGHT), max(1, self.height() - TOP - BOTTOM))

    def sx(self, f):
        r = self._plot_rect()
        return r.left() + (np.asarray(f, np.float64) - self.x0) / (self.x1 - self.x0) * r.width()

    def fx(self, px: float) -> float:
        r = self._plot_rect()
        return self.x0 + (px - r.left()) / r.width() * (self.x1 - self.x0)

    def editable(self, r: ChannelRef) -> bool:
        return r.channel.startswith(WKEY) and super().editable(r)

    def _pen(self, r: ChannelRef, ghost: bool = False) -> QPen:
        col = self.point_color(r)
        if ghost:
            col.setAlpha(70)
        pen = QPen(col, 1.0 if ghost else 1.4)
        if not r.channel.startswith(ERROR):
            pen.setStyle(Qt.SolidLine if self.editable(r) else Qt.DashDotLine)
        return pen

    def point_color(self, r: ChannelRef) -> QColor:
        pt = self.session.project.try_find(r.node_id)
        col = QColor(getattr(pt, "color", "#cccccc"))
        if r.node_id in self.selected_points:
            col = col.lighter(130)
        return col

    # ------------------------------------------------------------ framing

    def frame_all(self) -> None:
        """View All: the whole graph (deviation, weight and average curves)."""
        fs, ys = [], []
        for r in self._visible_refs():
            d = self.shown(r)
            if d is not None and len(d):
                fs.append(d.frames)
                ys.append(d.values[np.isfinite(d.values)])
        if self.average is not None and self.show_average:
            fs.append(self.average[0])
            ys.append(self.average[1])
        if not fs:
            self.reset_view()
            return
        fa = np.concatenate(fs)
        f0, f1 = float(fa.min()), float(fa.max())
        if self.shot_range is not None:
            f0, f1 = min(f0, self.shot_range[0]), max(f1, self.shot_range[1])
        if f1 - f0 < 1:
            f0, f1 = f0 - 1, f1 + 1
        ya = np.concatenate(ys) if ys else np.zeros(0)
        top = float(ya.max()) if len(ya) else DEFAULT_SPAN
        top = top * 1.05 if top > 0 else DEFAULT_SPAN
        self.x0, self.x1 = f0, f1
        self.y0, self.y1 = 0.0, top
        self._fitted = True
        self.range_changed.emit()
        self.update()

    def reset_view(self) -> None:
        """Reset View: the shot's frames, 0.00 .. 0.10 px."""
        a, b = self.shot_range or (1, 100)
        self.x0, self.x1 = float(a), float(max(b, a + 1))
        self.y0, self.y1 = 0.0, DEFAULT_SPAN
        self._fitted = True
        self.range_changed.emit()
        self.update()

    def set_x_range(self, x0: float, x1: float) -> None:
        if (x0, x1) != (self.x0, self.x1):
            self.x0, self.x1 = x0, x1
            self.update()

    def reload(self) -> None:
        fitted = self._fitted
        self._fitted = True                  # CurveView.reload frames once; the browser decides itself
        super().reload()
        self._fitted = fitted

    # ------------------------------------------------------------ drawing

    def update(self, *a) -> None:
        self._bg = None                      # anything but the frame changed: draw the curves again
        super().update(*a)

    def set_frame(self, f: int) -> None:
        self.frame = int(f)
        QWidget.update(self)                 # the curves stay; only the cursor moves

    def paintEvent(self, _e) -> None:
        dpr = self.devicePixelRatioF()
        size = self.size() * dpr
        if self._bg is None or self._bg.size() != size:
            pm = QPixmap(size)
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.transparent)
            bp = QPainter(pm)
            self._paint_curves(bp)
            bp.end()
            self._bg = pm
        p = QPainter(self)
        p.drawPixmap(0, 0, self._bg)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = self._plot_rect()                 # transforms were set when the curves were drawn
        self._draw_cursor(p, rect)
        if self._drag and self._drag.get("kind") == "box":
            p.setPen(QPen(QColor(theme.ACCENT), 1, Qt.DashLine))
            p.setBrush(QColor(235, 235, 228, 30))
            p.drawRect(QRectF(self._drag["start"], self._drag["pos"]).normalized())
        p.end()

    def _paint_curves(self, p: QPainter) -> None:
        theme.paint_well(p, self.rect())
        p.setRenderHint(QPainter.Antialiasing, True)
        self._update_transforms()
        rect = self._plot_rect()
        self._draw_axes(p, rect)
        p.save()
        p.setClipRect(rect.adjusted(-1, -1, 1, 1))
        for r in self.deviation_refs:
            d = self.data.get(r)
            if d is None:
                continue
            pen = self._pen(r)
            if r.node_id in self.selected_points:
                pen.setWidthF(2.2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(self._curve_path(r, d))
        for r in self.refs:
            if r in self.data:
                self._draw_channel(p, r)
        self._draw_handles(p)
        if self.show_average and self.average is not None and len(self.average[0]):
            f, v = self.average
            p.setPen(QPen(AVERAGE, 2.0))
            pts = [QPointF(float(a), float(b)) for a, b in zip(self.sx(f), self.sy(v))]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        p.restore()

    def _draw_axes(self, p: QPainter, rect: QRectF) -> None:
        p.setFont(_italic(8))
        label = QColor(theme.MUTED)
        grid = QColor(85, 86, 84)
        p.setPen(QPen(QColor(25, 26, 25), 1, Qt.DotLine))
        p.drawRect(rect)
        step = nice_step(self.y1 - self.y0, rect.height(), 40)
        decimals = max(2, min(6, -int(math.floor(math.log10(step))) if step < 1 else 0))
        y = math.ceil(self.y0 / step) * step
        while y <= self.y1 + step * 1e-6:
            py = float(self.sy(y))
            p.setPen(QPen(grid, 1, Qt.DotLine))
            p.drawLine(QPointF(rect.left(), py), QPointF(rect.right(), py))
            p.setPen(label)
            p.drawText(QRectF(0, py - 8, LEFT - 4, 16), Qt.AlignRight | Qt.AlignVCenter, f"{y:.{decimals}f}")
            y += step
        fstep = max(1.0, nice_step(self.x1 - self.x0, rect.width(), 70))
        f = math.ceil(self.x0 / fstep) * fstep
        while f <= self.x1:
            x = float(self.sx(f))
            p.setPen(label)
            p.drawText(QPointF(x + 2, rect.bottom() + 15), f"{int(f)}")
            f += fstep
        if self.average is not None and len(self.average[1]):
            total = float(np.mean(self.average[1]))
        else:
            total = 0.0
        p.setPen(label)
        p.drawText(QRectF(rect.right() + 2, rect.bottom() - 30, RIGHT - 4, 14), Qt.AlignLeft | Qt.AlignVCenter,
                   f"{total:.4f}")             # the group's average over the shot, above View All

    def frame_value(self) -> float | None:
        """Average deviation at the current frame."""
        if self.average is None:
            return None
        f, v = self.average
        i = np.nonzero(f == self.frame)[0]
        return float(v[i[0]]) if len(i) else None

    def _draw_cursor(self, p: QPainter, rect: QRectF) -> None:
        x = float(self.sx(self.frame))
        if not rect.left() - 1 <= x <= rect.right() + 1:
            return
        p.setPen(QPen(_cursor(), 1))
        p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        if self.show_value:
            v = self.frame_value()
            if v is not None:
                p.setFont(_italic(9))
                text = f"{v:.4f}"
                w = p.fontMetrics().horizontalAdvance(text)
                p.setPen(_cursor())
                p.drawText(QPointF(x - w - 4, rect.top() + 14), text)

    # -------------------------------------------------------------- mouse

    def wheelEvent(self, e) -> None:
        super().wheelEvent(e)
        self.range_changed.emit()

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        mods = e.modifiers()
        if e.button() == Qt.LeftButton and mods & Qt.AltModifier:
            self._drag = {"kind": "box", "start": pos, "pos": pos,
                          "add": bool(mods & (Qt.ShiftModifier | Qt.ControlModifier)),
                          "pick": True}
            return
        if e.button() == Qt.LeftButton and not (mods & Qt.ControlModifier):
            hit = self.key_at(pos) or self.handle_at(pos)
            if hit is None and not (mods & Qt.ShiftModifier and self.selected):
                if self.selected and not (mods & Qt.ShiftModifier):
                    self.clear_selection()
                self._drag = {"kind": "scrub"}               # 3DE: click / drag sets the frame
                self.frame_requested.emit(int(round(self.fx(pos.x()))))
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        super().mouseMoveEvent(e)
        if self._drag and self._drag.get("kind") in ("pan", "zoom"):
            self.range_changed.emit()

    def mouseReleaseEvent(self, e) -> None:
        d = self._drag
        if d and d.get("pick"):
            self._drag = None
            rect = QRectF(d["start"], d["pos"]).normalized()
            is_click = (d["pos"] - d["start"]).manhattanLength() < HIT_PX
            if is_click and d["add"]:
                hit_ids = self._points_in_rect(rect)
                parent = self.parent()
                win = getattr(parent, "window", None)
                browser = getattr(win, "browser", None) if win is not None else None
                if browser is not None and hit_ids:
                    cur = list(browser.selected_ids())
                    hset = set(hit_ids)
                    if any(i in cur for i in hit_ids):
                        browser.select([i for i in cur if i not in hset])
                        self.update()
                        return
            self._pick_points(rect, d["add"])
            self.update()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.frame_all()


class DeviationBrowser(QWidget):
    """The panel: the graph and its "View All" button. ``window`` gives the
    current camera, point group, selection and frame (None in tests that drive
    it directly: set ``camera_id`` / ``group_id`` / ``selection``)."""

    status = Signal(str)
    points_picked = Signal(list, bool)

    def __init__(self, session, window=None, parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "deviation")
        self.session = session
        self.window = window
        self.point_curves = "all"
        self.weight_curves = "none"
        self.auto_view_all = False
        self.sync_panes = False
        self.camera_id: str | None = None
        self.group_id: str | None = None
        self.selection: list[str] = []
        self.view = DeviationView(session, self)
        self.view.points_picked.connect(self.points_picked)
        self.b_view_all = QToolButton(self)
        self.b_view_all.setText("View All")
        self.b_view_all.setObjectName("deviationViewAll")
        self.b_view_all.setFont(_italic(10))
        self._look = theme.variant
        self.b_view_all.setToolTip("Scale and move the display so the whole graph is visible")
        self.b_view_all.clicked.connect(self.view_all)
        self._dirty = True
        self._sync_last: tuple | None = None
        self._sync_timer = QTimer(self)
        self._sync_timer.setInterval(120)
        self._sync_timer.timeout.connect(self._sync_step)
        self.view.range_changed.connect(self._sync_step)
        session.subscribe(self._changed)

    # ------------------------------------------------------------- layout

    def resizeEvent(self, e) -> None:
        self.view.setGeometry(self.rect())
        s = self.b_view_all.sizeHint()
        self.b_view_all.setGeometry(self.width() - s.width() - 4, self.height() - s.height() - 3, s.width(), s.height())
        self.b_view_all.raise_()
        super().resizeEvent(e)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self._dirty:
            self.refresh()

    def changeEvent(self, e) -> None:
        """A new look (theme.apply restyles every widget): View All follows it."""
        super().changeEvent(e)
        if e.type() == QEvent.StyleChange and getattr(self, "_look", theme.variant) != theme.variant:
            self._look = theme.variant
            self.b_view_all.setFont(_italic(10))
            self.view.update()

    # -------------------------------------------------------------- state

    def camera(self):
        p = self.session.project
        if self.window is not None and hasattr(self.window, "active_camera"):
            cam = self.window.active_camera()
            if cam is not None:
                return cam
        cam = p.try_find(self.camera_id) if self.camera_id else None
        return cam or (p.cameras[0] if p.cameras else None)

    def selected_ids(self) -> list[str]:
        if self.window is not None and hasattr(self.window, "browser"):
            return list(self.window.browser.selected_ids())
        return list(self.selection)

    def group(self):
        """3DE's current point group: that of the selection, else the camera's group."""
        p = self.session.project
        g = p.try_find(self.group_id) if self.group_id else None
        if g is not None:
            return g
        for nid in self.selected_ids():
            n = p.try_find(nid)
            if n is None:
                continue
            if getattr(n, "KIND", "") == "group":
                return n
            if isinstance(n, Point):
                return p.group_of(n.id)
        return next((g for g in p.groups if g.kind == "camera"), p.groups[0] if p.groups else None)

    def _points(self, which: str, cam) -> list[Point]:
        from rexjaw.core.track import data as TD
        from rexjaw.core.track.weights import excluded

        g = self.group()
        if g is None or cam is None or which == "none":
            return []
        pts = [pt for pt in g.points if cam.id in pt.tracks or cam.id in pt.errors]
        if which == "selected":
            sel = set(self.selected_ids())
            return [pt for pt in pts if pt.id in sel]
        if which == "active":
            return [pt for pt in pts if not excluded(pt)]
        if which == "non_hidden":
            return [pt for pt in pts if not TD.is_hidden(self.session.project, pt.id)]
        return pts

    def _changed(self) -> None:
        if self.isVisible():
            self.refresh()
        else:
            self._dirty = True

    def refresh(self) -> None:
        """Re-read the curves for the current camera, point group and options."""
        from rexjaw.core.track.weights import settings

        self._dirty = False
        v = self.view
        cam = self.camera()
        v.selected_points = set(self.selected_ids())
        if cam is None:
            v.deviation_refs, v.average, v.shot_range = [], None, None
            v.set_channels([])
            return
        v.shot_range = self._shot_range(cam)
        v.deviation_refs = [ChannelRef(pt.id, error_channel(cam.id))
                            for pt in self._points(self.point_curves, cam) if cam.id in pt.errors]
        wrefs = []
        for pt in self._points(self.weight_curves, cam):
            if cam.id not in pt.tracks:
                continue
            dynamic = settings(pt, cam.id).curve
            wrefs.append(ChannelRef(pt.id, (WKEY if dynamic else WEIGHT) + cam.id))
        v.average = self._average(cam)
        v.set_channels(wrefs)                     # reloads every channel
        if self.auto_view_all or not v._fitted:
            v.frame_all()
        v.update()

    def _shot_range(self, cam) -> tuple[int, int] | None:
        """Frames tracked in the camera, else its footage range."""
        frames = [t.frames for pt in self.session.project.points() for t in [pt.tracks.get(cam.id)]
                  if t is not None and len(t.frames)]
        if frames:
            fa = np.concatenate(frames)
            return int(fa.min()), int(fa.max())
        a, b = getattr(cam, "first_frame", None), getattr(cam, "last_frame", None)
        if a is not None and b is not None and b >= a:
            return int(a), int(b)
        return None

    def _average(self, cam):
        """Average deviation per frame of every point of the group on the camera (3DE's green curve)."""
        g = self.group()
        if g is None:
            return None
        tot: dict[int, list[float]] = {}
        for pt in g.points:
            c = pt.errors.get(cam.id)
            if c is None:
                continue
            for f, val in zip(c.frames, c.values):
                if np.isfinite(val):
                    tot.setdefault(int(f), []).append(float(val))
        if not tot:
            return None
        fr = np.array(sorted(tot))
        return fr, np.array([sum(tot[int(f)]) / len(tot[int(f)]) for f in fr])

    def set_frame(self, f: int) -> None:
        self.view.set_frame(f)

    # ------------------------------------------------------------ options

    def set_point_curves(self, which: str) -> None:
        assert which in POINT_CURVES
        self.point_curves = which
        self.refresh()

    def set_weight_curves(self, which: str) -> None:
        assert which in WEIGHT_CURVES
        self.weight_curves = which
        self.refresh()

    def set_show_average(self, on: bool) -> None:
        self.view.show_average = bool(on)
        self.view.update()

    def set_show_value(self, on: bool) -> None:
        self.view.show_value = bool(on)
        self.view.update()

    def set_auto_view_all(self, on: bool) -> None:
        self.auto_view_all = bool(on)
        if on:
            self.view.frame_all()

    def set_sync_panes(self, on: bool) -> None:
        self.sync_panes = bool(on)
        self._sync_last = None
        if on:
            self._sync_timer.start()
            self._sync_step()
        else:
            self._sync_timer.stop()

    def view_all(self) -> None:
        self.view.frame_all()

    def reset_view(self) -> None:
        self.view.reset_view()

    # --------------------------------------------- Synchronize With Other Panes

    def _panes(self) -> list:
        """Other views whose frame range follows: Curve Editor, Timeline Editor."""
        out = []
        curves = getattr(self.window, "curves", None) if self.window is not None else None
        if curves is not None:
            out.append(curves.graph.view)
            if getattr(curves, "timeline", None) is not None:
                out.append(curves.timeline)
        return out

    def _sync_step(self) -> None:
        """The pane whose frame range changed last gives it to the others."""
        if not self.sync_panes:
            return
        panes = [self.view] + self._panes()
        ranges = [(float(w.x0), float(w.x1)) for w in panes]
        if self._sync_last is None:
            src = ranges[0]
        else:
            moved = [r for r in ranges if r != self._sync_last]
            if not moved:
                return
            src = ranges[0] if ranges[0] != self._sync_last else moved[0]
        for w, r in zip(panes, ranges):
            if r != src:
                w.x0, w.x1 = src
                target = getattr(w, "canvas", w)
                target.update()
        self._sync_last = src

    # --------------------------------------------------------------- edit

    def _weight_selection(self) -> dict:
        return {r: s for r, s in self.view.selection().items() if r.channel.startswith(WKEY)}

    def _edit(self, label: str, fn) -> CommitResult:
        sel = self._weight_selection()
        if not sel:
            self.status.emit(f"{label}: select CVs of a dynamic weight curve first")
            return CommitResult()
        res = edit.run(self.session, list(sel), lambda r, d: fn(d, sel[r]), label)
        self.view.reload()
        return res

    def delete_cvs(self) -> CommitResult:
        res = self._edit("Delete CVs", lambda d, s: K.delete_keys(d, s))
        self.view.selected = {}
        self.view.update()
        return res

    def set_cvs(self, mode: str) -> CommitResult:
        """Set CVs to Smooth (joined tangents, current direction kept), Broken or Linear."""
        if mode == "smooth":
            return self._edit("Set CVs to smooth", _join_tangents)
        return self._edit(f"Set CVs to {mode}", lambda d, s: K.set_tangent(d, s, mode))

    def flatten_tangents(self) -> CommitResult:
        return self._edit("Flatten tangents", lambda d, s: K.set_tangent(d, s, "flat"))

    def smooth_tangents(self) -> CommitResult:
        """Tangents oriented from the neighbouring CVs so the curve runs smoothly."""
        return self._edit("Smooth tangents", lambda d, s: K.set_tangent(d, s, "smooth"))

    # ------------------------------------------------------------ scripts

    def recalc_deviation(self) -> int:
        cmds = recalc_deviation_cmds(self.session.project)
        if cmds:
            self.session.batch("Recalculate point deviation", cmds)
        self.status.emit(f"Recalculated the deviation of {len(cmds)} point(s)" if cmds
                         else "No solved point on a solved camera: nothing to recalculate")
        self.refresh()
        return len(cmds)

    def reset_deviation(self) -> int:
        cmds = reset_deviation_cmds(self.session.project)
        if cmds:
            self.session.batch("Reset deviation curves", cmds)
        self.refresh()
        return len(cmds)

    def find_max(self):
        """Find > Point Max Deviation: select the point with the largest
        deviation (of the points shown) and go to that frame."""
        cam = self.camera()
        pts = self._points(self.point_curves if self.point_curves != "none" else "all", cam)
        hit = max_deviation(pts, cam.id) if cam is not None else None
        if hit is None:
            self.status.emit("No deviation curve to search")
            return None
        p, f, v = hit
        if self.window is not None:
            self.window.browser.select([p.id])
            self.window.playback.seek(f)
        self.status.emit(f"Max deviation: {p.name}, frame {f}, {v:.4f} px")
        return hit

    def set_key_values(self, values: dict) -> CommitResult:
        """Edit Curve Keys: {(ref, frame): value} on dynamic weight curves."""
        refs = {r for r, _f in values}

        def fn(r, d):
            out = d.copy()
            for (rr, f), v in values.items():
                if rr == r:
                    m = out.frames == f
                    out.values[m] = float(v)
            return out
        res = edit.run(self.session, list(refs), fn, "Edit curve keys")
        self.view.reload()
        return res

    def edit_keys(self) -> None:
        """Edit Curve Keys...: the selected CVs of the weight curves, as numbers."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem, QVBoxLayout

        sel = self._weight_selection()
        rows = [(r, f) for r, frames in sel.items() for f in sorted(frames)]
        if not rows:
            self.status.emit("Edit Curve Keys: select CVs of a dynamic weight curve first")
            return
        proj = self.session.project
        dlg = QDialog(self)
        dlg.setWindowTitle("Edit Curve Keys")
        lay = QVBoxLayout(dlg)
        tab = QTableWidget(len(rows), 3)
        tab.setHorizontalHeaderLabels(["Point", "Frame", "Value"])
        for i, (r, f) in enumerate(rows):
            node = proj.try_find(r.node_id)
            cur = self.view.data.get(r) if hasattr(self.view, "data") else None
            val = ""
            if cur is not None:
                m = cur.frames == f
                val = f"{float(cur.values[m][0]):.4f}" if m.any() else ""
            for c, text in enumerate((getattr(node, "name", r.node_id), str(f), val)):
                it = QTableWidgetItem(text)
                if c < 2:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                tab.setItem(i, c, it)
        lay.addWidget(tab)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        dlg.resize(360, 120 + 26 * min(len(rows), 12))
        if dlg.exec() != QDialog.Accepted:
            return
        values = {}
        for i, (r, f) in enumerate(rows):
            try:
                values[(r, f)] = float(tab.item(i, 2).text())
            except (TypeError, ValueError):
                continue
        if values:
            self.set_key_values(values)


def recalc_deviation_cmds(project) -> list:
    """Recalculate Point Deviation: each solved point's deviation curve on every
    solved camera, from the current camera and point values (no solve)."""
    from rexjaw.core.commands import SetData
    from rexjaw.core.geometry import xform as X
    from rexjaw.core.scene import Curve

    new: dict[str, dict] = {}
    pts = [p for p in project.points() if p.solved]
    for cam in project.cameras:
        if not X.has_motion(cam):
            continue
        rows: dict[str, tuple[list, list]] = {}
        frames = sorted({int(f) for p in pts for t in [p.tracks.get(cam.id)] if t is not None
                         for f in t.frames[t.valid]})
        for f in frames:
            here = [(p, p.tracks[cam.id].at(f)) for p in pts if cam.id in p.tracks]
            here = [(p, xy) for p, xy in here if xy is not None]
            if not here:
                continue
            view = X.camera_view(project, cam, f)
            world = np.array([X.point_world(project, p, f) for p, _ in here])
            uv, front = view.project(world)
            for (p, xy), q, ok in zip(here, uv, front):
                if ok and np.all(np.isfinite(q)):
                    r = rows.setdefault(p.id, ([], []))
                    r[0].append(f)
                    r[1].append(float(np.hypot(q[0] - xy[0], q[1] - xy[1])))
        for pid, (fr, val) in rows.items():
            new.setdefault(pid, {})[cam.id] = Curve(np.array(fr), np.array(val), "linear")
    cmds = []
    for p in pts:
        errs = {k: v for k, v in p.errors.items()
                if project.try_find(k) is not None and not X.has_motion(project.try_find(k))}
        errs.update(new.get(p.id, {}))
        if errs != p.errors:
            cmds.append(SetData(p.id, "errors", errs, "Recalculate point deviation"))
    return cmds


def reset_deviation_cmds(project) -> list:
    """Reset Deviation Curves: every point's deviation curves removed."""
    from rexjaw.core.commands import SetData

    return [SetData(p.id, "errors", {}, "Reset deviation curves") for p in project.points() if p.errors]


def max_deviation(points, camera_id: str):
    """(point, frame, deviation) of the largest deviation, or None."""
    best = None
    for p in points:
        c = p.errors.get(camera_id)
        if c is None or not len(c):
            continue
        v = np.where(np.isfinite(c.values), c.values, -np.inf)
        i = int(np.argmax(v))
        if np.isfinite(v[i]) and (best is None or v[i] > best[2]):
            best = (p, int(c.frames[i]), float(v[i]))
    return best


def _join_tangents(d, sel):
    """3DE's "Set CVs to Smooth": each selected CV gets one tangent (the mean
    of its in and out slope), so the curve is smooth there."""
    f, v = d.frames, d.values
    if not len(f):
        return d.copy()
    s_in, s_out = tg.key_slopes(f, v, d.full_tangents(), d.full_slopes(), d.interp)
    out = K.set_tangent(d, sel, "smooth")
    m = np.isin(out.frames, list(sel))
    slopes = out.full_slopes().copy()
    mean = (np.asarray(s_in) + np.asarray(s_out)) / 2
    slopes[m, 0] = slopes[m, 1] = mean[m]
    out.slopes = slopes
    return out


__all__ = ["DeviationBrowser", "DeviationView", "POINT_CURVES", "WEIGHT_CURVES", "HIT_PX"]
