"""Timeline dock: frame ruler, playback and solve ranges, witness cameras and
per-point lifespan bars for the active camera.

Rows, top to bottom
  Frames     ruler. Click or drag to set the current frame. Drag the In / Out
             markers to set the playback range; Shift+drag draws a new one.
             Ticks under the numbers mark the keys of the channels shown in the
             graph editor and the keyed frames of the selected points.
  Solve      the solve range (Project.extra["solve_range"]). Drag an end to
             move it, drag the middle to slide it; double-click clears it
             (whole shot). Ctrl+drag draws a new one.
  Witness    one row per other camera, placed by its sync offset (shot frame =
             camera frame + frame_offset). Drag a bar to change the offset.
  Points     one row per point tracked in the active camera: green valid,
             red invalid, yellow tick = key, empty = not tracked. Left-drag
             makes frames valid, right-drag (or Ctrl+left) makes them invalid;
             only frames that have a position change. Click a name to select
             the point (Shift adds).

Wheel zooms the frames, middle-drag pans, double-click on the ruler fits the
camera range. Every drag is one undo step. Locked tracks ("track2d") are drawn
hatched and refuse valid/invalid edits.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QScrollBar, QWidget

from rexjaw.core.curves import keys as K
from rexjaw.core.curves.channels import ChannelRef, commit, is_locked, read, track_channel
from rexjaw.core.curves.ranges import has_solve_range, set_solve_range_cmd, solve_range
from rexjaw.core.scene import Camera
from rexjaw.ui import theme
from rexjaw.ui.curves.curve_view import nice_step

LABEL_W = 120
RULER_H = 26
ROW_H = 14
GRAB_PX = 5
# a light bar is the shot, dark on it is tracked, blue is ended (invalid), yellow a key
UNTRACKED = QColor(176, 177, 171)
VALID = QColor(92, 104, 112)
INVALID = QColor(74, 122, 178)
KEYED = QColor(240, 207, 74)
SOLVE = QColor(150, 168, 150)
# the RexJaw look: dark rows, tracked frames in muted teal
_MODERN = dict(UNTRACKED=QColor(44, 49, 57), VALID=QColor(48, 126, 118), INVALID=QColor(74, 104, 160),
               SOLVE=QColor(98, 150, 120), SHOT=QColor(26, 29, 34))


def _col(name: str) -> QColor:
    return _MODERN[name] if theme.modern() else globals()[name]


class TimelineCanvas(QWidget):
    def __init__(self, timeline: "Timeline"):
        super().__init__(timeline)
        self.tl = timeline
        self.setMouseTracking(True)
        self.setMinimumHeight(RULER_H + 3 * ROW_H)
        self._drag: dict | None = None
        self._band: tuple[float, float, float, float] | None = None

    # ------------------------------------------------------------- mapping

    def sx(self, f) -> np.ndarray:
        tl = self.tl
        w = max(1, self.width() - LABEL_W)
        return LABEL_W + (np.asarray(f, np.float64) - tl.x0) / (tl.x1 - tl.x0) * w

    def fx(self, px: float) -> float:
        tl = self.tl
        w = max(1, self.width() - LABEL_W)
        return tl.x0 + (px - LABEL_W) / w * (tl.x1 - tl.x0)

    def frame_at(self, px: float) -> int:
        return int(round(self.fx(px)))

    def rows(self) -> list[tuple[str, object, float]]:
        """(kind, payload, top y) of each row below the ruler."""
        out = []
        y = RULER_H
        out.append(("solve", None, y))
        y += ROW_H + 2
        for cam in self.tl.witness_cameras():
            out.append(("witness", cam, y))
            y += ROW_H
        y += 2
        pts = self.tl.points()
        first = self.tl.scroll.value()
        for p in pts[first:]:
            if y > self.height():
                break
            out.append(("point", p, y))
            y += ROW_H
        return out

    # --------------------------------------------------------------- paint

    def paintEvent(self, _e) -> None:
        tl = self.tl
        p = QPainter(self)
        theme.paint_well(p, self.rect())
        p.setFont(QFont(self.font().family(), 8))
        fm = p.fontMetrics()
        w = self.width()
        cam = tl.camera()
        # shot range shading
        if cam is not None:
            a, b = self.sx(cam.first_frame - 0.5), self.sx(cam.last_frame + 0.5)
            p.fillRect(QRectF(a, RULER_H, b - a, self.height()), _MODERN["SHOT"] if theme.modern() else QColor(43, 44, 43))
        # ruler
        p.fillRect(QRectF(0, 0, w, RULER_H), QColor(theme.PANEL))
        pin, pout = tl.window.playback.first, tl.window.playback.last
        a, b = self.sx(pin - 0.5), self.sx(pout + 0.5)
        p.fillRect(QRectF(a, 0, b - a, RULER_H), QColor(235, 235, 228, 45))
        p.setPen(QColor(theme.MUTED))
        step = max(1.0, nice_step(tl.x1 - tl.x0, w - LABEL_W, 60))
        f = np.ceil(tl.x0 / step) * step
        while f <= tl.x1:
            x = float(self.sx(f))
            if x >= LABEL_W:
                p.drawLine(QPointF(x, RULER_H - 6), QPointF(x, RULER_H))
                p.drawText(QPointF(x + 2, 11), str(int(f)))
            f += step
        for fr, label in ((pin, "In"), (pout, "Out")):
            x = float(self.sx(fr - 0.5 if label == "In" else fr + 0.5))
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.drawLine(QPointF(x, 0), QPointF(x, RULER_H))
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(4, 0, LABEL_W - 8, RULER_H), Qt.AlignVCenter | Qt.AlignLeft,
                   f"Frames  {pin}-{pout}")
        # key ticks
        p.setPen(QPen(KEYED, 1))
        for kf in tl.key_ticks():
            x = float(self.sx(kf))
            if x >= LABEL_W:
                p.drawLine(QPointF(x, RULER_H - 5), QPointF(x, RULER_H - 1))
        # rows
        for kind, payload, y in self.rows():
            if kind == "solve":
                self._row_solve(p, y, fm)
            elif kind == "witness":
                self._row_witness(p, payload, y, fm)
            else:
                self._row_point(p, payload, y, fm)
        # current frame
        x = float(self.sx(tl.window.playback.frame))
        p.setPen(QPen(QColor(theme.ACCENT), 1))
        p.drawLine(QPointF(x, 12), QPointF(x, self.height()))
        p.fillRect(QRectF(x - 1.5, 12, 3, RULER_H - 12), QColor(theme.ACCENT))
        # drag preview of a valid/invalid paint
        d = self._drag
        if d and d["kind"] == "paint":
            a, b = sorted((d["f0"], d["f1"]))
            xa, xb = self.sx(a - 0.5), self.sx(b + 0.5)
            p.fillRect(QRectF(xa, d["y"], xb - xa, ROW_H - 2),
                       QColor(_col("VALID") if d["valid"] else _col("INVALID")).lighter(130))
        if self._band is not None:
            x0, y0, x1, y1 = self._band
            r = QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            band = QColor(theme.ACCENT_UI) if theme.modern() else QColor(240, 175, 60)
            p.setPen(QPen(band, 1))
            band.setAlpha(40)
            p.fillRect(r, band)
            p.drawRect(r)
        p.end()

    def _label(self, p, y, text, color=None) -> None:
        p.setPen(QColor(color or theme.TEXT))
        p.drawText(QRectF(4, y, LABEL_W - 8, ROW_H), Qt.AlignVCenter | Qt.AlignLeft, text)

    def _row_solve(self, p, y, fm) -> None:
        tl = self.tl
        a, b = tl.solve_range()
        if self._drag and self._drag["kind"] == "solve":
            a, b = self._drag["range"]
        xa, xb = self.sx(a - 0.5), self.sx(b + 0.5)
        col = QColor(_col("SOLVE"))
        if not has_solve_range(tl.window.session.project) and not self._drag:
            col.setAlpha(90)
        p.fillRect(QRectF(xa, y + 2, xb - xa, ROW_H - 4), col)
        self._label(p, y, f"Solve  {a}-{b}" if has_solve_range(tl.window.session.project) else "Solve  whole shot")

    def _row_witness(self, p, cam: Camera, y, fm) -> None:
        a, b = self.tl.witness_span(cam)
        if self._drag and self._drag["kind"] == "witness" and self._drag["cam"] == cam.id:
            sh = self._drag["shift"]
            a, b = a + sh, b + sh
        xa, xb = self.sx(a - 0.5), self.sx(b + 0.5)
        p.fillRect(QRectF(xa, y + 2, xb - xa, ROW_H - 4), QColor(150, 120, 200, 170))
        off = cam.frame_offset + (self._drag["shift"] if self._drag and self._drag.get("cam") == cam.id else 0)
        self._label(p, y, f"{cam.name}  {off:+d}", "#c8b6ef")

    def _row_point(self, p, pt, y, fm) -> None:
        tl = self.tl
        cam_id = tl.window.camera_id
        trk = pt.tracks.get(cam_id)
        sel = pt.id in tl.selected_ids
        if sel:
            p.fillRect(QRectF(0, y, self.width(), ROW_H), QColor(235, 235, 228, 28))
        locked = is_locked(tl.window.session.project, ChannelRef(pt.id, track_channel("x", cam_id)))
        self._label(p, y, pt.name, pt.color)
        cam = tl.camera()
        if cam is not None:
            xa, xb = max(LABEL_W, float(self.sx(cam.first_frame - 0.5))), float(self.sx(cam.last_frame + 0.5))
            p.fillRect(QRectF(xa, y + 2, max(0.0, xb - xa), ROW_H - 4), _col("UNTRACKED"))
        if trk is None or not len(trk.frames):
            return
        f = trk.frames
        lo, hi = int(np.floor(tl.x0)) - 1, int(np.ceil(tl.x1)) + 1
        m = (f >= lo) & (f <= hi)
        f, valid, keyed = f[m], trk.valid[m], trk.keyed[m]
        if len(f):
            state = valid.astype(np.int8)
            brk = np.nonzero((np.diff(f) != 1) | (np.diff(state) != 0))[0] + 1
            for run in np.split(np.arange(len(f)), brk):
                xa, xb = self.sx(f[run[0]] - 0.5), self.sx(f[run[-1]] + 0.5)
                col = _col("VALID") if valid[run[0]] else _col("INVALID")
                if valid[run[0]] or tl.show_red_markings:
                    p.fillRect(QRectF(xa, y + 2, max(1.0, xb - xa), ROW_H - 4), col)
            p.setPen(QPen(KEYED, 2))
            for kf in f[keyed]:
                x = float(self.sx(kf))
                p.drawLine(QPointF(x, y + 1), QPointF(x, y + ROW_H - 1))
        if locked:
            p.fillRect(QRectF(LABEL_W, y + 2, self.width() - LABEL_W, ROW_H - 4),
                       QBrush(QColor(0, 0, 0, 110), Qt.BDiagPattern))

    # --------------------------------------------------------------- mouse

    def wheelEvent(self, e) -> None:
        steps = e.angleDelta().y() / 120.0
        if not steps:
            return
        if e.position().x() < LABEL_W:
            sb = self.tl.scroll
            sb.setValue(sb.value() - int(steps * 3))
            return
        tl = self.tl
        k = 0.85 ** steps
        f = self.fx(e.position().x())
        tl.x0, tl.x1 = f + (tl.x0 - f) * k, f + (tl.x1 - f) * k
        self.update()

    def _row_at(self, y: float):
        if y < RULER_H:
            return ("ruler", None, 0)
        for kind, payload, top in self.rows():
            if top <= y < top + ROW_H:
                return (kind, payload, top)
        return None

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        tl = self.tl
        b = e.button()
        mods = e.modifiers()
        if b == Qt.MiddleButton:
            self._drag = {"kind": "pan", "x": pos.x()}
            return
        if b == Qt.LeftButton and (mods & Qt.AltModifier):
            self._drag = {"kind": "select", "x0": pos.x(), "y0": pos.y(),
                          "add": bool(mods & (Qt.ShiftModifier | Qt.ControlModifier))}
            self._band = (pos.x(), pos.y(), pos.x(), pos.y())
            self.update()
            return
        row = self._row_at(pos.y())
        if row is None:
            if b == Qt.LeftButton and not (mods & (Qt.ShiftModifier | Qt.ControlModifier)):
                tl.select_point(None)
            return
        kind, payload, top = row
        fr = self.frame_at(pos.x())
        if pos.x() < LABEL_W:
            if kind == "point" and b == Qt.LeftButton:
                tl.select_point(payload.id, add=bool(mods & Qt.ControlModifier),
                                range_to=bool(mods & Qt.ShiftModifier))
            elif b == Qt.LeftButton and not (mods & (Qt.ShiftModifier | Qt.ControlModifier)):
                tl.select_point(None)
            return
        if kind == "ruler" and b == Qt.LeftButton:
            pb = tl.window.playback
            xin, xout = float(self.sx(pb.first - 0.5)), float(self.sx(pb.last + 0.5))
            if mods & Qt.ShiftModifier:
                self._drag = {"kind": "range", "edge": "new", "f0": fr}
            elif abs(pos.x() - xin) <= GRAB_PX:
                self._drag = {"kind": "range", "edge": "in"}
            elif abs(pos.x() - xout) <= GRAB_PX:
                self._drag = {"kind": "range", "edge": "out"}
            else:
                self._drag = {"kind": "scrub"}
                tl.seek(fr)
            return
        if kind == "solve" and b == Qt.LeftButton:
            a, bb = tl.solve_range()
            xa, xb = float(self.sx(a - 0.5)), float(self.sx(bb + 0.5))
            if mods & Qt.ControlModifier:
                edge = "new"
            elif abs(pos.x() - xa) <= GRAB_PX:
                edge = "first"
            elif abs(pos.x() - xb) <= GRAB_PX:
                edge = "last"
            elif xa < pos.x() < xb:
                edge = "body"
            else:
                edge = "new"
            self._drag = {"kind": "solve", "edge": edge, "f0": fr, "orig": (a, bb), "range": (a, bb)}
            if edge == "new":
                self._drag["range"] = (fr, fr)
            self.update()
            return
        if kind == "witness" and b == Qt.LeftButton:
            self._drag = {"kind": "witness", "cam": payload.id, "f0": fr, "shift": 0}
            return
        if kind == "point" and b in (Qt.LeftButton, Qt.RightButton):
            valid = b == Qt.LeftButton and not (mods & Qt.ControlModifier)
            self._drag = {"kind": "paint", "point": payload.id, "f0": fr, "f1": fr, "valid": valid, "y": top + 1}
            self.update()

    def mouseMoveEvent(self, e) -> None:
        d = self._drag
        if not d:
            return
        pos = e.position()
        tl = self.tl
        fr = self.frame_at(pos.x())
        k = d["kind"]
        if k == "pan":
            df = self.fx(d["x"]) - self.fx(pos.x())
            tl.x0 += df
            tl.x1 += df
            d["x"] = pos.x()
        elif k == "scrub":
            tl.seek(fr)
        elif k == "range":
            pb = tl.window.playback
            if d["edge"] == "in":
                pb.set_range(min(fr, pb.last), pb.last)
            elif d["edge"] == "out":
                pb.set_range(pb.first, max(fr, pb.first))
            else:
                a, b = sorted((d["f0"], fr))
                pb.set_range(a, b)
        elif k == "solve":
            a, b = d["orig"]
            delta = fr - d["f0"]
            if d["edge"] == "first":
                d["range"] = tuple(sorted((a + delta, b)))
            elif d["edge"] == "last":
                d["range"] = tuple(sorted((a, b + delta)))
            elif d["edge"] == "body":
                d["range"] = (a + delta, b + delta)
            else:
                d["range"] = tuple(sorted((d["f0"], fr)))
        elif k == "witness":
            d["shift"] = fr - d["f0"]
        elif k == "paint":
            d["f1"] = fr
        elif k == "select":
            self._band = (d["x0"], d["y0"], pos.x(), pos.y())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d = self._drag
        self._drag = None
        if not d:
            return
        tl = self.tl
        if d["kind"] == "select":
            x0, y0 = d["x0"], d["y0"]
            pos = e.position()
            self._band = None
            add = d["add"]
            if abs(pos.x() - x0) + abs(pos.y() - y0) < 4:
                row = self._row_at(y0)
                if row is not None and row[0] == "point":
                    tl.select_point(row[1].id, add=add)
                elif not add:
                    tl.select_point(None)
            else:
                ya, yb = min(y0, pos.y()), max(y0, pos.y())
                pids = [payload.id for k, payload, top in self.rows()
                        if k == "point" and top + ROW_H >= ya and top <= yb]
                cur = list(tl.window.browser.selected_ids()) if add else []
                tl.window.browser.select(list(dict.fromkeys(cur + pids)))
            self.update()
            return
        if d["kind"] == "solve":
            if d["range"] != d["orig"] or not has_solve_range(tl.window.session.project):
                tl.set_solve_range(*d["range"])
        elif d["kind"] == "witness" and d["shift"]:
            cam = tl.window.session.project.try_find(d["cam"])
            if cam is not None:
                tl.window.session.set_attr(cam.id, "frame_offset", int(cam.frame_offset + d["shift"]))
        elif d["kind"] == "paint":
            a, b = sorted((d["f0"], d["f1"]))
            tl.set_valid(d["point"], range(a, b + 1), d["valid"])
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        row = self._row_at(e.position().y())
        if row is None:
            return
        if row[0] == "ruler":
            self.tl.fit()
        elif row[0] == "solve":
            self.tl.clear_solve_range()


class Timeline(QWidget):
    def set_red_markings(self, on: bool) -> None:
        self.show_red_markings = bool(on)
        self.canvas.update()

    def __init__(self, window, graph=None, parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "timeline")   # hotkeys of the Timeline Editor (rexjaw.ui.actions)
        self.window = window
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self.graph = graph
        self.x0, self.x1 = 0.5, 100.5
        self.selected_ids: set[str] = set()
        self.canvas = TimelineCanvas(self)
        self.canvas.setContextMenuPolicy(Qt.NoContextMenu)
        self.scroll = QScrollBar(Qt.Vertical)
        self.scroll.valueChanged.connect(lambda _v: self.canvas.update())
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.scroll)
        self._fitted_cam = None
        window.session.subscribe(self.refresh)
        self.auto_center = False           # Options > Auto Center: the current frame stays in the middle
        self.show_red_markings = True      # Title > Show Red Frame Markings: red invalid spans
        window.playback.frame_changed.connect(self._frame_changed)
        window.playback.range_changed.connect(lambda _a, _b: self.canvas.update())
        window.active_camera_changed.connect(lambda _c: self.refresh())
        window.browser.selection_changed.connect(self._browser_selection)
        if graph is not None:
            graph.tree.channels_changed.connect(self.canvas.update)
        self.refresh()

    # ----------------------------------------------------------------- data

    def camera(self) -> Camera | None:
        return self.window.active_camera()

    def points(self):
        cam_id = self.window.camera_id
        pts = [p for p in self.window.session.project.points() if cam_id in p.tracks]
        pts.sort(key=lambda p: (p.id not in self.selected_ids,))
        return pts

    def witness_cameras(self) -> list[Camera]:
        cam = self.camera()
        return [c for c in self.window.session.project.cameras if cam is None or c.id != cam.id]

    def witness_span(self, cam: Camera) -> tuple[int, int]:
        """A camera's frames in the active camera's frame numbers."""
        base = self.camera()
        off = cam.frame_offset - (base.frame_offset if base is not None else 0)
        return cam.first_frame + off, cam.last_frame + off

    def solve_range(self) -> tuple[int, int]:
        return solve_range(self.window.session.project, self.camera())

    def key_ticks(self) -> set[int]:
        """Key frames of the graph editor's channels and keyed frames of the selected points."""
        out: set[int] = set()
        p = self.window.session.project
        if self.graph is not None:
            for r in self.graph.view.refs:
                d = self.graph.view.data.get(r)
                if d is None:
                    continue
                out.update(int(f) for f in (d.frames[d.keyed] if d.is_track else d.frames))
        cam_id = self.window.camera_id
        for pid in self.selected_ids:
            n = p.try_find(pid)
            t = getattr(n, "tracks", {}).get(cam_id) if n is not None else None
            if t is not None:
                out.update(int(f) for f in t.frames[t.keyed])
        return out

    # -------------------------------------------------------------- refresh

    def refresh(self) -> None:
        cam = self.camera()
        if cam is not None and self._fitted_cam != (cam.id, cam.first_frame, cam.last_frame):
            self._fitted_cam = (cam.id, cam.first_frame, cam.last_frame)
            self.fit()
        n = len(self.points())
        self.scroll.setRange(0, max(0, n - 1))
        self.scroll.setPageStep(max(1, self.canvas.height() // ROW_H))
        self.canvas.update()

    def fit(self) -> None:
        cam = self.camera()
        a, b = (cam.first_frame, cam.last_frame) if cam is not None else (1, 100)
        for c in self.witness_cameras():
            wa, wb = self.witness_span(c)
            a, b = min(a, wa), max(b, wb)
        pad = max(1.0, (b - a) * 0.02)
        self.x0, self.x1 = a - 0.5 - pad, b + 0.5 + pad
        self.canvas.update()

    def _frame_changed(self, frame) -> None:
        if self.auto_center:
            self.center_on(frame)
        self.canvas.update()

    def center_on(self, frame) -> None:
        """Scroll (keeping the zoom) so `frame` is in the middle."""
        half = (self.x1 - self.x0) / 2.0
        self.x0, self.x1 = float(frame) - half, float(frame) + half
        self.canvas.update()

    def _browser_selection(self, ids) -> None:
        self.selected_ids = set(ids)
        self.refresh()

    # -------------------------------------------------------------- actions

    def seek(self, frame: int) -> None:
        self.window.playback.seek(int(frame))

    def select_point(self, pid: str | None, add: bool = False, range_to: bool = False) -> None:
        if pid is None:
            self._anchor_id = None
            self.window.browser.select([])
            return
        cur = list(self.window.browser.selected_ids())
        if range_to:
            order = [p.id for p in self.points()]
            anchor = getattr(self, "_anchor_id", None)
            if anchor not in order and cur:
                anchor = next((i for i in cur if i in order), None)
            if anchor in order and pid in order:
                a, b = sorted((order.index(anchor), order.index(pid)))
                span = order[a: b + 1]
                self.window.browser.select(list(dict.fromkeys(cur + span)) if add else span)
                return
            ids = [i for i in cur if i != pid] if pid in cur else cur + [pid]
            self._anchor_id = pid
            self.window.browser.select(ids)
            return
        self._anchor_id = pid
        if add:
            ids = [i for i in cur if i != pid] if pid in cur else cur + [pid]
        else:
            ids = [pid]
        self.window.browser.select(ids)

    def select_all(self) -> None:
        self.window.browser.select([p.id for p in self.points()])

    def deselect_all(self) -> None:
        self.select_point(None)

    def invert_selection(self) -> None:
        cur = set(self.window.browser.selected_ids())
        self.window.browser.select([p.id for p in self.points() if p.id not in cur])

    def set_solve_range(self, first: int, last: int) -> None:
        self.window.session.run(set_solve_range_cmd(first, last))

    def clear_solve_range(self) -> None:
        if has_solve_range(self.window.session.project):
            self.window.session.run(set_solve_range_cmd(None))

    def set_valid(self, point_id: str, frames, valid: bool):
        """Mark a point's frames valid or invalid in the active camera (one undo step)."""
        ref = ChannelRef(point_id, track_channel("x", self.window.camera_id))
        d = read(self.window.session.project, ref)
        if d is None:
            return None
        res = commit(self.window.session, {ref: K.set_valid(d, frames, valid)},
                     "Set frames valid" if valid else "Set frames invalid")
        if res.skipped:
            self.window.statusBar().showMessage("Track is locked", 3000)
        return res
