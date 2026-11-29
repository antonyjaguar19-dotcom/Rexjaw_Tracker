"""Viewport tools for tracking: the point tool and the occlusion mask tool.

Point tool (default tool of the 2D viewport):
  * click on the plate: new point in the selected group, keyed on this frame
  * Ctrl+click: move the selected point's key on this frame to the click
  * click a point marker: select it (Ctrl+click on a marker adds it)
  * drag the selected point's centre: move its position on this frame (keyed)
  * drag a corner of the inner (pattern) or outer (search) box: resize it
  * drag the knob above the pattern box: rotate both boxes
  * manual keyframe mode (Shift+K): every click keys the selected point and
    steps one frame; frames between keys are interpolated

Mask tool (M): click to add polygon corners, double-click or Enter to close,
drag on empty plate for a rectangle, drag a mask corner to key the shape on
this frame, Esc to cancel.

Tools get view-image coordinates; everything is stored in plate pixels, so
positions go through viewport.view_to_plate (the lens undistorted view).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt

from rexjaw.core.track import data as D
from rexjaw.core.track import masks as Mk
from rexjaw.core.track.matcher import box_corners, box_matrix

HIT = 7.0  # widget pixels


class _Geo:
    """Plate <-> widget mapping through the viewport (and its optional warp)."""

    def __init__(self, ctl):
        self.ctl = ctl

    @property
    def vp(self):
        return self.ctl.window.viewport

    def to_widget(self, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        v = self.vp.plate_to_view(pts)
        xf = self.vp.xf
        return np.stack([(v[:, 0] - xf.cx) * xf.sx + xf.ww / 2, (v[:, 1] - xf.cy) * xf.sy + xf.wh / 2], 1)

    def to_plate(self, ix: float, iy: float) -> tuple[float, float]:
        p = self.vp.view_to_plate(np.array([[ix, iy]], np.float64))[0]
        return float(p[0]), float(p[1])


def _pos(e) -> tuple[float, float]:
    p = e.position()
    return p.x(), p.y()


class PointTool(_Geo):
    def __init__(self, ctl):
        super().__init__(ctl)
        self.drag: dict | None = None
        self.preview: dict | None = None   # {"id", "xy", "pattern", "search", "angle"} while dragging

    # ---------------------------------------------------------- geometry

    def handles(self, p) -> dict[str, tuple[float, float]]:
        """Plate positions of the selected point's handles on the current frame."""
        cam_id = self.ctl.camera_id
        t = p.tracks.get(cam_id)
        xy = t.at(self.ctl.frame) if t is not None else None
        if xy is None:
            return {}
        s = D.settings_for(self.ctl.project, p.id)
        out = {"centre": xy}
        for i, c in enumerate(box_corners(*xy, s.pattern_w, s.pattern_h, s.angle)):
            out[f"pattern{i}"] = tuple(c)
        for i, c in enumerate(box_corners(*xy, s.search_w, s.search_h, s.angle)):
            out[f"search{i}"] = tuple(c)
        knob = np.array(xy) + box_matrix(s.angle) @ [0.0, -(s.pattern_h / 2 + max(4.0, s.pattern_h * 0.35))]
        out["rotate"] = tuple(knob)
        return out

    def _hit_handle(self, p, wx, wy) -> str | None:
        h = self.handles(p)
        if not h:
            return None
        names = list(h)
        w = self.to_widget([h[n] for n in names])
        d = np.hypot(w[:, 0] - wx, w[:, 1] - wy)
        order = np.argsort(d)
        # prefer the centre and rotation knob when handles overlap
        for k in order:
            if d[k] <= HIT:
                close = [names[j] for j in order if d[j] <= HIT]
                for pref in ("centre", "rotate"):
                    if pref in close:
                        return pref
                return names[k]
        return None

    def _hit_point(self, wx, wy):
        cam_id, frame, proj = self.ctl.camera_id, self.ctl.frame, self.ctl.project
        best, bd = None, HIT
        pts = [(p, p.tracks[cam_id].at(frame)) for p in proj.points()
               if cam_id in p.tracks and not D.is_hidden(proj, p.id)]
        pts = [(p, xy) for p, xy in pts if xy is not None]
        if not pts:
            return None
        w = self.to_widget([xy for _p, xy in pts])
        d = np.hypot(w[:, 0] - wx, w[:, 1] - wy)
        k = int(np.argmin(d))
        if d[k] <= bd:
            best = pts[k][0]
        return best

    # ------------------------------------------------------------- events

    def press(self, e, ix, iy) -> bool:
        if e.button() != Qt.LeftButton or e.modifiers() & Qt.ShiftModifier:
            return False
        ctl = self.ctl
        if ctl.camera() is None:
            return False
        wx, wy = _pos(e)
        px, py = self.to_plate(ix, iy)
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        cur = ctl.current_point()
        if ctl.manual_mode and cur is not None:
            ctl.place(px, py)
            ctl.window.playback.step(1)
            return True
        if cur is not None and not ctrl:
            h = self._hit_handle(cur, wx, wy)
            if h is not None and not D.is_locked(cur):
                s = D.settings_for(ctl.project, cur.id)
                xy = cur.tracks[ctl.camera_id].at(ctl.frame)
                self.drag = {"kind": h, "id": cur.id, "start": (px, py)}
                self.preview = {"id": cur.id, "xy": xy, "pattern": (s.pattern_w, s.pattern_h),
                                "search": (s.search_w, s.search_h), "angle": s.angle}
                return True
        hit = self._hit_point(wx, wy)
        if hit is not None:
            ids = [p.id for p in ctl.selected_points()]
            if ctrl:
                ids = [i for i in ids if i != hit.id] if hit.id in ids else ids + [hit.id]
                ctl.select(ids)
            else:
                ctl.select([hit.id])
            return True
        if ctrl:
            if cur is not None:
                ctl.place(px, py)
            return True
        ctl.place(px, py, new_point=True)
        return True

    def move(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        px, py = self.to_plate(ix, iy)
        pv, kind = self.preview, self.drag["kind"]
        cx, cy = pv["xy"]
        if kind == "centre":
            pv["xy"] = (px, py)
            return True
        if kind == "rotate":
            pv["angle"] = round(math.degrees(math.atan2(py - cy, px - cx)) + 90.0, 2)
            return True
        R = box_matrix(pv["angle"])
        du, dv = R.T @ [px - cx, py - cy]
        w, h = max(5.0, 2 * abs(du)), max(5.0, 2 * abs(dv))
        if kind.startswith("pattern"):
            pv["pattern"] = (round(w, 1), round(h, 1))
        else:
            pw, ph = pv["pattern"]
            pv["search"] = (round(max(w, pw + 2), 1), round(max(h, ph + 2), 1))
        return True

    def release(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        ctl, pv, kind = self.ctl, self.preview, self.drag["kind"]
        p = ctl.project.try_find(self.drag["id"])
        self.drag = self.preview = None
        if p is None:
            return True
        if kind == "centre":
            ctl.batch("Move point", D.set_key_cmds(ctl.project, p, ctl.camera_id, ctl.frame, pv["xy"], "Move point"))
        elif kind == "rotate":
            ctl.set_settings([p], angle=pv["angle"])
        elif kind.startswith("pattern"):
            ctl.set_settings([p], pattern_w=pv["pattern"][0], pattern_h=pv["pattern"][1])
        else:
            ctl.set_settings([p], search_w=pv["search"][0], search_h=pv["search"][1])
        return True

    def key(self, e) -> bool:
        if e.key() == Qt.Key_Escape and self.drag is not None:
            self.drag = self.preview = None
            return True
        return False


class MaskTool(_Geo):
    def __init__(self, ctl):
        super().__init__(ctl)
        self.pending: list[tuple[float, float]] = []
        self.drag: dict | None = None
        self.preview_poly: np.ndarray | None = None
        self.edit: tuple[str, np.ndarray] | None = None   # (mask id, polygon) while moving a corner

    def cancel(self) -> None:
        self.pending, self.drag, self.preview_poly, self.edit = [], None, None, None

    def _hit_vertex(self, wx, wy):
        ctl = self.ctl
        for mid, m in Mk.masks_for(ctl.project, ctl.camera_id).items():
            poly = Mk.mask_polygon(m, ctl.frame)
            if poly is None or not len(poly):
                continue
            w = self.to_widget(poly)
            d = np.hypot(w[:, 0] - wx, w[:, 1] - wy)
            k = int(np.argmin(d))
            if d[k] <= HIT:
                return mid, k, poly
        return None

    def press(self, e, ix, iy) -> bool:
        if e.button() != Qt.LeftButton or e.modifiers() & Qt.ShiftModifier or self.ctl.camera() is None:
            return False
        wx, wy = _pos(e)
        hit = None if self.pending else self._hit_vertex(wx, wy)
        if hit is not None:
            mid, k, poly = hit
            self.drag = {"kind": "vertex", "id": mid, "index": k}
            self.edit = (mid, poly.copy())
            return True
        self.drag = {"kind": "new", "start": self.to_plate(ix, iy), "wstart": (wx, wy), "rect": False}
        return True

    def move(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        px, py = self.to_plate(ix, iy)
        if self.drag["kind"] == "vertex":
            mid, poly = self.edit
            poly[self.drag["index"]] = (px, py)
            return True
        wx, wy = _pos(e)
        sx, sy = self.drag["wstart"]
        if not self.pending and math.hypot(wx - sx, wy - sy) > 4:
            self.drag["rect"] = True
            x0, y0 = self.drag["start"]
            self.preview_poly = np.array([[x0, y0], [px, y0], [px, py], [x0, py]])
        return True

    def release(self, e, ix, iy) -> bool:
        if self.drag is None:
            return False
        ctl, drag = self.ctl, self.drag
        self.drag = None
        if drag["kind"] == "vertex":
            mid, poly = self.edit
            self.edit = None
            m = Mk.masks_for(ctl.project, ctl.camera_id).get(mid)
            if m is not None:
                ctl.session.run(Mk.set_mask_cmd(mid, Mk.keyed_mask(m, ctl.frame, poly), "Key mask shape"))
            return True
        if drag["rect"] and self.preview_poly is not None:
            self._create(self.preview_poly)
            self.preview_poly = None
            return True
        self.pending.append(self.to_plate(ix, iy))
        return True

    def double_click(self, e, ix, iy) -> bool:
        if len(self.pending) >= 3:
            self._create(np.array(self.pending))
        self.pending = []
        return True

    def key(self, e) -> bool:
        if e.key() == Qt.Key_Escape:
            self.cancel()
            return True
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and len(self.pending) >= 3:
            self._create(np.array(self.pending))
            self.pending = []
            return True
        return False

    def _create(self, poly: np.ndarray) -> None:
        ctl = self.ctl
        first, last = ctl.frame_range()
        n = len(Mk.masks_for(ctl.project, ctl.camera_id)) + 1
        mid, cmd = Mk.add_mask_cmd(Mk.new_mask(ctl.camera_id, poly, ctl.frame, first, last, f"Mask {n}"))
        ctl.session.run(cmd)
        ctl.message(f"Mask {n} added for frames {first}-{last}")
        ctl.state_changed.emit()
