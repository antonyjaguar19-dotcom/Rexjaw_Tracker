"""Viewport tools for tracking: the point tool and the occlusion mask tool.

Point tool (default tool of the 2D viewport):
  * Ctrl+click on the plate: new point in the selected group, keyed on this frame; on the
    first frame of the range it sets the direction to forward, on the last to backward
  * Ctrl+Shift+click: new point that tracks backwards only
  * Alt+click a point: select it; Alt+drag: select every point in the rectangle
    (Alt+Shift adds to the selection); Alt+click on empty plate clears it
  * click a point marker: select it too
  * click (and drag) on the plate with one point selected: put the point there on this
    frame, keyed (3DE), also on frames its curve has no position for: after a run lost it
    the boxes wait at its last position, to be enlarged or moved before tracking on
  * drag the selected point's centre: move its position on this frame (keyed)
  * drag a corner of the inner (pattern) or outer (search) box: resize it
  * drag the knob above the pattern box: rotate both boxes
  * manual keyframe mode (Shift+K): every click (or Ctrl+click) keys the selected point and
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


class AltSelects:
    """Alt+left for a plate tool that takes the mouse from the point tool: it
    selects points as it does without that tool, and Alt+click beside every
    point selects none."""

    def _point_tool(self):
        return getattr(getattr(self._window(), "track", None), "point_tool", None)

    def _window(self):
        raise NotImplementedError

    def alt_press(self, e) -> bool:
        t = self._point_tool()
        return t is not None and t.alt_press(e)

    def alt_move(self, e) -> None:
        self._point_tool().alt_move(e)

    def alt_release(self, e) -> None:
        self._point_tool().alt_release(e)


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
        self.band: tuple | None = None     # (x0, y0, x1, y1) widget px while Alt+dragging
        self._band_add = False
        self.preview: dict | None = None   # {"id", "xy", "pattern", "search", "angle"} while dragging

    # ---------------------------------------------------------- geometry

    def handles(self, p) -> dict[str, tuple[float, float]]:
        """Plate positions of the selected point's handles on the current frame."""
        cam_id = self.ctl.camera_id
        t = p.tracks.get(cam_id)
        xy = t.at(self.ctl.frame) if t is not None else None
        if xy is None:
            xy = self._held(p, t)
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

    def _held(self, p, t):
        """Where the overlay shows the selected point on a frame its curve has
        no valid position for (track_overlay.held_at), so its boxes can be
        grabbed there; None for other points."""
        from rexjaw.ui.extensions.track_overlay import held_at, splined_at

        ctl = self.ctl
        cur = ctl.current_point()
        if t is None or cur is None or cur.id != p.id or len(ctl.selected_points()) != 1:
            return None
        xy = splined_at(t, ctl.frame)
        if xy is not None:
            return xy
        i = int(np.searchsorted(t.frames, ctl.frame))
        if i < len(t.frames) and t.frames[i] == ctl.frame:
            return float(t.xy[i, 0]), float(t.xy[i, 1])
        return held_at(t, ctl.frame)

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
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        if e.button() != Qt.LeftButton:
            return False
        ctl = self.ctl
        if ctl.camera() is None:
            return False
        wx, wy = _pos(e)
        px, py = self.to_plate(ix, iy)
        cur = ctl.current_point()
        if ctl.manual_mode and cur is not None:
            ctl.place(px, py)
            ctl.window.playback.step(1)
            return True
        if shift and not ctrl:
            hit = self._hit_point(wx, wy)
            if hit is None:
                return False
            have = [p.id for p in ctl.selected_points()]
            ctl.select([i for i in have if i != hit.id] if hit.id in have else have + [hit.id])
            return True
        if ctrl:      # always a new point, however close to another one
            ctl.place(px, py, new_point=True)
            first, last = ctl.frame_range()
            if shift:
                ctl.set_direction("backward")
            elif first < last and ctl.frame in (first, last):     # only one way to go
                ctl.set_direction("forward" if ctl.frame == first else "backward")
            return True
        if cur is not None:
            h = self._hit_handle(cur, wx, wy)
            if h is not None and not D.is_locked(cur):
                self._start_drag(cur, h, (px, py), self.handles(cur)["centre"])
                return True
        hit = self._hit_point(wx, wy)
        if hit is not None:
            ctl.select([hit.id])
            return True
        if cur is not None and len(ctl.selected_points()) == 1 and self._click_places():
            # 3DE: a click on the plate puts the selected point there on this
            # frame (a keyframe); dragging on moves it, release commits
            if D.is_locked(cur):
                ctl.message(f"{cur.name} is locked")
                return True
            self._start_drag(cur, "centre", (px, py), (px, py))
            return True
        self.band = (wx, wy, wx, wy)
        self._band_add = False
        return True

    def _start_drag(self, p, kind, start, xy) -> None:
        s = D.settings_for(self.ctl.project, p.id)
        self.drag = {"kind": kind, "id": p.id, "start": start}
        self.preview = {"id": p.id, "xy": tuple(xy), "pattern": (s.pattern_w, s.pattern_h),
                        "search": (s.search_w, s.search_h), "angle": s.angle}

    def _click_places(self) -> bool:
        """Plain clicks put the selected point down in 3DE's Manual Tracking
        window; the other plate windows (Lineup, Autotracking, ...) keep theirs."""
        from rexjaw.ui.extensions.track_window import TRACKING_ENVS

        return getattr(self.ctl.window, "environment", "") in TRACKING_ENVS

    # Alt+left selects (the viewport calls these; other tools leave Alt+left to pan)
    def alt_press(self, e) -> bool:
        if self.ctl.camera() is None:
            return False
        x, y = _pos(e)
        self.band = (x, y, x, y)
        self._band_add = bool(e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier))
        return True

    def alt_move(self, e) -> None:
        if self.band is not None:
            self.band = (*self.band[:2], *_pos(e))

    def alt_release(self, e) -> None:
        if self.band is None:
            return
        x0, y0 = self.band[:2]
        x1, y1 = _pos(e)
        self.band = None
        have = [p.id for p in self.ctl.selected_points()]
        if math.hypot(x1 - x0, y1 - y0) < 4:
            hit = self._hit_point(x1, y1)
            if self._band_add:
                if hit is None:
                    return
                ids = [i for i in have if i != hit.id] if hit.id in have else have + [hit.id]
            else:
                ids = [] if hit is None else [hit.id]
            self.ctl.select(ids)
            return
        ids = self._points_in(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if self._band_add:
            ids = have + [i for i in ids if i not in have]
        self.ctl.select(ids)

    def _points_in(self, x0, y0, x1, y1) -> list[str]:
        cam_id, frame, proj = self.ctl.camera_id, self.ctl.frame, self.ctl.project
        pts = [(p, p.tracks[cam_id].at(frame)) for p in proj.points()
               if cam_id in p.tracks and not D.is_hidden(proj, p.id)]
        pts = [(p, xy) for p, xy in pts if xy is not None]
        w = self.to_widget([xy for _p, xy in pts])
        return [p.id for (p, _xy), (a, b) in zip(pts, w) if x0 <= a <= x1 and y0 <= b <= y1]

    def move(self, e, ix, iy) -> bool:
        if self.band is not None:
            self.alt_move(e)
            return True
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
        if self.band is not None:
            self.alt_release(e)
            return True
        if self.drag is None:
            return False
        ctl, pv, kind = self.ctl, self.preview, self.drag["kind"]
        p = ctl.project.try_find(self.drag["id"])
        self.drag = self.preview = None
        if p is None:
            return True
        if kind == "centre":
            ctl.batch("Move point", D.set_key_cmds(ctl.project, p, ctl.camera_id, ctl.frame, pv["xy"], "Move point"))
            ctl.point_placed(p)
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
    """Draws and edits masks. auto=False: occlusion masks (Manual Tracking);
    auto=True: autotracking masks (Autotracking window), spline=True draws
    spline masks. A click inside a mask selects it (Shift adds), a click on
    a CV selects the CV and drags it."""

    def __init__(self, ctl):
        super().__init__(ctl)
        self.pending: list[tuple[float, float]] = []
        self.drag: dict | None = None
        self.preview_poly: np.ndarray | None = None
        self.edit: tuple[str, np.ndarray] | None = None   # (mask id, polygon) while moving a corner
        self.auto = False
        self.spline = False
        self.selected: set[str] = set()
        self.cv_sel: set[tuple[str, int]] = set()

    @property
    def drawing(self) -> bool:
        """A mask is begun: Enter and Esc are for it (see Viewport2D.event)."""
        return bool(self.pending)

    def cancel(self) -> None:
        self.pending, self.drag, self.preview_poly, self.edit = [], None, None, None

    def masks(self) -> dict:
        ctl = self.ctl
        return {k: m for k, m in Mk.masks_for(ctl.project, ctl.camera_id, auto=self.auto).items()
                if m.get("visible", True)}

    def _hit_inside(self, px, py):
        ctl = self.ctl
        for mid, m in self.masks().items():
            poly = Mk.outline(m, Mk.mask_polygon(m, ctl.frame))
            if poly is not None and Mk.inside(poly, px, py):
                return mid
        return None

    def _hit_vertex(self, wx, wy):
        ctl = self.ctl
        for mid, m in self.masks().items():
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
        if e.button() != Qt.LeftButton or self.ctl.camera() is None:
            return False
        toggle = bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier))
        wx, wy = _pos(e)
        hit = None if self.pending else self._hit_vertex(wx, wy)
        if hit is not None:
            mid, k, poly = hit
            if toggle and (mid, k) in self.cv_sel:
                self.cv_sel.discard((mid, k))
                return True
            if not toggle:
                self.cv_sel = set()
            self.cv_sel.add((mid, k))
            self.selected.add(mid)
            self.drag = {"kind": "vertex", "id": mid, "index": k}
            self.edit = (mid, poly.copy())
            return True
        if e.modifiers() & Qt.ShiftModifier:
            px, py = self.to_plate(ix, iy)
            inside_mid = None if self.pending else self._hit_inside(px, py)
            if inside_mid is None:
                return False
        self.drag = {"kind": "new", "start": self.to_plate(ix, iy), "wstart": (wx, wy), "rect": False,
                     "add": toggle}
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
            if np.allclose(poly, Mk.mask_polygon(m, ctl.frame)) if m is not None else True:
                return True
            if m is not None:
                ctl.session.run(Mk.set_mask_cmd(mid, Mk.keyed_mask(m, ctl.frame, poly), "Key mask shape"))
            return True
        if drag["rect"] and self.preview_poly is not None:
            self._create(self.preview_poly)
            self.preview_poly = None
            return True
        px, py = self.to_plate(ix, iy)
        inside_mid = None if self.pending else self._hit_inside(px, py)
        if inside_mid is not None:
            if drag.get("add") and inside_mid in self.selected:
                self.selected.discard(inside_mid)
                self.cv_sel = {(m, k) for (m, k) in self.cv_sel if m != inside_mid}
            else:
                if not drag.get("add"):
                    self.selected, self.cv_sel = set(), set()
                self.selected.add(inside_mid)
            ctl.state_changed.emit()
            return True
        if not self.pending and not drag.get("add"):
            self.selected, self.cv_sel = set(), set()
        self.pending.append((px, py))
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
        n = len(Mk.masks_for(ctl.project, ctl.camera_id, auto=self.auto)) + 1
        base = ("Spline Mask" if self.spline else "Autotracking Mask") if self.auto else "Mask"
        m = Mk.new_mask(ctl.camera_id, poly, ctl.frame, first, last, f"{base} {n}")
        if self.auto:
            m["auto"] = True
            if self.spline:
                m["spline"], m["linear"] = True, [False] * len(poly)
        mid, cmd = Mk.add_mask_cmd(m)
        ctl.session.run(cmd)
        self.selected = {mid}
        ctl.message(f"{base} {n} added for frames {first}-{last}")
        ctl.state_changed.emit()
