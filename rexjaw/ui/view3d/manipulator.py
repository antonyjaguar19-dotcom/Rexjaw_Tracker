"""Scene manipulator: move, rotate or uniformly scale the whole solved scene in a 3D pane.

The drag is previewed (``ctx.preview_xform``) and committed on release as one
undo step through ``orient.apply_scene_transform``, which keeps reprojection.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import orient

MODES = ("move", "rotate", "scale")
_AX = np.eye(3)
_COL = ((0.95, 0.3, 0.3, 1.0), (0.4, 0.9, 0.35, 1.0), (0.35, 0.55, 1.0, 1.0))
_HOT = (1.0, 0.85, 0.2, 1.0)
HANDLE_PX = 90.0


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


class SceneManipulator:
    def __init__(self, ctx, mode: str = "move"):
        self.ctx = ctx
        self.mode = mode
        self.hot = -1            # 0..2 axis, 3 centre / uniform
        self.drag = None
        self.pivot = np.zeros(3)
        self.size = float(getattr(ctx, "manip_size", 1.0))   # 3DE: Manipulator Size

    @property
    def label(self) -> str:
        return {"move": "Move scene", "rotate": "Rotate scene", "scale": "Scale scene"}[self.mode]

    def _pivot(self) -> np.ndarray:
        from rexjaw.core.geometry import xform

        ids = set(self.ctx.selected_point_ids())
        if ids:
            pts, xyz = xform.solved_points_world(self.ctx.project, self.ctx.frame, only_solved=False)
            sel = [x for p, x in zip(pts, xyz) if p.id in ids]
            if sel:
                return np.mean(sel, 0)
        return np.zeros(3)

    # ----------------------------------------------------------- geometry

    def _size(self, view) -> float:
        return HANDLE_PX * view.vc.pixel_size_at(self.pivot) * self.size

    def _ring(self, axis: int, r: float, n: int = 64) -> np.ndarray:
        a = np.linspace(0, 2 * np.pi, n + 1)
        u, v = _AX[(axis + 1) % 3], _AX[(axis + 2) % 3]
        return self.pivot + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)

    def handles(self, view) -> list[np.ndarray]:
        """World polylines of the handles: three axes (or rings) and the centre."""
        L = self._size(view)
        if self.mode == "rotate":
            hs = [self._ring(i, L) for i in range(3)]
        else:
            hs = [np.array([self.pivot, self.pivot + L * _AX[i]]) for i in range(3)]
        c = L * 0.12
        box = np.array([self.pivot + (-c, -c, 0), self.pivot + (c, -c, 0), self.pivot + (c, c, 0),
                        self.pivot + (-c, c, 0), self.pivot + (-c, -c, 0)])
        hs.append(box)
        return hs

    def _hit(self, view, sx, sy) -> int:
        p = np.array([sx, sy], float)
        best, k = 9.0, -1
        for i, h in enumerate(self.handles(view)):
            s, ok = view.vc.to_screen(h)
            for a, b, oa, ob in zip(s[:-1], s[1:], ok[:-1], ok[1:]):
                if oa and ob:
                    d = _seg_dist(p, a, b)
                    if d < best:
                        best, k = d, i
        if self.mode == "scale" and k in (0, 1, 2):
            k = 3  # scale is uniform: any handle scales everything
        return k

    # ------------------------------------------------------------- events

    def hover(self, view, e, sx, sy) -> bool:
        if self.drag is None:
            self.pivot = self._pivot()
            k = self._hit(view, sx, sy)
            if k != self.hot:
                self.hot = k
                return True
        return False

    def press(self, view, e, sx, sy) -> bool:
        self.pivot = self._pivot()
        k = self._hit(view, sx, sy)
        if k < 0:
            return False
        self.hot = k
        self.drag = {"k": k, "start": (sx, sy), "param": self._axis_param(view, k, sx, sy),
                     "angle": self._screen_angle(view, sx, sy)}
        return True

    def _axis_param(self, view, k, sx, sy):
        if k > 2:
            return None
        o, d = view.vc.ray(sx, sy)
        a = _AX[k]
        # closest point between the mouse ray and the axis line through the pivot
        w0 = self.pivot - o
        b = np.dot(a, d)
        den = 1 - b * b
        if den < 1e-9:
            return None
        return float((b * np.dot(d, w0) - np.dot(a, w0)) / den)

    def _screen_angle(self, view, sx, sy) -> float:
        c, _ = view.vc.to_screen(self.pivot[None])
        return float(np.arctan2(sy - c[0, 1], sx - c[0, 0]))

    def current(self, view, sx, sy) -> np.ndarray:
        d = self.drag
        k = d["k"]
        if self.mode == "move":
            if k == 3:
                # free move in the view plane
                ps = view.vc.pixel_size_at(self.pivot)
                v = view.vc.view_matrix()
                dx, dy = sx - d["start"][0], sy - d["start"][1]
                t = v[0, :3] * dx * ps - v[1, :3] * dy * ps
            else:
                p0, p1 = d["param"], self._axis_param(view, k, sx, sy)
                t = _AX[k] * ((p1 - p0) if p0 is not None and p1 is not None else 0.0)
            return orient.similarity(1.0, None, t)
        if self.mode == "rotate":
            if k == 3:
                axis = -view.vc.forward() if view.vc.kind != "camera" else view.vc.view_matrix()[2, :3]
            else:
                axis = _AX[k]
            ang = self._screen_angle(view, sx, sy) - d["angle"]
            # screen y is down: a clockwise drag on screen is a positive angle here
            toward = np.dot(axis, view.vc.eye() - self.pivot) > 0 if view.vc.kind != "top" else axis[1] > 0
            ang = -ang if toward else ang
            from scipy.spatial.transform import Rotation

            R = Rotation.from_rotvec(axis / np.linalg.norm(axis) * ang).as_matrix()
            return orient.about(orient.similarity(1.0, R), self.pivot)
        s = float(np.exp((sx - d["start"][0]) / 150.0))
        return orient.about(orient.similarity(s), self.pivot)

    def move(self, view, e, sx, sy) -> None:
        if self.drag is not None:
            self.ctx.preview_xform = self.current(view, sx, sy)
            self.ctx.changed.emit()

    def release(self, view, e, sx, sy) -> None:
        if self.drag is None:
            return
        S = self.current(view, sx, sy)
        self.drag = None
        self.ctx.preview_xform = None
        if not np.allclose(S, np.eye(4), atol=1e-12):
            orient.apply_scene_transform(self.ctx.session, S, self.label)
        self.ctx.changed.emit()

    # ------------------------------------------------------------- drawing

    def draw_gl(self, r, view) -> None:
        if self.drag is None:
            self.pivot = self._pivot()
        mvp = view.vc.mvp()
        piv = self.pivot
        if self.ctx.preview_xform is not None:
            piv = self.ctx.preview_xform[:3, :3] @ piv + self.ctx.preview_xform[:3, 3]
        for i, h in enumerate(self.handles(view)):
            h = h - self.pivot + piv
            col = _HOT if i == self.hot else (_COL[i] if i < 3 else (0.9, 0.9, 0.9, 1.0))
            seg = np.repeat(h, 2, axis=0)[1:-1]
            r.lines(mvp, seg, col, 2.0, depth=False)
