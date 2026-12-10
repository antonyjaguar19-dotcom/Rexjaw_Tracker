"""Move, rotate and scale 3D models in a 3D view, with Maya's keys.

    Q select   W move   E rotate   R scale     (mouse over a 3D view)

Handles: red, green, blue for X, Y, Z; the box in the middle moves freely in the
view plane, rotates around the view direction, or scales evenly. Move uses the
world axes; rotate and scale use the axes of the last selected model. A drag is
previewed and becomes one undo step on release; Esc drops it.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import orient, xform
from rexjaw.core.solve.transforms import euler_to_matrix, matrix_to_euler
from rexjaw.ui.view3d.manipulator import _AX, _COL, _HOT, SceneManipulator

LABELS = {"move": "Move", "rotate": "Rotate", "scale": "Scale"}
ORDER = "ZXY"            # a mesh's rotation order
MIN_SCALE = 1e-4


class MeshManipulator(SceneManipulator):
    def __init__(self, ctx, mode: str = "move"):
        super().__init__(ctx, mode)
        self.axes = _AX          # self.size: + and - change it

    @property
    def label(self) -> str:
        return f"{LABELS[self.mode]} model" if self.meshes() else f"{LABELS[self.mode]}: click a model"

    def meshes(self) -> list:
        """Selected models; those that contain survey data stay where they are."""
        return [m for m in self.ctx.selected_meshes() if not getattr(m, "survey", False)]

    # ----------------------------------------------------------- geometry

    def _pivot(self) -> np.ndarray:
        ms = self.meshes()
        if not ms:
            return np.zeros(3)
        local = self.mode != "move" or getattr(self.ctx, "manip_local", False)   # 3D Orientation's "Local"
        self.axes = self._local_axes(ms[-1]) if local else _AX
        return np.mean([self.ctx.mesh_world(m)[:3, 3] for m in ms], 0)

    def _local_axes(self, mesh) -> np.ndarray:
        return (self._parent(mesh)[:3, :3] @ euler_to_matrix(self._values(mesh)[1], ORDER)).T

    def _parent(self, mesh) -> np.ndarray:
        g = self.ctx.project.try_find(mesh.group_id) if mesh.group_id else None
        return xform.group_to_world(self.ctx.project, g, self.ctx.frame) if g is not None else np.eye(4)

    def _values(self, mesh):
        v = self.ctx.mesh_preview.get(mesh.id)
        return v if v is not None else (mesh.translate, mesh.rotate, mesh.scale)

    def _ring(self, axis: int, r: float, n: int = 64) -> np.ndarray:
        a = np.linspace(0, 2 * np.pi, n + 1)
        u, v = self.axes[(axis + 1) % 3], self.axes[(axis + 2) % 3]
        return self.pivot + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)

    def handles(self, view) -> list[np.ndarray]:
        L = self._size(view)
        if self.mode == "rotate":
            hs = [self._ring(i, L) for i in range(3)]
        else:
            hs = [np.array([self.pivot + 0.14 * L * self.axes[i], self.pivot + L * self.axes[i]]) for i in range(3)]
        # the centre box faces the view, so it can be hit from every side
        m = view.vc.view_matrix()
        x, y, c = m[0, :3], m[1, :3], L * 0.11
        hs.append(np.array([self.pivot + c * (a * x + b * y)
                            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]))
        return hs

    def _hit(self, view, sx, sy) -> int:
        if not self.meshes():
            return -1
        # inside the centre box counts as the box
        s, ok = view.vc.to_screen(self.handles(view)[3][:4])
        if ok.all() and s[:, 0].min() <= sx <= s[:, 0].max() and s[:, 1].min() <= sy <= s[:, 1].max():
            return 3
        mode, self.mode = self.mode, "move" if self.mode == "scale" else self.mode   # per-axis scale
        try:
            return super()._hit(view, sx, sy)
        finally:
            self.mode = mode

    def _axis_param(self, view, k, sx, sy):
        if k > 2:
            return None
        o, d = view.vc.ray(sx, sy)
        a = self.axes[k]
        w0 = self.pivot - o
        b = np.dot(a, d)
        den = 1 - b * b
        if den < 1e-9:
            return None
        return float((b * np.dot(d, w0) - np.dot(a, w0)) / den)

    def _ring_angle(self, view, k, sx, sy):
        """Angle of the mouse on a ring's plane, None when the plane is seen edge-on."""
        if k > 2:
            return None
        o, d = view.vc.ray(sx, sy)
        n, u, v = self.axes[k], self.axes[(k + 1) % 3], self.axes[(k + 2) % 3]
        slope = float(np.dot(n, d))
        if abs(slope) < 0.12:
            return None
        t = float(np.dot(n, self.pivot - o)) / slope
        w = o + t * d - self.pivot
        return float(np.arctan2(np.dot(w, v), np.dot(w, u)))

    # -------------------------------------------------------------- values

    def _delta(self, view, sx, sy) -> np.ndarray:
        """World transform of a move or rotate drag."""
        d, k = self.drag, self.drag["k"]
        if self.mode == "move":
            if k == 3:
                ps = view.vc.pixel_size_at(self.pivot)
                v = view.vc.view_matrix()
                dx, dy = sx - d["start"][0], sy - d["start"][1]
                return orient.similarity(1.0, None, v[0, :3] * dx * ps - v[1, :3] * dy * ps)
            p0, p1 = d["param"], self._axis_param(view, k, sx, sy)
            return orient.similarity(1.0, None, self.axes[k] * ((p1 - p0) if None not in (p0, p1) else 0.0))
        from scipy.spatial.transform import Rotation

        back = view.vc.view_matrix()[2, :3]          # points from the scene to the viewer
        axis = back if k == 3 else self.axes[k]
        a0, a1 = d.get("ring"), self._ring_angle(view, k, sx, sy)
        if a0 is not None and a1 is not None:       # the grabbed spot stays under the cursor
            R = Rotation.from_rotvec(axis * (a1 - a0)).as_matrix()
            return orient.about(orient.similarity(1.0, R), self.pivot)
        ang = self._screen_angle(view, sx, sy) - d["angle"]
        ang = -ang if np.dot(axis, back) > 0 else ang      # screen y points down
        R = Rotation.from_rotvec(axis / np.linalg.norm(axis) * ang).as_matrix()
        return orient.about(orient.similarity(1.0, R), self.pivot)

    def _factors(self, view, sx, sy) -> np.ndarray:
        d, k = self.drag, self.drag["k"]
        if k == 3:
            return np.full(3, float(np.exp((sx - d["start"][0]) / 120.0)))
        out = np.ones(3)
        p0, p1 = d["param"], self._axis_param(view, k, sx, sy)
        if p0 is not None and p1 is not None and abs(p0) > 1e-9:
            out[k] = max(p1 / p0, 0.01)
        return out

    def values(self, view, sx, sy) -> dict:
        """mesh id -> (translate, rotate, scale) at this mouse position."""
        out = {}
        if self.mode == "scale":
            f = self._factors(view, sx, sy)
            for m in self.meshes():
                s = np.asarray(m.scale, float) * f
                s = np.where(np.abs(s) < MIN_SCALE, MIN_SCALE, s)
                out[m.id] = (tuple(m.translate), tuple(m.rotate), tuple(float(v) for v in s))
            return out
        D = self._delta(view, sx, sy)
        for m in self.meshes():
            P = self._parent(m)
            Pr = P[:3, :3]
            pos = (np.linalg.inv(P) @ D @ P @ np.r_[np.asarray(m.translate, float), 1.0])[:3]
            rot = tuple(m.rotate)
            if self.mode == "rotate":
                R = Pr.T @ D[:3, :3] @ Pr @ euler_to_matrix(m.rotate, ORDER)
                rot = tuple(float(v) for v in matrix_to_euler(R, ORDER, near=np.asarray(m.rotate, float)))
            out[m.id] = (tuple(float(v) for v in pos), rot, tuple(m.scale))
        return out

    # -------------------------------------------------------------- events

    def press(self, view, e, sx, sy) -> bool:
        if not self.meshes() or not super().press(view, e, sx, sy):
            return False
        if self.mode == "rotate":
            self.drag["ring"] = self._ring_angle(view, self.drag["k"], sx, sy)
        return True

    def move(self, view, e, sx, sy) -> None:
        if self.drag is not None:
            # the axes and pivot stay as they were when the drag started
            self.ctx.mesh_preview = self.values(view, sx, sy)
            self.ctx.changed.emit()

    def release(self, view, e, sx, sy) -> None:
        if self.drag is None:
            return
        vals = self.values(view, sx, sy)
        self.cancel()
        edits = []
        for mid, (t, r, s) in vals.items():
            m = self.ctx.project.try_find(mid)
            for attr, new in (("translate", t), ("rotate", r), ("scale", s)):
                if m is not None and not np.allclose(getattr(m, attr), new, atol=1e-9):
                    edits.append((mid, attr, new))
        n = len(vals)
        self.ctx.session.set_attrs(edits, label=f"{LABELS[self.mode]} {'model' if n == 1 else f'{n} models'}")
        self.ctx.changed.emit()

    def cancel(self) -> None:
        self.drag = None
        self.ctx.mesh_preview = {}
        self.ctx.changed.emit()

    # -------------------------------------------------------------- drawing

    def _tip(self, i: int, L: float) -> np.ndarray:
        """Segments of an axis end: an arrow head (move) or a small box (scale)."""
        a, u, v = self.axes[i], self.axes[(i + 1) % 3], self.axes[(i + 2) % 3]
        end, c = self.pivot + L * a, L * 0.045
        ring = [end + c * (p * u + q * v) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        seg = []
        if self.mode == "move":
            top = end + 0.16 * L * a
            for k in range(4):
                seg += [ring[k], top, ring[k], ring[(k + 1) % 4]]
        else:
            far = [q + 2 * c * a for q in ring]
            for k in range(4):
                seg += [ring[k], ring[(k + 1) % 4], far[k], far[(k + 1) % 4], ring[k], far[k]]
        return np.array(seg)

    def draw_gl(self, r, view) -> None:
        if not self.meshes():
            return
        keep, axes = self.pivot, self.axes
        if self.drag is None:
            self.pivot = self._pivot()
        elif self.mode == "move":
            self.pivot = np.mean([self.ctx.mesh_world(m)[:3, 3] for m in self.meshes()], 0)
        mvp, L = view.vc.mvp(), self._size(view)
        for i, h in enumerate(self.handles(view)):
            col = _HOT if i == self.hot else (_COL[i] if i < 3 else (0.92, 0.92, 0.9, 1.0))
            r.lines(mvp, np.repeat(h, 2, axis=0)[1:-1], col, 2.0, depth=False)
            if i < 3 and self.mode != "rotate":
                r.lines(mvp, self._tip(i, L), col, 2.0, depth=False)
        if self.drag is not None:
            self.pivot, self.axes = keep, axes
