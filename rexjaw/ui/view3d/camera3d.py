"""View cameras for the 3D panes: orbit perspective, orthographic top/front/side,
and through-camera (the solved camera with the plate's pinhole). No Qt, no GL.

All matrices are 4x4 float64 for column vectors (OpenGL style, transpose when
uploading row-major). Screen coordinates are widget pixels, origin top-left.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.geometry.xform import CameraView

KINDS = ("perspective", "top", "front", "side", "camera")
LABELS = {"perspective": "3D", "top": "Top", "front": "Front", "side": "Side", "camera": "Through camera"}

# Ortho views: (view direction the eye looks along, up vector)
_ORTHO = {
    "top": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
    "front": (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
    "side": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
}


def look_at(eye, target, up) -> np.ndarray:
    """World-to-view matrix (view looks down -Z)."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f) or 1.0
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:
        s = np.cross(f, [0.0, 0.0, 1.0] if abs(f[1]) > 0.9 else [0.0, 1.0, 0.0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_y_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2] = -(far + near) / (far - near)
    m[2, 3] = -2 * far * near / (far - near)
    m[3, 2] = -1
    return m


def ortho(half_h: float, aspect: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 0] = 1.0 / (half_h * aspect)
    m[1, 1] = 1.0 / half_h
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


@dataclass
class ViewCamera:
    kind: str = "perspective"
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    distance: float = 1000.0
    yaw: float = 35.0          # degrees about world Y (0 = looking down -Z)
    pitch: float = -25.0       # degrees, negative looks down
    fov_y: float = 40.0
    ortho_half: float = 500.0  # half height of an ortho view, scene units
    ortho: bool | None = None  # None = kind default (_ORTHO); True/False overrides Persp mode
    width: int = 800
    height: int = 600
    # through-camera: the solved camera at the current frame, plus a 2D zoom/pan
    shot: CameraView | None = None
    film_zoom: float = 1.0
    film_pan: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # through-camera with the lens (3DE lineup style): the raw plate, and the 3D
    # bent by the lens; screen mapping and picking go through distort/undistort.
    lens_distort: bool = False
    # set only while the 3D is drawn off screen in ideal (undistorted) plate
    # pixels: the (x0, y0, x1, y1) ideal rect the offscreen target covers
    fbo_ideal: tuple[float, float, float, float] | None = None

    # ------------------------------------------------------------- matrices

    def resize(self, w: int, h: int) -> None:
        self.width, self.height = max(1, int(w)), max(1, int(h))

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def is_ortho(self) -> bool:
        return (self.kind in _ORTHO) if self.ortho is None else bool(self.ortho)

    def set_ortho(self, on: bool) -> None:
        on = bool(on)
        if on == self.is_ortho:
            return
        tan_half = max(1e-6, float(np.tan(np.radians(self.fov_y) / 2)))
        if on:
            self.ortho_half = float(np.clip(self.distance * tan_half, 1e-3, 1e8))
        else:
            self.distance = float(np.clip(self.ortho_half / tan_half, 1e-3, 1e9))
        self.ortho = on

    def forward(self) -> np.ndarray:
        if self.kind in _ORTHO:
            return _ORTHO[self.kind][0].copy()
        y, p = np.radians(self.yaw), np.radians(self.pitch)
        return np.array([-np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])

    def eye(self) -> np.ndarray:
        if self.kind == "camera" and self.shot is not None:
            return self.shot.center
        return self.target - self.forward() * self.distance

    def view_matrix(self) -> np.ndarray:
        if self.kind == "camera" and self.shot is not None:
            return self.shot.world2cam
        up = _ORTHO[self.kind][1] if self.kind in _ORTHO else np.array([0.0, 1.0, 0.0])
        return look_at(self.eye(), self.target, up)

    clip_range: tuple[float, float] | None = None   # the project's clipping planes, when set

    def clip(self) -> tuple[float, float]:
        if self.is_ortho:
            return -1e6, 1e6
        if self.kind == "camera" and self.clip_range is not None:
            near, far = self.clip_range
            if 0 < near < far:
                return near, far
        d = max(self.distance, 1e-3)
        return max(d * 1e-3, 0.01), d * 1e3 + 1e5

    def plate_rect(self) -> tuple[float, float, float, float]:
        """Through-camera: widget rect (x0, y0, x1, y1) covered by the plate."""
        s = self.shot
        if s is None:
            return 0.0, 0.0, float(self.width), float(self.height)
        pa = float(getattr(s.camera, "pixel_aspect", 1.0) or 1.0)  # anamorphic: wider pixels
        fit = min(self.width / (s.width * pa), self.height / s.height) * 0.95 * self.film_zoom
        w, h = s.width * pa * fit, s.height * fit
        cx = self.width / 2 + self.film_pan[0]
        cy = self.height / 2 + self.film_pan[1]
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    @property
    def distorting(self) -> bool:
        """Through-camera with the lens applied (the plate is shown as shot)."""
        return (self.kind == "camera" and self.shot is not None and self.lens_distort
                and self.shot.distorting)

    def plate_to_widget(self, px) -> np.ndarray:
        """Plate pixels (full res, top-left origin) to widget pixels."""
        x0, y0, x1, y1 = self.plate_rect()
        px = np.asarray(px, np.float64).reshape(-1, 2)
        return np.stack([x0 + px[:, 0] / self.shot.width * (x1 - x0),
                         y0 + px[:, 1] / self.shot.height * (y1 - y0)], 1)

    def widget_to_plate(self, xy) -> np.ndarray:
        x0, y0, x1, y1 = self.plate_rect()
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return np.stack([(xy[:, 0] - x0) / max(1e-9, x1 - x0) * self.shot.width,
                         (xy[:, 1] - y0) / max(1e-9, y1 - y0) * self.shot.height], 1)

    def proj_matrix(self) -> np.ndarray:
        near, far = self.clip()
        if self.kind == "camera" and self.shot is not None and self.fbo_ideal is not None:
            # offscreen: the ideal plate rect fbo_ideal fills the whole target
            p = self.shot.gl_projection(max(near, 0.1), far)
            W, H = float(self.shot.width), float(self.shot.height)
            ix0, iy0, ix1, iy1 = self.fbo_ideal
            iw, ih = max(1e-9, ix1 - ix0), max(1e-9, iy1 - iy0)
            a = np.array([[W / iw, 0, 0, W / iw - 1 - 2 * ix0 / iw],
                          [0, H / ih, 0, 1 - H / ih + 2 * iy0 / ih],
                          [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
            return a @ p
        if self.kind == "camera" and self.shot is not None:
            p = self.shot.gl_projection(max(near, 0.1), far)
            # map plate NDC into the plate rect inside the widget
            x0, y0, x1, y1 = self.plate_rect()
            sx, sy = (x1 - x0) / self.width, (y1 - y0) / self.height
            ox = (x0 + x1) / self.width - 1
            oy = 1 - (y0 + y1) / self.height
            a = np.array([[sx, 0, 0, ox], [0, sy, 0, oy], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
            return a @ p
        if self.is_ortho:
            return ortho(self.ortho_half, self.aspect, near, far)
        return perspective(self.fov_y, self.aspect, near, far)

    def mvp(self) -> np.ndarray:
        return self.proj_matrix() @ self.view_matrix()

    # ------------------------------------------------------- screen mapping

    def to_screen(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Widget pixels of world points and a mask of points in front of the eye."""
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        h = np.c_[p, np.ones(len(p))] @ self.mvp().T
        w = h[:, 3]
        ok = w > 1e-12 if not self.is_ortho else np.ones(len(p), bool)
        ws = np.where(ok, w, 1.0)
        x = (h[:, 0] / ws + 1) * 0.5 * self.width
        y = (1 - h[:, 1] / ws) * 0.5 * self.height
        out = np.stack([x, y], 1)
        out[~ok] = np.nan
        if self.distorting and self.fbo_ideal is None and ok.any():
            out[ok] = self.plate_to_widget(self.shot.distort(self.widget_to_plate(out[ok])))
        return out, ok

    def ray(self, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
        """World ray (origin, unit direction) through a widget pixel."""
        if self.distorting and self.fbo_ideal is None:
            sx, sy = self.plate_to_widget(self.shot.undistort(self.widget_to_plate([(sx, sy)])))[0]
        inv = np.linalg.inv(self.mvp())
        nx, ny = 2 * sx / self.width - 1, 1 - 2 * sy / self.height
        a = inv @ np.array([nx, ny, -1.0, 1.0])
        b = inv @ np.array([nx, ny, 1.0, 1.0])
        a, b = a[:3] / a[3], b[:3] / b[3]
        d = b - a
        d /= np.linalg.norm(d) or 1.0
        return a, d

    def pixel_size_at(self, point) -> float:
        """World units per widget pixel at a point (for handles and picking)."""
        if self.kind == "camera" and self.shot is not None:
            depth = max(1e-6, -(self.shot.world2cam @ np.r_[point, 1.0])[2])
            x0, _y0, x1, _y1 = self.plate_rect()
            return depth / self.shot.fx * self.shot.width / max(1.0, x1 - x0)
        if self.is_ortho:
            return 2 * self.ortho_half / self.height
        depth = max(1e-6, float(np.dot(np.asarray(point) - self.eye(), self.forward())))
        return 2 * depth * np.tan(np.radians(self.fov_y) / 2) / self.height

    # ---------------------------------------------------------- navigation

    def orbit(self, dx: float, dy: float) -> None:
        if self.kind != "perspective":
            return
        self.yaw -= dx * 0.3
        self.pitch = float(np.clip(self.pitch - dy * 0.3, -89.5, 89.5))

    def pan(self, dx: float, dy: float) -> None:
        if self.kind == "camera":
            self.film_pan = self.film_pan + (dx, dy)
            return
        s = self.pixel_size_at(self.target)
        v = self.view_matrix()
        right, up = v[0, :3], v[1, :3]
        self.target = self.target - right * dx * s + up * dy * s

    def dolly(self, steps: float, about=None) -> None:
        """Zoom in (steps > 0) or out; about = widget pixel to zoom towards."""
        f = 0.85 ** steps
        if self.kind == "camera":
            self.film_zoom = float(np.clip(self.film_zoom / f, 0.05, 200))
            return
        if self.is_ortho:
            if about is not None:
                before = self.ray(*about)[0]
                self.ortho_half = float(np.clip(self.ortho_half * f, 1e-3, 1e8))
                after = self.ray(*about)[0]
                self.target = self.target + (before - after)
            else:
                self.ortho_half = float(np.clip(self.ortho_half * f, 1e-3, 1e8))
            return
        self.distance = float(np.clip(self.distance * f, 1e-3, 1e9))

    def frame_points(self, pts, margin: float = 1.25) -> None:
        """Look at the bounding sphere of pts so all of them fit."""
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        p = p[np.all(np.isfinite(p), 1)]
        if not len(p):
            return
        lo, hi = p.min(0), p.max(0)
        c = (lo + hi) / 2
        r = max(float(np.linalg.norm(hi - lo)) / 2, 1.0)
        if self.kind == "camera":
            self.film_zoom, self.film_pan = 1.0, np.zeros(2)
            return
        self.target = c
        if self.is_ortho:
            self.ortho_half = r * margin / min(1.0, self.aspect)
        else:
            half = np.radians(self.fov_y) / 2
            half = min(half, np.arctan(np.tan(half) * self.aspect))
            self.distance = r * margin / np.sin(half)

    def take_pose_from(self, shot: CameraView) -> None:
        """Become a perspective view at the solved camera's position and direction."""
        fwd = -shot.cam2world[:3, 2]
        self.kind = "perspective"
        self.ortho = False
        self.pitch = float(np.degrees(np.arcsin(np.clip(fwd[1], -1, 1))))
        self.yaw = float(np.degrees(np.arctan2(-fwd[0], -fwd[2])))
        self.target = shot.center + fwd * self.distance
        self.fov_y = float(np.degrees(2 * np.arctan(shot.height / 2 / shot.fy)))
