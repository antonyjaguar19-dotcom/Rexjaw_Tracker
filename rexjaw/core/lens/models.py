"""Lens distortion models.

Written from published mathematical descriptions (Brown-Conrady radial and
decentering distortion, the polar-harmonic anamorphic polynomial, equisolid
fisheye projection); the order of the steps was settled by feeding coordinates
through the LD_3DE4 nodes and comparing (tests/test_lens_ld_nodes.py). Parameter names and their order follow the names the
industry lens-distortion plugins use, so values can be copied across.

Shared conventions of every model here:

* Coordinates are *diagonally normalised*: origin at the lens centre (plate
  centre plus Lens.center_offset, in mm, x right / y up), x right, **y up**,
  in millimetres on the filmback divided by half the filmback diagonal. The
  filmback height used is the one implied by the plate, filmback width and
  pixel aspect (h = H * fb_w / (W * pixel_aspect)), matching the pixel
  focal rule in docs/CONVENTIONS.md.
* The model polynomial maps **distorted -> undistorted** (plate -> ideal),
  as the industry models do. ``undistort`` evaluates it directly;
  ``distort`` inverts it with a damped 2D Newton iteration. Points with no
  inverse (beyond the fold of a pincushion lens, beyond 90 degrees on a
  fisheye) come back as NaN.

The same formulas are implemented in C++ (cpp/modules/lens/lens_models.cpp);
this NumPy version is the fallback and the reference the tests compare with.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping

import numpy as np

from rexjaw.core.lens import LensContext, LensModel, ParamSpec, backend, register

NEWTON_TOL = 1e-13      # normalised units (about 1e-10 px)
NEWTON_ITERS = 60
STEPS = 32                # from the lens centre outwards, where Newton alone is not sure


def frame_geometry(ctx: LensContext) -> tuple[float, float, float, float, float, float]:
    """(cx, cy, mm_per_px_x, mm_per_px_y, r_diag_mm, focal_normalised)."""
    w, h = float(ctx.width_px), float(ctx.height_px)
    fbw = float(ctx.filmback_mm[0]) if ctx.filmback_mm[0] > 0 else 36.0
    pa = float(ctx.pixel_aspect) if ctx.pixel_aspect > 0 else 1.0
    sx = fbw / w
    sy = sx / pa
    r = 0.5 * math.hypot(fbw, h * sy)
    cx = w / 2 + ctx.center_offset_mm[0] / sx
    cy = h / 2 - ctx.center_offset_mm[1] / sy
    return cx, cy, sx, sy, r, float(ctx.focal_mm) / r


def _aspect(ctx: LensContext) -> float:
    return float(ctx.pixel_aspect) if ctx.pixel_aspect > 0 else 1.0


def ctx_array(ctx: LensContext) -> np.ndarray:
    """Context packed for the C++ module."""
    return np.array([ctx.width_px, ctx.height_px, ctx.filmback_mm[0], ctx.pixel_aspect,
                     ctx.center_offset_mm[0], ctx.center_offset_mm[1], ctx.focal_mm], np.float64)


def to_norm(xy: np.ndarray, ctx: LensContext) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, sx, sy, r, _ = frame_geometry(ctx)
    return (xy[..., 0] - cx) * (sx / r), -(xy[..., 1] - cy) * (sy / r)


def from_norm(x: np.ndarray, y: np.ndarray, ctx: LensContext) -> np.ndarray:
    cx, cy, sx, sy, r, _ = frame_geometry(ctx)
    return np.stack([cx + x * (r / sx), cy - y * (r / sy)], -1)


# --------------------------------------------------------------- base class


class PolyLensModel(LensModel):
    """A model given by its plate -> ideal function in normalised coordinates."""

    cpp_id = -1

    def vector(self, p: Mapping[str, float]) -> np.ndarray:
        return np.array([float(p.get(s.name, s.default)) for s in self.params], np.float64)

    def f(self, x: np.ndarray, y: np.ndarray, v: np.ndarray, fn: float, pa: float = 1.0):
        """Undistort in normalised coordinates; v = parameter vector, pa = pixel aspect."""
        raise NotImplementedError

    # -- public interface
    def undistort(self, xy, p, ctx):
        xy = np.asarray(xy, np.float64)
        v = self.vector(p)
        be = backend.active()
        if be != "numpy" and xy.size:
            mod = backend.cpp_module()
            out = mod.undistort(self.cpp_id, v, ctx_array(ctx), np.ascontiguousarray(xy.reshape(-1, 2)),
                                be == "ldpk")
            return out.reshape(xy.shape)
        x, y = to_norm(xy, ctx)
        ux, uy = self.f(x, y, v, frame_geometry(ctx)[5], _aspect(ctx))
        return from_norm(ux, uy, ctx)

    def distort(self, xy, p, ctx):
        xy = np.asarray(xy, np.float64)
        v = self.vector(p)
        be = backend.active()
        if be != "numpy" and xy.size:
            mod = backend.cpp_module()
            out = mod.distort(self.cpp_id, v, ctx_array(ctx), np.ascontiguousarray(xy.reshape(-1, 2)),
                              be == "ldpk")
            return out.reshape(xy.shape)
        ux, uy = to_norm(xy, ctx)
        fn, pa = frame_geometry(ctx)[5], _aspect(ctx)
        dx, dy = inverse(lambda a, b: self.f(a, b, v, fn, pa), ux, uy)
        return from_norm(dx, dy, ctx)

    def grid(self, p, ctx, direction: str, x0: float, y0: float, dx: float, dy: float,
             nx: int, ny: int) -> np.ndarray:
        """Evaluate distort or undistort on a regular grid of pixel positions
        x0 + i*dx, y0 + j*dy. Returns float32 (ny, nx, 2) plate pixels."""
        if direction not in ("distort", "undistort"):
            raise ValueError("direction must be 'distort' or 'undistort'")
        be = backend.active()
        if be != "numpy":
            mod = backend.cpp_module()
            return mod.grid(self.cpp_id, self.vector(p), ctx_array(ctx), int(direction == "distort"),
                            float(x0), float(y0), float(dx), float(dy), int(nx), int(ny), be == "ldpk")
        return _numpy_grid(self, p, ctx, direction, x0, y0, dx, dy, nx, ny)


def _numpy_grid(model, p, ctx, direction, x0, y0, dx, dy, nx, ny) -> np.ndarray:
    out = np.empty((ny, nx, 2), np.float32)
    xs = x0 + np.arange(nx) * dx
    fn = getattr(model, direction)
    rows = max(1, 400_000 // max(1, nx))
    for j0 in range(0, ny, rows):
        j1 = min(ny, j0 + rows)
        ys = y0 + np.arange(j0, j1) * dy
        gx, gy = np.meshgrid(xs, ys)
        out[j0:j1] = fn(np.stack([gx, gy], -1), p, ctx)
    return out


def inverse(f: Callable, ux: np.ndarray, uy: np.ndarray):
    """Solve f(d) = u for d, elementwise; NaN where there is no inverse. A
    strongly bent lens folds over further out and has more than one solution: the
    one that counts is connected to the lens centre. Where the direct solution is
    not, it is followed from the centre outwards."""
    ux, uy = np.asarray(ux, np.float64), np.asarray(uy, np.float64)
    shape = ux.shape
    ux, uy = ux.reshape(-1), uy.reshape(-1)

    def opens(x, y, h=1e-6):
        (a, b), (c, d), (g, k), (l_, m) = f(x + h, y), f(x - h, y), f(x, y + h), f(x, y - h)
        return (a - c) * (k - m) - (g - l_) * (b - d) > 0

    with np.errstate(invalid="ignore", over="ignore"):
        dx, dy = newton_inverse(f, ux, uy)
        ok = np.isfinite(dx) & opens(dx, dy) & opens(0.75 * dx, 0.75 * dy) & opens(0.5 * dx, 0.5 * dy)
        a = np.flatnonzero(~ok)
        dx[a] = dy[a] = np.nan
        x, y = np.zeros(a.size), np.zeros(a.size)
        for k in range(1, STEPS + 1):
            if a.size == 0:
                break
            s = k / STEPS
            x, y = newton_inverse(f, s * ux[a], s * uy[a], start=(x, y))
            on = np.isfinite(x) & opens(x, y)
            a, x, y = a[on], x[on], y[on]
        dx[a], dy[a] = x, y
    return dx.reshape(shape), dy.reshape(shape)


def newton_inverse(f: Callable, ux: np.ndarray, uy: np.ndarray, h: float = 1e-6, start=None):
    """Damped Newton with a central difference Jacobian, from `start` (the
    default: u itself). Non-converged points are NaN."""
    ux = np.asarray(ux, np.float64)
    uy = np.asarray(uy, np.float64)
    shape = ux.shape
    ux, uy = ux.reshape(-1), uy.reshape(-1)
    dx, dy = (ux.copy(), uy.copy()) if start is None else (start[0].copy(), start[1].copy())
    done = np.zeros(ux.shape, bool)
    fx, fy = f(dx, dy)
    # start inside the model's domain (a fisheye is undefined far out)
    for _ in range(40):
        out = ~(np.isfinite(fx) & np.isfinite(fy))
        if not out.any():
            break
        dx[out] *= 0.7
        dy[out] *= 0.7
        fx[out], fy[out] = f(dx[out], dy[out])
    err = (fx - ux) ** 2 + (fy - uy) ** 2
    done |= err < NEWTON_TOL ** 2
    for _ in range(NEWTON_ITERS):
        a = np.flatnonzero(~done & np.isfinite(err))
        if a.size == 0:
            break
        x, y = dx[a], dy[a]
        rx, ry = fx[a] - ux[a], fy[a] - uy[a]
        px, py = f(x + h, y)
        mx, my = f(x - h, y)
        qx, qy = f(x, y + h)
        nx_, ny_ = f(x, y - h)
        j11, j21 = (px - mx) / (2 * h), (py - my) / (2 * h)
        j12, j22 = (qx - nx_) / (2 * h), (qy - ny_) / (2 * h)
        det = j11 * j22 - j12 * j21
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = (j22 * rx - j12 * ry) / det
            sy = (-j21 * rx + j11 * ry) / det
        e0 = rx * rx + ry * ry
        lam = np.ones(a.size)
        nxv, nyv = x - sx, y - sy
        gx, gy = f(nxv, nyv)
        e1 = (gx - ux[a]) ** 2 + (gy - uy[a]) ** 2
        for _ in range(10):  # backtracking where the full step made things worse
            bad = ~(e1 < e0)
            if not bad.any():
                break
            lam[bad] *= 0.5
            nxv[bad] = x[bad] - lam[bad] * sx[bad]
            nyv[bad] = y[bad] - lam[bad] * sy[bad]
            gx[bad], gy[bad] = f(nxv[bad], nyv[bad])
            e1[bad] = (gx[bad] - ux[a][bad]) ** 2 + (gy[bad] - uy[a][bad]) ** 2
        improved = e1 < e0
        stuck = ~improved
        upd = a[improved]
        dx[upd], dy[upd] = nxv[improved], nyv[improved]
        fx[upd], fy[upd] = gx[improved], gy[improved]
        err[upd] = e1[improved]
        done[upd] |= e1[improved] < NEWTON_TOL ** 2
        # a point that cannot improve has either converged to machine
        # precision or has no inverse
        st = a[stuck]
        done[st] = True
    bad = ~(err < (1e3 * NEWTON_TOL) ** 2)
    dx[bad] = np.nan
    dy[bad] = np.nan
    return dx.reshape(shape), dy.reshape(shape)


# ------------------------------------------------------------------- models

def _c(name, label=None, lo=-1.0, hi=1.0, default=0.0, unit="", decimals=6):
    return ParamSpec(name, label or name, default, lo, hi, unit, decimals)


class Classic(PolyLensModel):
    """Classic model: quadratic + quartic radial distortion with an anamorphic
    squeeze and separate horizontal/vertical curvature (mixed terms)."""

    name = "classic"
    label = "Classic (spherical / mild anamorphic)"
    cpp_id = 0
    params = (
        _c("Distortion", lo=-0.5, hi=0.5),
        _c("Anamorphic Squeeze", lo=0.25, hi=4.0, default=1.0),
        _c("Curvature X", lo=-0.5, hi=0.5),
        _c("Curvature Y", lo=-0.5, hi=0.5),
        _c("Quartic Distortion", lo=-0.5, hi=0.5),
    )

    def f(self, x, y, v, fn, pa=1.0):
        ld, sq, kx, ky, qu = v
        x2, y2 = x * x, y * y
        cxx, cxy = ld / sq, (ld + kx) / sq
        cyx, cyy = ld + ky, ld
        cxxx, cxxy, cxyy = qu / sq, 2 * qu / sq, qu / sq
        cyxx, cyyx, cyyy = qu, 2 * qu, qu
        ux = x * (1 + cxx * x2 + cxy * y2 + cxxx * x2 * x2 + cxxy * x2 * y2 + cxyy * y2 * y2)
        uy = y * (1 + cyx * x2 + cyy * y2 + cyxx * x2 * x2 + cyyx * x2 * y2 + cyyy * y2 * y2)
        return ux, uy


class RadialStandard4(PolyLensModel):
    """Radial (degrees 2 and 4) plus Brown-Conrady decentering (degrees 2 and
    4) plus a cylindric correction (direction phi, bending b)."""

    name = "radial_standard_deg4"
    label = "Radial standard, degree 4"
    cpp_id = 1
    params = (
        _c("Distortion - Degree 2", lo=-0.5, hi=0.5),
        _c("U - Degree 2", lo=-0.5, hi=0.5),
        _c("V - Degree 2", lo=-0.5, hi=0.5),
        _c("Quartic Distortion - Degree 4", lo=-0.5, hi=0.5),
        _c("U - Degree 4", lo=-0.5, hi=0.5),
        _c("V - Degree 4", lo=-0.5, hi=0.5),
        _c("Phi - Cylindric Direction", lo=-90.0, hi=90.0, unit="deg", decimals=4),
        _c("B - Cylindric Bending", lo=-0.1, hi=0.1),
    )

    def f(self, x, y, v, fn, pa=1.0):
        c2, u2, v2, c4, u4, v4, phi, b = v
        r2 = x * x + y * y
        rad = 1 + c2 * r2 + c4 * r2 * r2
        uu = u2 + u4 * r2
        vv = v2 + v4 * r2
        xd = x * rad + (r2 + 2 * x * x) * uu + 2 * x * y * vv
        yd = y * rad + (r2 + 2 * y * y) * vv + 2 * x * y * uu
        if b == 0.0:
            return xd, yd
        q = math.sqrt(max(1e-12, 1 + b))
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        m11 = c * c * q + s * s / q
        m12 = (q - 1 / q) * c * s
        m22 = c * c / q + s * s * q
        return m11 * xd + m12 * yd, m12 * xd + m22 * yd


class RadialFisheye8(PolyLensModel):
    """Equisolid fisheye: equisolid -> rectilinear projection with the focal,
    then an even radial polynomial (degrees 2..8) in the rectilinear image."""

    name = "radial_fisheye_deg8"
    label = "Radial fisheye, degree 8"
    cpp_id = 2
    params = (
        _c("Distortion - Degree 2", lo=-0.5, hi=0.5),
        _c("Quartic Distortion - Degree 4", lo=-0.5, hi=0.5),
        _c("Degree 6", lo=-0.5, hi=0.5),
        _c("Degree 8", lo=-0.5, hi=0.5),
    )

    def f(self, x, y, v, fn, pa=1.0):
        c2, c4, c6, c8 = v
        rd = np.sqrt(x * x + y * y)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            arg = rd / (2 * fn)
            theta = 2 * np.arcsin(np.where(arg <= 1, arg, np.nan))
            rp = fn * np.tan(np.where(theta < math.pi / 2 - 1e-9, theta, np.nan))
            r2 = rp * rp
            poly = 1 + r2 * (c2 + r2 * (c4 + r2 * (c6 + r2 * c8)))
            # scale = rp / rd, with its limit 1 at the centre
            scale = poly * np.where(rd > 1e-12, rp / np.where(rd > 1e-12, rd, 1.0), 1.0)
        return x * scale, y * scale


# cos(l*phi) * r^m expressed in x, y
def _harmonics(x, y):
    x2, y2 = x * x, y * y
    r2 = x2 + y2
    c2 = x2 - y2                          # r^2 cos 2phi
    c4 = x2 * x2 - 6 * x2 * y2 + y2 * y2  # r^4 cos 4phi
    c6 = x2 * x2 * x2 - 15 * x2 * x2 * y2 + 15 * x2 * y2 * y2 - y2 * y2 * y2  # r^6 cos 6phi
    return r2, c2, c4, c6


def _anamorphic(x, y, cx, cy, rot_deg, sqx, sqy, aspect=1.0):
    """cx/cy: coefficient tuples (c02, c22, c04, c24, c44, c06, c26, c46, c66).

    The series works on the picture as it lies on the film, squeezed by
    `aspect` (pixel aspect times Rescale), in the axes of the rotated lens. The
    way back: unsqueeze and Squeeze-X/Y in the lens axes, then the rotation."""
    x = x / aspect
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    xr = c * x + s * y          # into the lens' own axes
    yr = -s * x + c * y
    r2, h2, h4, h6 = _harmonics(xr, yr)
    r4 = r2 * r2

    def poly(k):
        return (1 + k[0] * r2 + k[1] * h2 + k[2] * r4 + k[3] * r2 * h2 + k[4] * h4
                + k[5] * r4 * r2 + k[6] * r4 * h2 + k[7] * r2 * h4 + k[8] * h6)

    X = xr * poly(cx) * (sqx * aspect)
    Y = yr * poly(cy) * sqy
    return c * X - s * Y, s * X + c * Y          # back to filmback axes


_ANA4_NAMES = ("Cx02 - Degree 2", "Cy02 - Degree 2", "Cx22 - Degree 2", "Cy22 - Degree 2",
               "Cx04 - Degree 4", "Cy04 - Degree 4", "Cx24 - Degree 4", "Cy24 - Degree 4",
               "Cx44 - Degree 4", "Cy44 - Degree 4")
_ANA6_EXTRA = ("Cx06 - Degree 6", "Cy06 - Degree 6", "Cx26 - Degree 6", "Cy26 - Degree 6",
               "Cx46 - Degree 6", "Cy46 - Degree 6", "Cx66 - Degree 6", "Cy66 - Degree 6")
_ROT_SQ = (
    _c("Lens Rotation", lo=-10.0, hi=10.0, unit="deg", decimals=4),
    _c("Squeeze-X", lo=0.5, hi=2.0, default=1.0),
    _c("Squeeze-Y", lo=0.5, hi=2.0, default=1.0),
)


class AnamorphicStandard4(PolyLensModel):
    """Anamorphic polynomial: separate x and y series in r^m cos(l phi) up to
    degree 4, with lens rotation and x/y squeeze."""

    name = "anamorphic_standard_deg4"
    label = "Anamorphic standard, degree 4"
    cpp_id = 3
    params = tuple(_c(n) for n in _ANA4_NAMES) + _ROT_SQ

    def f(self, x, y, v, fn, pa=1.0):
        cx = (v[0], v[2], v[4], v[6], v[8], 0, 0, 0, 0)
        cy = (v[1], v[3], v[5], v[7], v[9], 0, 0, 0, 0)
        return _anamorphic(x, y, cx, cy, v[10], v[11], v[12], pa)


class Anamorphic6(PolyLensModel):
    """Anamorphic polynomial up to degree 6, with lens rotation and squeeze."""

    name = "anamorphic_deg6"
    label = "Anamorphic, degree 6"
    cpp_id = 4
    params = tuple(_c(n) for n in _ANA4_NAMES + _ANA6_EXTRA) + _ROT_SQ

    def f(self, x, y, v, fn, pa=1.0):
        cx = (v[0], v[2], v[4], v[6], v[8], v[10], v[12], v[14], v[16])
        cy = (v[1], v[3], v[5], v[7], v[9], v[11], v[13], v[15], v[17])
        return _anamorphic(x, y, cx, cy, v[18], v[19], v[20], pa)


class AnamorphicRescaled4(PolyLensModel):
    """Anamorphic standard degree 4 whose series works on a picture squeezed by
    Rescale on top of the pixel aspect. Rescale alone changes nothing."""

    name = "anamorphic_rescaled_deg4"
    label = "Anamorphic rescaled, degree 4"
    cpp_id = 5
    params = AnamorphicStandard4.params + (_c("Rescale", lo=0.25, hi=4.0, default=1.0),)

    def f(self, x, y, v, fn, pa=1.0):
        cx = (v[0], v[2], v[4], v[6], v[8], 0, 0, 0, 0)
        cy = (v[1], v[3], v[5], v[7], v[9], 0, 0, 0, 0)
        return _anamorphic(x, y, cx, cy, v[10], v[11], v[12], pa * v[13])


for _m in (Classic(), RadialStandard4(), RadialFisheye8(), AnamorphicStandard4(), Anamorphic6(),
           AnamorphicRescaled4()):
    register(_m)


def model_names() -> list[str]:
    from rexjaw.core.scene import LENS_MODELS

    return [m for m in LENS_MODELS]
