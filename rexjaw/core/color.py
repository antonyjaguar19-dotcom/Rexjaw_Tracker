"""Colour management through OpenColorIO.

The viewer turns plate values into display values with a 3D LUT baked from an
OCIO processor (input colour space -> display/view). Scene-linear inputs pass
through a log2 shaper first so the LUT covers a wide range of stops. The same
LUT is applied on the GPU by the viewport and on the CPU here (tests, renders).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

try:
    import PyOpenColorIO as ocio
except ImportError:  # pragma: no cover - OCIO is a hard requirement in practice
    ocio = None

DEFAULT_CONFIG = "ocio://studio-config-latest"
LINEAR_DEFAULT = "Linear Rec.709 (sRGB)"
SRGB_DEFAULT = "sRGB Encoded Rec.709 (sRGB)"
DEFAULT_DISPLAY = "sRGB - Display"
DEFAULT_VIEW = "Un-tone-mapped"
LUT_SIZE = 65
LOG_RANGE = (-12.0, 8.0)  # stops around 1.0 covered by the shaper


@dataclass(frozen=True)
class Shaper:
    log: bool
    lo: float
    hi: float

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        if self.log:
            v = (np.log2(np.maximum(rgb, 2.0 ** self.lo)) - self.lo) / (self.hi - self.lo)
        else:
            v = (rgb - self.lo) / (self.hi - self.lo)
        return np.clip(v, 0.0, 1.0)

    def invert(self, v: np.ndarray) -> np.ndarray:
        x = self.lo + v * (self.hi - self.lo)
        return np.exp2(x) if self.log else x


@dataclass(frozen=True)
class DisplayLUT:
    lut: np.ndarray   # float32 (N, N, N, 3), indexed [b, g, r]
    shaper: Shaper

    @property
    def size(self) -> int:
        return self.lut.shape[0]

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Trilinear LUT lookup on (..., 3) values, matching the GPU path."""
        n = self.size
        s = self.shaper.apply(np.asarray(rgb, np.float32)) * (n - 1)
        i0 = np.clip(np.floor(s).astype(np.int32), 0, n - 2)
        f = s - i0
        r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
        fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
        L = self.lut

        def at(db, dg, dr):
            return L[b0 + db, g0 + dg, r0 + dr]

        c00 = at(0, 0, 0) * (1 - fr) + at(0, 0, 1) * fr
        c01 = at(0, 1, 0) * (1 - fr) + at(0, 1, 1) * fr
        c10 = at(1, 0, 0) * (1 - fr) + at(1, 0, 1) * fr
        c11 = at(1, 1, 0) * (1 - fr) + at(1, 1, 1) * fr
        c0 = c00 * (1 - fg) + c01 * fg
        c1 = c10 * (1 - fg) + c11 * fg
        return c0 * (1 - fb) + c1 * fb


class ColorManager:
    def __init__(self, config: str = ""):
        if ocio is None:
            raise ImportError("PyOpenColorIO is not installed")
        self.config_path = config or os.environ.get("OCIO") or DEFAULT_CONFIG
        self.config = ocio.Config.CreateFromFile(self.config_path)

    # ---------------------------------------------------------------- listing

    def colorspaces(self) -> list[str]:
        return [cs.getName() for cs in self.config.getColorSpaces()]

    def displays(self) -> list[str]:
        return list(self.config.getDisplays())

    def views(self, display: str) -> list[str]:
        return list(self.config.getViews(display))

    def default_display(self) -> str:
        d = DEFAULT_DISPLAY
        return d if d in self.displays() else self.config.getDefaultDisplay()

    def default_view(self, display: str) -> str:
        return DEFAULT_VIEW if DEFAULT_VIEW in self.views(display) else self.config.getDefaultView(display)

    def default_input(self, path: str) -> str:
        """Best guess for a file: linear for EXR, sRGB-encoded for 8/16-bit formats."""
        want = LINEAR_DEFAULT if path.lower().endswith(".exr") else SRGB_DEFAULT
        if want in self.colorspaces():
            return want
        role = ocio.ROLE_SCENE_LINEAR if want == LINEAR_DEFAULT else ocio.ROLE_COLOR_PICKING
        cs = self.config.getColorSpace(role)
        return cs.getName() if cs else self.colorspaces()[0]

    def is_linear(self, colorspace: str) -> bool:
        cs = self.config.getColorSpace(colorspace)
        if cs is None:
            return False
        if cs.getEncoding() == "scene-linear":
            return True
        return "linear" in colorspace.lower() and "encoded" not in colorspace.lower()

    # ----------------------------------------------------------------- baking

    def display_lut(self, colorspace: str, display: str, view: str, size: int = LUT_SIZE) -> DisplayLUT:
        return _bake(self.config_path, colorspace, display, view, size, self.is_linear(colorspace))


@lru_cache(maxsize=32)
def _bake(config_path: str, colorspace: str, display: str, view: str, size: int, linear: bool) -> DisplayLUT:
    config = ocio.Config.CreateFromFile(config_path)
    shaper = Shaper(True, *LOG_RANGE) if linear else Shaper(False, 0.0, 1.0)
    proc = config.getProcessor(colorspace, display, view, ocio.TRANSFORM_DIR_FORWARD)
    cpu = proc.getDefaultCPUProcessor()
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)  # [b, g, r, (r,g,b)]
    values = np.ascontiguousarray(shaper.invert(grid).astype(np.float32).reshape(-1, 3))
    cpu.applyRGB(values)
    return DisplayLUT(values.reshape(size, size, size, 3).astype(np.float32), shaper)
