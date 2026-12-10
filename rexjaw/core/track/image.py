"""Tracking images: what the tracker looks at, built from full-resolution plates.

The source plate is never changed. A crop of the full-resolution RGBA frame
is turned into one float32 channel, either straight from the plate
("raw": linear luminance or one channel) or through the camera's image
controls exactly as the viewport shows them ("controls": blur/sharpen, exposure,
display transform, contrast, saturation, colour offsets, gamma, curve, channel,
invert; see ``rexjaw.core.image_controls``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexjaw.core import image_controls as IC
from rexjaw.core.color import DisplayLUT

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
_CH = {"red": 0, "green": 1, "blue": 2}
HIGHPASS_SIGMA = 8


def apply_lut(lut: DisplayLUT, rgb: np.ndarray) -> np.ndarray:
    """Display LUT on (..., 3) values: the C++ kernel when built, else DisplayLUT.apply."""
    from rexjaw.core.track import kernels

    cpp = kernels._CPP
    if cpp is not None and hasattr(cpp, "lut_apply"):
        sh = lut.shaper
        return cpp.lut_apply(np.ascontiguousarray(rgb, np.float32), np.ascontiguousarray(lut.lut, np.float32),
                             bool(sh.log), float(sh.lo), float(sh.hi))
    return lut.apply(rgb).astype(np.float32)


@dataclass(frozen=True)
class ImageRecipe:
    """Everything that decides the tracking image (hashable)."""

    source: str = "controls"     # controls | raw
    channel: str = "luma"        # luma | red | green | blue | alpha
    exposure: float = 0.0
    gamma: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    sharpen: float = 0.0
    invert: bool = False
    red: float = 0.0
    green: float = 0.0
    blue: float = 0.0
    brightness: float = 0.0
    curve: str = ""
    chroma: str = ""
    chroma_tol: float = 0.15
    chroma_invert: bool = False
    chroma_contrast: float = 0.0
    blur: float = 0.0            # Gaussian sigma (px) before matching
    weights: tuple = ()          # luminance channel weights (r, g, b); () = Rec.709
    highpass: bool = False       # compensate luminance changes: subtract the local mean

    def margin(self) -> int:
        m = 1 if (self.source == "controls" and self.sharpen != 0) else 0
        if self.blur > 0:
            m += int(np.ceil(3 * self.blur))
        if self.highpass:
            m += 3 * HIGHPASS_SIGMA
        return m

    @classmethod
    def for_settings(cls, cam, s, frame=None) -> "ImageRecipe":
        """The tracking image of a point's TrackSettings (blur, RGB weights,
        luminance compensation on top of the camera's image controls)."""
        from dataclasses import replace

        from rexjaw.core.track.data import BLUR_SIGMA

        r = cls.for_camera(cam, s.image, s.channel, frame)
        w = tuple(float(x) for x in getattr(s, "rgb", ()))
        if len(w) == 3 and np.allclose(w, _LUMA, atol=1e-4):
            w = ()
        return replace(r, blur=BLUR_SIGMA.get(getattr(s, "blur", "none"), 0.0), weights=w,
                       highpass=bool(getattr(s, "luma", False)))

    @classmethod
    def for_camera(cls, cam, source: str = "controls", channel: str = "auto", frame=None) -> "ImageRecipe":
        ch = channel
        if ch == "auto":
            ch = cam.ic_channel if source == "controls" else "luma"
            ch = "luma" if ch == "rgb" else ch
        if source == "raw" or getattr(cam, "ic_enabled", "on") == "off":
            return cls("raw", ch)
        v = IC.effective(IC.at_frame(cam, frame))
        return cls("controls", ch, v["ic_exposure"], v["ic_gamma"], v["ic_contrast"], v["ic_saturation"],
                   v["ic_sharpen"], v["ic_invert"], v["ic_red"], v["ic_green"], v["ic_blue"], v["ic_brightness"],
                   v["ic_curve"], v["ic_chroma"], float(v["ic_chroma_tol"]), bool(v["ic_chroma_invert"]),
                   float(v["ic_chroma_contrast"]))

    def controls(self) -> dict:
        return {"ic_exposure": self.exposure, "ic_gamma": self.gamma, "ic_contrast": self.contrast,
                "ic_saturation": self.saturation, "ic_red": self.red, "ic_green": self.green, "ic_blue": self.blue,
                "ic_brightness": self.brightness, "ic_curve": self.curve, "ic_chroma": self.chroma,
                "ic_chroma_tol": self.chroma_tol, "ic_chroma_invert": self.chroma_invert,
                "ic_chroma_contrast": self.chroma_contrast}


def _luma(recipe) -> np.ndarray:
    w = np.asarray(recipe.weights or _LUMA, np.float32)
    t = float(w.sum())
    return w / t if t > 0 else _LUMA


def _post(out: np.ndarray, recipe) -> np.ndarray:
    """Blurring and luminance compensation (Attribute Editor, 2D Tracking)."""
    if not (recipe.blur > 0 or recipe.highpass) or out.ndim != 2 or min(out.shape) < 3:
        return out
    import cv2

    if recipe.blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), recipe.blur, borderType=cv2.BORDER_REPLICATE)
    if recipe.highpass:
        out = out - cv2.GaussianBlur(out, (0, 0), HIGHPASS_SIGMA, borderType=cv2.BORDER_REPLICATE) + 0.5
    return np.ascontiguousarray(out, np.float32)


def to_track_image(rgba: np.ndarray, recipe: ImageRecipe, lut: DisplayLUT | None = None) -> np.ndarray:
    """(h, w, 4) plate pixels -> (h, w) float32 tracking image.

    Sharpen uses neighbouring pixels, so give the crop a 1 px margin when
    sharpening; edges are replicated.
    """
    rgba = np.asarray(rgba)
    rgb = rgba[..., :3].astype(np.float32)
    if recipe.channel == "alpha":
        out = rgba[..., 3].astype(np.float32)
        return 1.0 - out if recipe.invert else out
    if recipe.source == "raw":
        out = rgb[..., _CH[recipe.channel]] if recipe.channel in _CH else rgb @ _luma(recipe)
        return _post(np.ascontiguousarray(out, np.float32), recipe)
    rgb = IC.blur_sharpen(rgb, recipe.sharpen)
    rgb = rgb * np.float32(2.0 ** recipe.exposure)
    if lut is not None:
        rgb = apply_lut(lut, rgb)
    else:
        rgb = np.clip(rgb, 0.0, None)
    rgb = IC.color(rgb, recipe.controls())
    out = rgb[..., _CH[recipe.channel]] if recipe.channel in _CH else rgb @ _luma(recipe)
    out = np.clip(out, 0.0, 1.0)
    if recipe.invert:
        out = 1.0 - out
    return _post(np.ascontiguousarray(out, np.float32), recipe)


class FrameView:
    """One decoded full-resolution frame, handing out tracking-image crops.

    Crops are in array coordinates (plate pixel - 0.5); areas outside the
    frame repeat the edge pixels.
    """

    def __init__(self, rgba: np.ndarray, lut: DisplayLUT | None = None):
        self.rgba = rgba
        self.lut = lut
        self.h, self.w = rgba.shape[:2]

    def crop(self, x0: int, y0: int, x1: int, y1: int, recipe: ImageRecipe) -> np.ndarray:
        """Tracking image for rows y0..y1-1, columns x0..x1-1 (may extend past the edges)."""
        m = recipe.margin()
        ys = np.clip(np.arange(y0 - m, y1 + m), 0, self.h - 1)
        xs = np.clip(np.arange(x0 - m, x1 + m), 0, self.w - 1)
        inner = (0 <= y0 - m and y1 + m <= self.h and 0 <= x0 - m and x1 + m <= self.w)
        if inner:
            src = self.rgba[y0 - m:y1 + m, x0 - m:x1 + m]
        else:
            src = self.rgba[ys[:, None], xs[None, :]]
        out = to_track_image(src, recipe, self.lut)
        return out[m:out.shape[0] - m, m:out.shape[1] - m] if m else out
