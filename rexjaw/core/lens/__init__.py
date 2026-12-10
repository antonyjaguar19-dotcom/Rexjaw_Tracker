"""Lens distortion models: the interface every model implements.

All functions work in full-resolution plate pixels (top-left origin, y down):
``distort`` maps an ideal (undistorted) pixel to where the lens put it on the
plate; ``undistort`` is its inverse. See docs/CONVENTIONS.md.

The lens engineer owns this package. The solver, tracker, exporters and the
viewport only use ``get_model``, ``lens_context``, ``distort`` and ``undistort``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    """One distortion parameter. ``name`` is the key in Lens.distortion and in
    "dist:<name>" curves; it follows the industry (LDPK) parameter names so
    values can be typed over from other packages unchanged. minimum/maximum is
    the range the Lens Editor offers."""

    name: str
    label: str
    default: float = 0.0
    minimum: float = -10.0
    maximum: float = 10.0
    unit: str = ""
    decimals: int = 6


@dataclass(frozen=True)
class LensContext:
    """Everything a model may need besides its own parameters, for one frame."""

    width_px: int
    height_px: int
    filmback_mm: tuple[float, float]
    pixel_aspect: float = 1.0
    focal_mm: float = 35.0
    focus_m: float = 10.0
    center_offset_mm: tuple[float, float] = (0.0, 0.0)
    squeeze: float = 1.0


class LensModel:
    name = "base"
    label = "Base"
    params: tuple[ParamSpec, ...] = ()

    def defaults(self) -> dict[str, float]:
        return {p.name: p.default for p in self.params}

    def distort(self, xy: np.ndarray, p: Mapping[str, float], ctx: LensContext) -> np.ndarray:
        raise NotImplementedError

    def undistort(self, xy: np.ndarray, p: Mapping[str, float], ctx: LensContext) -> np.ndarray:
        raise NotImplementedError


class NoDistortion(LensModel):
    name = "none"
    label = "No distortion"

    def distort(self, xy, p, ctx):
        return np.array(xy, np.float64, copy=True)

    def undistort(self, xy, p, ctx):
        return np.array(xy, np.float64, copy=True)


MODELS: dict[str, LensModel] = {"none": NoDistortion()}


def register(model: LensModel) -> LensModel:
    MODELS[model.name] = model
    return model


def get_model(name: str) -> LensModel:
    # importing the implementations registers them
    try:
        from rexjaw.core.lens import models  # noqa: F401
    except ImportError:
        pass
    return MODELS.get(name or "none", MODELS["none"])


def focal_at(camera, lens, frame: float) -> float:
    """Focal length in mm at a frame: the camera's "focal" curve wins, then the
    lens focal_mm curve, then the static lens value (docs/CONVENTIONS.md)."""
    c = camera.curves.get("focal") if camera is not None else None
    if c is not None and len(c):
        return float(c.evaluate(frame))
    if lens is None:
        return 35.0
    return float(lens.value("focal_mm", frame))


def focus_at(camera, lens, frame: float) -> float:
    """Focus distance in metres at a frame, as the camera's Focus Distance mode
    says: fixed (the lens value), animated (the camera's "focus_m" curve, else the
    lens curve) or from the lens (its curve, else its value)."""
    if lens is None:
        return 10.0
    mode = getattr(camera, "focus_mode", "from_lens") if camera is not None else "from_lens"
    if mode == "fixed":
        return float(lens.focus_m)
    if mode == "animated":
        c = camera.curves.get("focus_m")
        if c is not None and len(c):
            return float(c.evaluate(frame))
    return float(lens.value("focus_m", frame))


def lens_context(camera, lens, frame: float, width_px: int, height_px: int) -> LensContext:
    """Context for a camera/lens pair at a frame (animated values evaluated)."""
    if lens is None:
        return LensContext(width_px, height_px, tuple(camera.filmback), camera.pixel_aspect,
                           focal_mm=focal_at(camera, None, frame))
    return LensContext(
        width_px, height_px, tuple(camera.filmback), camera.pixel_aspect,
        focal_mm=focal_at(camera, lens, frame),
        focus_m=focus_at(camera, lens, frame),
        center_offset_mm=tuple(lens.center_offset),
        squeeze=lens.squeeze,
    )


def lens_params(lens, frame: float, camera=None) -> dict[str, float]:
    """Distortion parameters at a frame.

    Order of precedence per parameter: a "dist:<param>" curve (animated) wins,
    then a dynamic lookup table in Lens.dynamic (a function of focal and/or
    focus distance at this frame), then the static value in Lens.distortion,
    then the model default."""
    if lens is None:
        return {}
    model = MODELS.get(lens.model) or get_model(lens.model)
    p = model.defaults()
    p.update(lens.distortion)
    mode = getattr(lens, "dynamic_mode", "focal_focus")
    if lens.dynamic and mode != "off":                # Dynamic Lens Distortion: off ignores the tables
        from rexjaw.core.lens.dynamic import evaluate_table

        # what the distortion follows; the other input stays at the lens's static value
        focal = focal_at(camera, lens, frame) if mode in ("focal", "focal_focus") else float(lens.focal_mm)
        focus = focus_at(camera, lens, frame) if mode in ("focus", "focal_focus") else float(lens.focus_m)
        for name, table in lens.dynamic.items():
            try:
                p[name] = evaluate_table(table, focal, focus)
            except (KeyError, ValueError, TypeError):
                pass  # malformed table: keep the static value
    for ch, c in lens.curves.items():
        if ch.startswith("dist:") and len(c):
            p[ch[5:]] = c.evaluate(frame)
    return p


def distort(camera, lens, frame: float, xy: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    model = get_model(lens.model if lens is not None else "none")
    return model.distort(np.asarray(xy, np.float64), lens_params(lens, frame, camera),
                         lens_context(camera, lens, frame, width_px, height_px))


def undistort(camera, lens, frame: float, xy: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    model = get_model(lens.model if lens is not None else "none")
    return model.undistort(np.asarray(xy, np.float64), lens_params(lens, frame, camera),
                           lens_context(camera, lens, frame, width_px, height_px))
