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
    name: str
    label: str
    default: float = 0.0
    minimum: float = -10.0
    maximum: float = 10.0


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


def lens_context(camera, lens, frame: float, width_px: int, height_px: int) -> LensContext:
    """Context for a camera/lens pair at a frame (animated values evaluated)."""
    if lens is None:
        return LensContext(width_px, height_px, tuple(camera.filmback), camera.pixel_aspect)
    return LensContext(
        width_px, height_px, tuple(camera.filmback), camera.pixel_aspect,
        focal_mm=lens.value("focal_mm", frame),
        focus_m=lens.value("focus_m", frame),
        center_offset_mm=tuple(lens.center_offset),
        squeeze=lens.squeeze,
    )


def lens_params(lens, frame: float) -> dict[str, float]:
    """Distortion parameters at a frame: static values overridden by curves
    named "dist:<param>". Dynamic (focal/focus dependent) lookup is added by the
    lens package when present."""
    if lens is None:
        return {}
    p = dict(lens.distortion)
    for ch, c in lens.curves.items():
        if ch.startswith("dist:") and len(c):
            p[ch[5:]] = c.evaluate(frame)
    return p


def distort(camera, lens, frame: float, xy: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    model = get_model(lens.model if lens is not None else "none")
    return model.distort(np.asarray(xy, np.float64), lens_params(lens, frame),
                         lens_context(camera, lens, frame, width_px, height_px))


def undistort(camera, lens, frame: float, xy: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    model = get_model(lens.model if lens is not None else "none")
    return model.undistort(np.asarray(xy, np.float64), lens_params(lens, frame),
                           lens_context(camera, lens, frame, width_px, height_px))
