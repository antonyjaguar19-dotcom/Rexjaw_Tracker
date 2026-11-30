"""Transform helpers for the exporters, on top of the solver's single source of
truth, `rexjaw.core.solve.transforms` (rotation orders, camera-to-world,
pivot hierarchy).  Only what exports need in addition lives here: units,
Y-up/Z-up conversion and batched compose/decompose.

Rotation order strings are application order (Maya/Nuke/Blender/Houdini/FBX
all read them the same way): "ZXY" = Z first, then X, then Y, R = Ry Rx Rz.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.solve import transforms as T

UNIT_METRES = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}


def unit_factor(src: str, dst: str) -> float:
    """Multiply a length in `src` units by this to get `dst` units."""
    if not dst or dst == src:
        return 1.0
    return UNIT_METRES[src] / UNIT_METRES[dst]


def euler_to_matrix(angles_deg, order: str = "ZXY") -> np.ndarray:
    return T.euler_to_matrix(np.asarray(angles_deg, np.float64), order)


def matrix_to_euler(m, order: str = "ZXY") -> np.ndarray:
    return np.asarray(T.matrix_to_euler(np.asarray(m, np.float64), order))


def euler_filter(angles, order: str = "ZXY") -> np.ndarray:
    """Continuous Euler sequence (n, 3): 360 unwrapping and the nearer of the
    two equivalent solutions per frame."""
    a = np.asarray(angles, np.float64).reshape(-1, 3)
    return np.asarray(T.unwrap_euler(a, order)) if len(a) > 1 else a


def compose(t, r_deg, order: str = "ZXY") -> np.ndarray:
    """(..., 4, 4) transform: rotate in `order`, then translate by t."""
    t = np.asarray(t, np.float64)
    m = np.zeros(t.shape[:-1] + (4, 4))
    m[..., :3, :3] = euler_to_matrix(r_deg, order)
    m[..., :3, 3] = t
    m[..., 3, 3] = 1.0
    return m


def decompose(m, order: str = "ZXY") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, r_deg, scale) of (..., 4, 4) transforms; positive scale assumed."""
    m = np.asarray(m, np.float64)
    r = m[..., :3, :3]
    s = np.linalg.norm(r, axis=-2)
    return m[..., :3, 3].copy(), matrix_to_euler(r / s[..., None, :], order), s


def rigid_inverse(m) -> np.ndarray:
    m = np.asarray(m, np.float64)
    out = np.zeros_like(m)
    rt = np.swapaxes(m[..., :3, :3], -1, -2)
    out[..., :3, :3] = rt
    out[..., :3, 3] = -(rt @ m[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


# Y-up (ours, Maya, Nuke, Houdini, FBX) to Z-up (Blender): +90 degrees about X.
Y_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)
Z_TO_Y_UP = Y_TO_Z_UP.T.copy()
