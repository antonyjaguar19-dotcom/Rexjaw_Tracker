"""Per-frame point weights: fade in and out at the ends of every valid run.

The solver weight of a point on a frame is ``Point.weight * curve(frame)``
with ``curve = Point.curves["weight:<camera_id>"]`` (1 when there is none).
The curve is baked by the tracking tools whenever a point's track or its fade
lengths change, so other tools (solver, curve editor) only read the curve.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.scene import Curve, Point, Track2D


def fade_values(track: Track2D, fade_in: int, fade_out: int) -> np.ndarray:
    """Multiplier 0..1 for every frame of the track (0 on invalid frames).

    A valid run of frames a..b gets min(1, (f - a + 1) / (fade_in + 1),
    (b - f + 1) / (fade_out + 1)), so the weight ramps up over fade_in frames
    and down over fade_out frames. A gap in the frames also ends a run.
    """
    f = track.frames
    out = np.zeros(len(f))
    if len(f) == 0:
        return out
    v = track.valid
    # run boundaries: invalid frames and missing frame numbers split runs
    i = 0
    n = len(f)
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and v[j + 1] and f[j + 1] == f[j] + 1:
            j += 1
        a, b = f[i], f[j]
        fr = f[i:j + 1].astype(np.float64)
        w = np.ones(len(fr))
        if fade_in > 0:
            w = np.minimum(w, (fr - a + 1) / (fade_in + 1))
        if fade_out > 0:
            w = np.minimum(w, (b - fr + 1) / (fade_out + 1))
        out[i:j + 1] = w
        i = j + 1
    return out


def weight_curve(track: Track2D, fade_in: int, fade_out: int) -> Curve | None:
    """Dense step curve of fade_values, or None for an empty track."""
    if len(track.frames) == 0:
        return None
    return Curve(track.frames, fade_values(track, fade_in, fade_out), "step")


def frame_weight(point: Point, camera_id: str, frame: int) -> float:
    """Solver weight of a point on one frame (0 when it has no valid position)."""
    t = point.tracks.get(camera_id)
    if t is None or point.passive or t.at(frame) is None:
        return 0.0
    c = point.curves.get(f"weight:{camera_id}")
    if c is None or len(c) == 0:
        return float(point.weight)
    i = np.searchsorted(c.frames, frame)
    if i < len(c.frames) and c.frames[i] == frame:
        return float(point.weight * c.values[i])
    return float(point.weight)
