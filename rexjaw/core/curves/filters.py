"""Curve filters: Gaussian smooth, Fourier low-pass, median, key reduction, bake.

``apply(data, name, params, frame_range)`` returns filtered ``ChannelData``.
Filters see the keys as samples placed at their frames:

* **Gaussian smooth** (``sigma`` frames): Gaussian-weighted local *linear*
  fit at every key. Inside the curve it equals plain Gaussian smoothing; at
  the ends it follows the trend instead of pulling the end in, and it handles
  unevenly spaced keys.
* **Fourier low-pass** (``period`` frames): removes motion that repeats faster
  than every ``period`` frames. The channel is sampled every frame, a
  least-squares line is taken out, the rest is mirrored (so the ends do not
  wrap) and filtered with a zero-phase 4th-order Butterworth response.
* **Median** (``window`` keys, odd): median of the neighbouring keys; removes
  single-frame spikes and keeps steps.
* **Reduce keys** (``tolerance`` in channel units): the fewest keys whose curve
  stays within the tolerance of every original key.
* **Bake** (``step`` frames): a key every frame (or every ``step`` frames)
  with the value the curve has there; tangents become automatic.

With a ``frame_range`` only keys inside it change (neighbours outside still
feed the smoothing). 2D tracks are filtered per run of consecutive valid
frames, so gaps never bleed; reduction and bake do not apply to them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexjaw.core.curves.channels import ChannelData
from rexjaw.core.curves.keys import rebuild


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    minimum: float
    maximum: float
    decimals: int = 2
    step: float = 1.0


FILTERS: dict[str, tuple[str, tuple[Param, ...]]] = {
    "gaussian": ("Gaussian smooth", (Param("sigma", "Width (frames)", 2.0, 0.1, 500.0, 2, 0.5),)),
    "fourier": ("Fourier low-pass", (Param("period", "Keep slower than (frames)", 8.0, 2.0, 10000.0, 1, 1.0),)),
    "median": ("Median", (Param("window", "Window (keys)", 5, 3, 501, 0, 2),)),
    "reduce": ("Reduce keys", (Param("tolerance", "Tolerance", 0.01, 0.0, 1e6, 4, 0.001),)),
    "bake": ("Bake to per-frame keys", (Param("step", "Every (frames)", 1, 1, 1000, 0, 1),)),
}
TRACK_FILTERS = ("gaussian", "fourier", "median")


def defaults(name: str) -> dict[str, float]:
    return {p.name: p.default for p in FILTERS[name][1]}


# ------------------------------------------------------------- 1-D kernels


def gaussian(frames, values, sigma: float) -> np.ndarray:
    f = np.asarray(frames, np.float64)
    v = np.asarray(values, np.float64)
    n = len(f)
    if n < 3 or sigma <= 0:
        return v.copy()
    out = np.empty(n)
    reach = 4.0 * sigma
    lo = np.searchsorted(f, f - reach, side="left")
    hi = np.searchsorted(f, f + reach, side="right")
    width = int((hi - lo).max())
    # gather each key's neighbourhood into a padded (n, width) block
    idx = lo[:, None] + np.arange(width)[None, :]
    inside = idx < hi[:, None]
    idx = np.minimum(idx, n - 1)
    dx = np.where(inside, f[idx] - f[:, None], 0.0)
    w = np.where(inside, np.exp(-0.5 * (dx / sigma) ** 2), 0.0)
    y = v[idx]
    sw = w.sum(1)
    sx = (w * dx).sum(1)
    sxx = (w * dx * dx).sum(1)
    sy = (w * y).sum(1)
    sxy = (w * dx * y).sum(1)
    det = sw * sxx - sx * sx
    ok = np.abs(det) > 1e-12 * np.maximum(1.0, sw * sxx)
    out[ok] = (sxx[ok] * sy[ok] - sx[ok] * sxy[ok]) / det[ok]
    out[~ok] = sy[~ok] / sw[~ok]
    return out


def fourier_dense(values, period: float) -> np.ndarray:
    """Low-pass a signal sampled every frame."""
    y = np.asarray(values, np.float64)
    n = len(y)
    if n < 4 or period <= 2:
        return y.copy()
    t = np.arange(n, dtype=np.float64)
    a, b = np.polyfit(t, y, 1)
    r = y - (a * t + b)
    ext = np.concatenate([r, r[::-1]])        # mirror: continuous at both ends
    spec = np.fft.rfft(ext)
    freq = np.fft.rfftfreq(len(ext), 1.0)     # cycles per frame
    fc = 1.0 / period
    spec *= 1.0 / np.sqrt(1.0 + (freq / fc) ** 8)
    out = np.fft.irfft(spec, len(ext))[:n]
    return out + a * t + b


def median(values, window: int) -> np.ndarray:
    v = np.asarray(values, np.float64)
    w = int(window) | 1
    h = w // 2
    if len(v) < 3 or h < 1:
        return v.copy()
    pad = np.pad(v, h, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)


def _smooth_samples(name: str, frames, values, params, sample) -> np.ndarray:
    """Filter keys (frames, values). `sample(x)` gives the channel per frame."""
    if name == "gaussian":
        return gaussian(frames, values, float(params.get("sigma", 2.0)))
    if name == "median":
        return median(values, int(params.get("window", 5)))
    if name == "fourier":
        f = np.asarray(frames, np.int64)
        if len(f) < 4:
            return np.asarray(values, np.float64).copy()
        dense_f = np.arange(f[0], f[-1] + 1)
        dense = fourier_dense(sample(dense_f), float(params.get("period", 8.0)))
        return dense[f - f[0]]
    raise KeyError(name)


# ------------------------------------------------------------------ channels


def reduce_keys(d: ChannelData, tolerance: float, frame_range=None) -> ChannelData:
    """Fewest keys whose curve stays within `tolerance` of every original key.
    Keys outside `frame_range`, and the first and last key, are always kept."""
    n = len(d)
    if d.is_track or n < 3:
        return d.copy()
    keep = np.zeros(n, bool)
    keep[[0, -1]] = True
    if frame_range is not None:
        a, b = frame_range
        keep |= (d.frames < a) | (d.frames > b)
    while True:
        sub = rebuild(d, d.frames[keep], d.values[keep], None, None,
                      d.full_tangents()[keep], d.full_slopes()[keep])
        err = np.abs(sub.evaluate(d.frames) - d.values)
        err[keep] = 0.0
        if err.max() <= tolerance:
            return sub
        # add the worst key of every span between kept keys that is out of tolerance
        span = np.cumsum(keep) - 1
        add = []
        for s in np.unique(span[err > tolerance]):
            cand = np.nonzero((span == s) & ~keep)[0]
            add.append(cand[np.argmax(err[cand])])
        keep[add] = True


def bake(d: ChannelData, step: int = 1, frame_range=None) -> ChannelData:
    if d.is_track or not len(d):
        return d.copy()
    step = max(1, int(step))
    a, b = int(d.frames[0]), int(d.frames[-1])
    if frame_range is not None:
        a, b = max(a, int(frame_range[0])), min(b, int(frame_range[1]))
    if a > b:
        return d.copy()
    fr = np.arange(a, b + 1, step)
    if fr[-1] != b:
        fr = np.append(fr, b)
    vals = d.evaluate(fr)
    hit = np.isin(fr, d.frames)  # existing keys keep their exact value
    vals[hit] = d.values[np.isin(d.frames, fr)]
    outside = (d.frames < a) | (d.frames > b)
    t = d.full_tangents()
    s = d.full_slopes()
    out = rebuild(d, np.concatenate([d.frames[outside], fr]), np.concatenate([d.values[outside], vals]),
                  None, None, np.concatenate([t[outside], np.zeros(len(fr), np.int8)]),
                  np.vstack([s[outside], np.full((len(fr), 2), np.nan)]))
    if frame_range is None:
        out.tangents = out.slopes = None
    return out


def apply(d: ChannelData, name: str, params: dict | None = None, frame_range=None) -> ChannelData:
    """Filtered copy of a channel (see module doc)."""
    params = {**defaults(name), **(params or {})}
    if name == "reduce":
        return reduce_keys(d, float(params["tolerance"]), frame_range)
    if name == "bake":
        return bake(d, int(params["step"]), frame_range)
    if name not in FILTERS:
        raise KeyError(f"unknown filter {name!r}")
    out = d.copy()
    if len(d) < 3:
        return out
    if frame_range is None:
        inr = np.ones(len(d), bool)
    else:
        inr = (d.frames >= frame_range[0]) & (d.frames <= frame_range[1])
    if d.is_track:
        ok = d.valid
        f = d.frames
        brk = np.nonzero(~ok[:-1] | ~ok[1:] | (np.diff(f) != 1))[0] + 1
        for run in np.split(np.arange(len(d)), brk):
            run = run[ok[run]]
            if len(run) < 3:
                continue
            fv = _smooth_samples(name, f[run], d.values[run], params, lambda x, r=run: d.values[r][x - f[r][0]])
            w = inr[run]
            out.values[run[w]] = fv[w]
    else:
        fv = _smooth_samples(name, d.frames, d.values, params, d.evaluate)
        out.values[inr] = fv[inr]
    return out
