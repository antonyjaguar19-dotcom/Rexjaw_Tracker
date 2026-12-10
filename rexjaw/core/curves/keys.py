"""Key edits and curve maths on ``ChannelData`` (pure functions, no Qt).

Every function returns a new ``ChannelData`` and never touches the project;
``channels.commit`` writes results back (skipping locked channels). A
``sel`` argument is a collection of key frames, or None for every key.

Keys always sit on whole frames (Curve frames are integers), so every move
snaps to a frame. A key moved onto a frame that already holds an unselected
key replaces it. 2D track keys can change value but not frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from rexjaw.core.curves import tangents as tg
from rexjaw.core.curves.channels import ChannelData


def _mask(d: ChannelData, sel) -> np.ndarray:
    if sel is None:
        return np.ones(len(d), bool)
    return np.isin(d.frames, np.asarray(list(sel), np.int64))


def rebuild(d: ChannelData, frames, values, valid=None, keyed=None, tangents=None, slopes=None) -> ChannelData:
    """New key set from arrays in any order; on a repeated frame the LAST entry wins."""
    frames = np.asarray(frames, np.int64)
    n = len(frames)
    values = np.asarray(values, np.float64)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    keyed = np.zeros(n, bool) if keyed is None else np.asarray(keyed, bool)
    tangents = np.zeros(n, np.int8) if tangents is None else np.asarray(tangents, np.int8)
    slopes = np.full((n, 2), np.nan) if slopes is None else np.asarray(slopes, np.float64).reshape(n, 2)
    # keep the last occurrence of each frame
    rev = np.arange(n)[::-1]
    _, first_in_rev = np.unique(frames[::-1], return_index=True)
    keep = np.sort(rev[first_in_rev])
    order = keep[np.argsort(frames[keep], kind="stable")]
    has_t = d.tangents is not None or tangents[order].any()
    has_s = d.slopes is not None or np.isfinite(slopes[order]).any()
    return ChannelData(frames[order], values[order], valid[order], keyed[order],
                       tangents[order] if has_t and not d.is_track else None,
                       slopes[order] if has_s and not d.is_track else None,
                       d.interp, d.is_track)


def _parts(d: ChannelData):
    return (d.frames.astype(np.int64), d.values.copy(), d.valid.copy(), d.keyed.copy(),
            d.full_tangents().copy(), d.full_slopes().copy())


# ------------------------------------------------------------------- keys


def insert_key(d: ChannelData, frame: int, value: float | None = None) -> ChannelData:
    """Key at a frame. Without a value the curve keeps its shape there.
    On a 2D track the sample becomes valid and keyed (placed by the artist)."""
    frame = int(round(frame))
    if value is None:
        if not len(d):
            raise ValueError("an empty channel needs a value for its first key")
        v = d.evaluate([frame])[0]
        value = float(v) if np.isfinite(v) else float(np.interp(frame, d.frames, d.values))
    f, v, va, ke, t, s = _parts(d)
    return rebuild(d, np.append(f, frame), np.append(v, value), np.append(va, True),
                   np.append(ke, d.is_track), np.append(t, tg.AUTO), np.vstack([s, [[np.nan, np.nan]]]))


def delete_keys(d: ChannelData, sel) -> ChannelData:
    keep = ~_mask(d, sel)
    f, v, va, ke, t, s = _parts(d)
    return rebuild(d, f[keep], v[keep], va[keep], ke[keep], t[keep], s[keep])


def move_keys(d: ChannelData, sel, dframe: int, dvalue: float) -> tuple[ChannelData, set[int]]:
    """Shift selected keys by whole frames and by a value. Returns the new data
    and the moved keys' new frames (the selection to keep)."""
    m = _mask(d, sel)
    dframe = 0 if d.is_track else int(round(dframe))
    f, v, va, ke, t, s = _parts(d)
    f[m] += dframe
    v[m] += dvalue
    if d.is_track:
        ke[m] = True  # a hand-moved sample is a key
    # moved keys go last so they win over unselected keys on the same frame
    order = np.concatenate([np.nonzero(~m)[0], np.nonzero(m)[0]])
    out = rebuild(d, f[order], v[order], va[order], ke[order], t[order], s[order])
    return out, {int(x) for x in f[m]}


def scale_keys(d: ChannelData, sel, time_factor: float = 1.0, value_factor: float = 1.0,
               pivot_frame: float = 0.0, pivot_value: float = 0.0) -> tuple[ChannelData, set[int]]:
    """Scale selected keys in time and value about a pivot. Frames round to
    whole frames; slopes follow the scaling."""
    m = _mask(d, sel)
    f, v, va, ke, t, s = _parts(d)
    if not d.is_track and time_factor != 1.0:
        if time_factor == 0:
            raise ValueError("time scale cannot be 0")
        f[m] = np.round(pivot_frame + (f[m] - pivot_frame) * time_factor).astype(np.int64)
        s[m] /= time_factor
    v[m] = pivot_value + (v[m] - pivot_value) * value_factor
    s[m] *= value_factor
    if d.is_track:
        ke[m] = True
    order = np.concatenate([np.nonzero(~m)[0], np.nonzero(m)[0]])
    out = rebuild(d, f[order], v[order], va[order], ke[order], t[order], s[order])
    return out, {int(x) for x in f[m]}


def snap_to_frame(d: ChannelData, sel, frame: int) -> tuple[ChannelData, set[int]]:
    """Move the selected keys so the first lands on `frame` (spacing kept)."""
    m = _mask(d, sel)
    if not m.any() or d.is_track:
        return d.copy(), set(int(x) for x in d.frames[m])
    return move_keys(d, sel, int(frame) - int(d.frames[m].min()), 0.0)


def set_tangent(d: ChannelData, sel, mode: str) -> ChannelData:
    """Tangent mode on selected keys. Choosing a mode clears custom slopes,
    except "broken", which freezes the current slopes so each side can then be
    dragged on its own."""
    if d.is_track:
        return d.copy()
    m = _mask(d, sel)
    f, v, va, ke, t, s = _parts(d)
    code = tg.code(mode)
    if code == tg.BROKEN:
        s_in, s_out = tg.key_slopes(f, v, t, s, d.interp) if len(f) else (np.zeros(0), np.zeros(0))
        s[m, 0], s[m, 1] = s_in[m], s_out[m]
    else:
        s[m] = np.nan
    t[m] = code
    out = rebuild(d, f, v, va, ke, t, s)
    if out.tangents is None:
        out.tangents = t
    return out


def set_slope(d: ChannelData, frame: int, slope: float, side: int) -> ChannelData:
    """Drag a tangent handle: side 0 = in, 1 = out. A broken key changes only
    that side; any other key becomes "smooth" with one shared slope."""
    if d.is_track:
        return d.copy()
    f, v, va, ke, t, s = _parts(d)
    i = np.nonzero(f == int(frame))[0]
    if not len(i):
        return d.copy()
    i = i[0]
    if t[i] == tg.BROKEN:
        s[i, side] = slope
    else:
        t[i] = tg.SMOOTH
        s[i, :] = slope
    return rebuild(d, f, v, va, ke, t, s)


def handle_slopes(d: ChannelData) -> tuple[np.ndarray, np.ndarray]:
    """In/out slope of every key as evaluated (for drawing handles)."""
    if d.is_track or len(d) < 2:
        return np.zeros(len(d)), np.zeros(len(d))
    return tg.key_slopes(d.frames, d.values, d.tangents, d.slopes, d.interp)


def set_valid(d: ChannelData, frames: Iterable[int], valid: bool) -> ChannelData:
    """2D tracks: mark existing samples valid or invalid."""
    out = d.copy()
    out.valid[np.isin(out.frames, np.asarray(list(frames), np.int64))] = bool(valid)
    return out


# --------------------------------------------------------------- curve maths


def offset(d: ChannelData, sel, amount: float) -> ChannelData:
    out = d.copy()
    out.values[_mask(d, sel)] += float(amount)
    return out


def scale_values(d: ChannelData, sel, factor: float, pivot: float | None = None) -> ChannelData:
    """Multiply values about a pivot (default: mean of the selected keys)."""
    m = _mask(d, sel)
    if not m.any():
        return d.copy()
    p = float(np.mean(d.values[m])) if pivot is None else float(pivot)
    return scale_keys(d, sel, 1.0, factor, 0.0, p)[0]


def average(target: ChannelData, other: ChannelData) -> ChannelData:
    """Average of two channels, keyed like `target`.

    A curve target gets keys on the frames of both (inside the frames both
    cover); a 2D track target keeps its own samples and averages where the
    other channel has a value."""
    if target.is_track:
        ov = other.evaluate(target.frames)
        ok = np.isfinite(ov)
        out = target.copy()
        out.values[ok] = 0.5 * (target.values[ok] + ov[ok])
        return out
    frames = np.union1d(target.frames, other.frames[other.valid] if other.is_track else other.frames)
    a, b = target.evaluate(frames), other.evaluate(frames)
    ok = np.isfinite(a) & np.isfinite(b)
    if len(target) and len(other) and not other.is_track:
        lo, hi = max(target.frames[0], other.frames[0]), min(target.frames[-1], other.frames[-1])
        ok &= (frames >= lo) & (frames <= hi)
    if not ok.any():
        return target.copy()
    fr = frames[ok]
    vals = 0.5 * (a[ok] + b[ok])
    keep = ~np.isin(target.frames, fr)
    f, v, va, ke, t, s = _parts(target)
    return rebuild(target, np.concatenate([f[keep], fr]), np.concatenate([v[keep], vals]),
                   None, None, np.concatenate([t[keep], np.zeros(len(fr), np.int8)]),
                   np.vstack([s[keep], np.full((len(fr), 2), np.nan)]))


@dataclass
class Clip:
    """Copied keys of one channel, frames relative to the first copied key."""

    rel_frames: np.ndarray
    values: np.ndarray
    tangents: np.ndarray
    slopes: np.ndarray
    origin: int
    label: str = ""


def copy_keys(d: ChannelData, sel, label: str = "") -> Clip | None:
    m = _mask(d, sel) & d.valid
    if not m.any():
        return None
    f = d.frames[m].astype(np.int64)
    return Clip(f - f[0], d.values[m].copy(), d.full_tangents()[m].copy(), d.full_slopes()[m].copy(),
                int(f[0]), label)


def paste(d: ChannelData, clip: Clip, at_frame: int | None = None) -> ChannelData:
    """Paste keys: at `at_frame` (first copied key lands there) or in place.
    Keys already on those frames are replaced."""
    start = clip.origin if at_frame is None else int(at_frame)
    fr = clip.rel_frames + start
    f, v, va, ke, t, s = _parts(d)
    n = len(fr)
    if d.is_track:
        tt, ss = np.zeros(n, np.int8), np.full((n, 2), np.nan)
    else:
        tt, ss = clip.tangents, clip.slopes
    return rebuild(d, np.concatenate([f, fr]), np.concatenate([v, clip.values]),
                   np.concatenate([va, np.ones(n, bool)]), np.concatenate([ke, np.full(n, d.is_track)]),
                   np.concatenate([t, tt]), np.vstack([s, ss]))


def patch(d: ChannelData, sel) -> ChannelData:
    """Patch CVs: the selected keys are replaced by a smooth curve through the
    unselected keys around them (cubic over up to two keys on each side,
    linear when there are fewer). Keys at the ends of the curve are held at
    the nearest unselected value."""
    m = _mask(d, sel)
    keep = ~m & d.valid
    if not m.any() or keep.sum() == 0:
        return d.copy()
    out = d.copy()
    fk, vk = d.frames[keep].astype(float), d.values[keep]
    for i in np.flatnonzero(m):
        f = float(d.frames[i])
        lo, hi = fk[fk < f], fk[fk > f]
        if not len(lo) or not len(hi):
            out.values[i] = vk[np.argmin(np.abs(fk - f))]
            continue
        pick = np.r_[np.flatnonzero(fk < f)[-2:], np.flatnonzero(fk > f)[:2]]
        x, y = fk[pick], vk[pick]
        deg = min(3, len(x) - 1)
        out.values[i] = float(np.polyval(np.polyfit(x - f, y, deg), 0.0))
    return out


def set_key_values(d: ChannelData, values: dict[int, float]) -> ChannelData:
    """Edit Curve Keys: the keys at the given frames set to the given values."""
    out = d.copy()
    for f, v in values.items():
        k = np.flatnonzero(out.frames == int(f))
        if len(k):
            out.values[k[0]] = float(v)
    return out
