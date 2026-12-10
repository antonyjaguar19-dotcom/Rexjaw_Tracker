"""Post filters on solved camera and object paths (as 3DE's postfilter modes).

Each camera (tx ty tz rx ry rz focal) and each object point group
(tx ty tz rx ry rz) picks a filter per channel in ``Node.postfilter``:
``{channel: {"type": TYPE, "value": 0..100}}``. The value is a strength in
percent: 0 changes nothing, 100 is the strongest the type does.

Types:

* ``off``      no filtering.
* ``smooth``   Gaussian average over neighbouring frames (sigma up to 12 frames).
* ``fourier``  low-pass: shake above a cut-off frequency is removed (the cut-off
  falls from the Nyquist frequency to 1/60 cycles per frame).
* ``median``   running median: removes single-frame spikes (window up to 15 frames).

The unfiltered solve is kept as ``raw:<channel>`` curves on the node, so a
filter can be changed later and re-run from it without a new Calc. Calc
replaces the raw curves (and drops them where no filter is on). Locked
channels (``Node.locked``) are never filtered; locked frame ranges keep the
channel's current keys.

When the filter runs (as in 3DE): setting the type and strength only stores
them (``settings_cmds``). The curves are filtered at the end of the next Calc
(``after_solve_cmds``, Alt+C) or by Filter All Curves / Filter Now
(``apply_cmds``). ``postfilter["applied"]`` keeps the settings the curves were
last filtered with, so settings that are not applied yet (``out_of_date``) are
not mistaken for curves edited by hand.
"""
from __future__ import annotations

import copy

import numpy as np

from rexjaw.core.commands import Command, SetCurve, SetData
from rexjaw.core.curves import frame_locks as FL
from rexjaw.core.scene import Camera, Curve, Node, PointGroup

TYPES = ("off", "smooth", "fourier", "median")
APPLIED = "applied"           # key in Node.postfilter: {channel: settings} the curves were filtered with
TYPE_LABELS = {"off": "Off", "smooth": "Smooth (Gaussian)", "fourier": "Fourier low-pass", "median": "Median (spikes)"}
RAW = "raw:"
CAMERA_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz", "focal")
GROUP_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
ANGLES = ("rx", "ry", "rz")


def raw_channel(ch: str) -> str:
    return f"{RAW}{ch}"


def channels(node: Node) -> tuple[str, ...]:
    if isinstance(node, Camera):
        return CAMERA_CHANNELS
    if isinstance(node, PointGroup) and node.kind == "object":
        return GROUP_CHANNELS
    return ()


def setting(node: Node, ch: str) -> tuple[str, float]:
    d = getattr(node, "postfilter", {}).get(ch) or {}
    t = str(d.get("type", "off"))
    t = t if t in TYPES else "off"
    v = float(min(100.0, max(0.0, float(d.get("value", 0.0)))))
    return t, v


def _clean(d) -> tuple[str, float]:
    d = d or {}
    t = str(d.get("type", "off"))
    t = t if t in TYPES else "off"
    v = float(min(100.0, max(0.0, float(d.get("value", 0.0)))))
    return (t, v) if t != "off" and v > 0 else ("off", 0.0)


def applied_setting(node: Node, ch: str) -> tuple[str, float]:
    """The filter the channel's keys were made with (projects from before
    "applied" was kept: the current settings)."""
    pf = getattr(node, "postfilter", {})
    if APPLIED not in pf:
        return _clean(pf.get(ch))
    return _clean(pf[APPLIED].get(ch))


def out_of_date(node: Node) -> list[str]:
    """Channels whose filter settings changed since their keys were filtered:
    the next Calc (or Filter Now) applies them."""
    out = []
    for ch in channels(node):
        if ch in node.locked:
            continue
        c = node.curves.get(ch)
        if c is None or not len(c):
            continue
        if _clean(getattr(node, "postfilter", {}).get(ch)) != applied_setting(node, ch):
            out.append(ch)
    return out


def _with_applied(pf: dict, node: Node, chans, probe: Node) -> dict:
    """pf with the settings of chans (as in probe) recorded as applied."""
    pf = copy.deepcopy(pf)
    applied = copy.deepcopy(pf.get(APPLIED, {})) if APPLIED in pf else {
        ch: {"type": t, "value": v} for ch in channels(node) for t, v in [applied_setting(node, ch)] if t != "off"}
    for ch in chans:
        t, v = _clean((getattr(probe, "postfilter", {}) or {}).get(ch))
        if t == "off":
            applied.pop(ch, None)
        else:
            applied[ch] = {"type": t, "value": v}
    pf[APPLIED] = applied
    return pf


def settings_cmds(node: Node, changes: dict) -> list[Command]:
    """Store new filter settings ({channel: (type, value)}) without filtering:
    the next Calc applies them (3DE)."""
    pf = with_settings(node, changes)
    if APPLIED not in pf:            # remember what the keys were filtered with
        pf[APPLIED] = {ch: {"type": t, "value": v} for ch in channels(node)
                       for t, v in [applied_setting(node, ch)] if t != "off"}
    if pf == getattr(node, "postfilter", {}):
        return []
    return [SetData(node.id, "postfilter", pf, "Post filter settings")]


def is_on(node: Node, ch: str) -> bool:
    t, v = setting(node, ch)
    return t != "off" and v > 0


def active_channels(node: Node) -> list[str]:
    return [ch for ch in channels(node) if is_on(node, ch)]


def with_settings(node: Node, changes: dict) -> dict:
    """node.postfilter with {channel: (type, value)} changes applied (validated)."""
    new = copy.deepcopy(getattr(node, "postfilter", {}))
    for ch, (t, v) in changes.items():
        if ch not in channels(node):
            raise KeyError(f"{node.name}: no post filter channel {ch!r}")
        if t not in TYPES:
            raise ValueError(f"post filter type must be one of {TYPES}")
        v = float(min(100.0, max(0.0, float(v))))
        if t == "off" and v == 0:
            new.pop(ch, None)
        else:
            new[ch] = {"type": t, "value": v}
    return new


# -------------------------------------------------------------------- filters


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    """Odd reflection about the ends: keeps the end values and slopes."""
    n = min(n, len(v) - 1)
    if n <= 0:
        return v
    head = 2 * v[0] - v[1:n + 1][::-1]
    tail = 2 * v[-1] - v[-n - 1:-1][::-1]
    return np.r_[head, v, tail]


def gaussian(v, sigma: float) -> np.ndarray:
    v = np.asarray(v, np.float64)
    if sigma <= 0 or len(v) < 3:
        return v.copy()
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = min(r, len(v) - 1)
    vp = _pad(v, pad)
    if pad < r:                                     # short curve: hold the padded ends
        vp = np.r_[np.full(r - pad, vp[0]), vp, np.full(r - pad, vp[-1])]
    return np.convolve(vp, k, mode="valid")


def lowpass(v, cutoff: float) -> np.ndarray:
    """Remove frequencies above cutoff (cycles per frame, 0..0.5), soft edge."""
    v = np.asarray(v, np.float64)
    n = len(v)
    if n < 4 or cutoff >= 0.5:
        return v.copy()
    line = np.linspace(v[0], v[-1], n)            # take the trend out so the ends don't ring
    d = v - line
    m = n
    dp = np.r_[d, -d[::-1]]                       # odd extension: periodic and continuous
    F = np.fft.rfft(dp)
    f = np.fft.rfftfreq(len(dp))
    edge = max(cutoff * 0.25, 0.5 / len(dp))
    gain = np.clip((cutoff + edge - f) / (2 * edge), 0.0, 1.0)
    out = np.fft.irfft(F * gain, len(dp))[:m]
    return out + line


def median(v, window: int) -> np.ndarray:
    v = np.asarray(v, np.float64)
    if window < 3 or len(v) < 3:
        return v.copy()
    h = window // 2
    vp = _pad(v, h)
    if len(vp) - len(v) < 2 * h:
        e = h - (len(vp) - len(v)) // 2
        vp = np.r_[np.full(e, vp[0]), vp, np.full(e, vp[-1])]
    win = np.lib.stride_tricks.sliding_window_view(vp, 2 * h + 1)
    return np.median(win, axis=1)


def filter_values(values, kind: str, value: float, angle: bool = False) -> np.ndarray:
    """Filter one channel's values (one per frame, in frame order)."""
    v = np.asarray(values, np.float64)
    s = float(min(100.0, max(0.0, value))) / 100.0
    if kind == "off" or s <= 0 or len(v) < 3:
        return v.copy()
    if angle:
        v = np.degrees(np.unwrap(np.radians(v)))
    if kind == "smooth":
        out = gaussian(v, 12.0 * s ** 1.5)
    elif kind == "fourier":
        out = lowpass(v, 0.5 * (1.0 / 30.0) ** s)    # 0.5 (nothing removed) .. 1/60 cycles/frame
    elif kind == "median":
        out = median(v, 2 * int(round(7 * s)) + 1)
    else:
        raise ValueError(f"unknown post filter {kind!r}")
    return out


def filter_curve(node: Node, ch: str, source: Curve, kind: str, value: float) -> Curve:
    """Filtered copy of a curve; locked frames keep the node's current values."""
    vals = filter_values(source.values, kind, value, angle=ch in ANGLES)
    cur = node.curves.get(ch)
    lk = FL.mask(node, ch, source.frames)
    if lk.any() and cur is not None and len(cur):
        vals[lk] = cur.evaluate(source.frames[lk].astype(np.float64))
    return Curve(source.frames, vals, source.interp)


# ------------------------------------------------------------------- commands


def _source(node: Node, ch: str) -> Curve | None:
    raw = node.curves.get(raw_channel(ch))
    if raw is not None and len(raw):
        return raw
    c = node.curves.get(ch)
    return c if c is not None and len(c) else None


def expected(node: Node, ch: str) -> Curve | None:
    """What the channel should hold with its filter run on the raw solve."""
    src = _source(node, ch)
    if src is None:
        return None
    t, v = applied_setting(node, ch)
    return filter_curve(node, ch, src, t, v)


def hand_edited(node: Node) -> list[str]:
    """Channels whose keys differ from (raw solve -> current filter): edited by hand."""
    out = []
    for ch in channels(node):
        if raw_channel(ch) not in node.curves or ch in node.locked:
            continue
        exp, cur = expected(node, ch), node.curves.get(ch)
        if exp is None or cur is None:
            continue
        if len(exp) != len(cur) or not np.array_equal(exp.frames, cur.frames) \
                or not np.allclose(exp.values, cur.values, atol=1e-9, rtol=0):
            out.append(ch)
    return out


def apply_cmds(node: Node, changes: dict | None = None, from_current: bool = False) -> list[Command]:
    """Commands that set new filter settings (changes: {channel: (type, value)})
    and re-filter the channels.

    The raw solve is the source; a channel without one takes its current keys
    as the raw solve. from_current: filter the current keys instead, and make
    them the new raw solve (after hand edits)."""
    cmds: list[Command] = []
    pf = with_settings(node, changes) if changes else copy.deepcopy(getattr(node, "postfilter", {}))
    probe = copy.copy(node)
    probe.postfilter = pf
    pf = _with_applied(pf, node, [ch for ch in channels(node) if ch not in node.locked], probe)
    if pf != getattr(node, "postfilter", {}):
        cmds.append(SetData(node.id, "postfilter", pf, "Post filter"))
    for ch in channels(node):
        if ch in node.locked:
            continue
        cur = node.curves.get(ch)
        if cur is None or not len(cur):
            continue
        raw = node.curves.get(raw_channel(ch))
        src = cur if (from_current or raw is None or not len(raw)) else raw
        t, v = setting(probe, ch)
        if t == "off" or v <= 0:
            if raw is not None and not from_current:
                if raw != cur:
                    cmds.append(SetCurve(node.id, ch, copy.deepcopy(raw)))   # back to the raw solve
            if raw is not None:
                cmds.append(SetCurve(node.id, raw_channel(ch), None))
            continue
        if raw is None or from_current:
            cmds.append(SetCurve(node.id, raw_channel(ch), copy.deepcopy(src)))
        new = filter_curve(node, ch, src, t, v)
        if new != cur:
            cmds.append(SetCurve(node.id, ch, new))
    return cmds


def needed(project, solved) -> bool:
    """True when a Calc that wrote the (node id, channel) pairs in solved needs post filtering."""
    for nid, ch in solved:
        node = project.try_find(nid)
        if node is not None and ch in channels(node) and (is_on(node, ch) or raw_channel(ch) in node.curves):
            return True
    return False


def after_solve_cmds(project, solved) -> tuple[list[Command], list[str]]:
    """After a Calc's result is in the project: for every (node id, channel)
    the Calc wrote (solved), store the new raw solve and filter it when the
    node has a post filter on that channel (locked frames are left alone); drop
    the raw curve where no filter is on. Returns (commands, ["camera1: tx ty", ...])."""
    cmds: list[Command] = []
    done: list[str] = []
    solved = set(solved)
    for node in list(project.cameras) + [g for g in project.groups if g.kind == "object"]:
        chans = []
        for ch in channels(node):
            if (node.id, ch) not in solved:
                continue
            cur = node.curves.get(ch)
            raw = node.curves.get(raw_channel(ch))
            if not is_on(node, ch) or ch in node.locked or cur is None or not len(cur):
                if raw is not None:
                    cmds.append(SetCurve(node.id, raw_channel(ch), None))
                continue
            t, v = setting(node, ch)
            cmds.append(SetCurve(node.id, raw_channel(ch), copy.deepcopy(cur)))
            new = filter_curve(node, ch, cur, t, v)
            if new != cur:
                cmds.append(SetCurve(node.id, ch, new))
            chans.append(ch)
        written = [ch for ch in channels(node) if (node.id, ch) in solved and ch not in node.locked]
        if written:
            pf = _with_applied(getattr(node, "postfilter", {}), node, written, node)
            if pf != getattr(node, "postfilter", {}):
                cmds.append(SetData(node.id, "postfilter", pf, "Post filter"))
        if chans:
            done.append(f"{node.name}: {' '.join(chans)}")
    return cmds, done


def filter_all_cmds(project, how: str = "raw") -> tuple[list[Command], list[str]]:
    """Filter All Curves (3DE): every camera and object group filtered with
    its current settings. how: "raw" filters the raw solve, "current" the
    current keys (after hand edits). Returns (commands, ["camera1: tx ty", ...])."""
    cmds: list[Command] = []
    done: list[str] = []
    for node in list(project.cameras) + [g for g in project.groups if g.kind == "object"]:
        if not active_channels(node) and not any(raw_channel(ch) in node.curves for ch in channels(node)):
            continue
        c = apply_cmds(node, None, from_current=how == "current")
        if c:
            cmds += c
            done.append(f"{node.name}: {summary(node)}")
    return cmds, done


def summary(node: Node) -> str:
    on = [f"{ch} {setting(node, ch)[0]} {setting(node, ch)[1]:g}" for ch in active_channels(node)]
    return ", ".join(on) if on else "off"
