"""Locked frame ranges on camera and object channels.

A whole channel is locked with its name in ``Node.locked`` (as before). On
top of that, a camera (tx ty tz rx ry rz focal) or an object point group
(tx ty tz rx ry rz) can lock frame ranges of a channel:
``Node.locked_frames = {channel: [[first, last], ...]}`` (inclusive, sorted,
merged). Calc and the post filters keep the channel's keys on locked frames
exactly as they are; the free frames are solved around them, with a soft pull
near the edges of each range so the path joins without a pop. Locked frames
can still be edited by hand in the Curve Editor.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetData
from rexjaw.core.scene import Camera, Node, PointGroup

CAMERA_LOCKABLE = ("tx", "ty", "tz", "rx", "ry", "rz", "focal")
GROUP_LOCKABLE = ("tx", "ty", "tz", "rx", "ry", "rz")


def lockable(node: Node, channel: str) -> bool:
    if isinstance(node, Camera):
        return channel in CAMERA_LOCKABLE
    if isinstance(node, PointGroup):
        return node.kind == "object" and channel in GROUP_LOCKABLE
    return False


def ranges(node: Node, channel: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in getattr(node, "locked_frames", {}).get(channel, [])]


def _merge(rs) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted((min(a, b), max(a, b)) for a, b in rs):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([int(a), int(b)])
    return out


def _runs(frames) -> list[tuple[int, int]]:
    f = np.unique(np.asarray(frames, np.int64))
    if not len(f):
        return []
    cut = np.nonzero(np.diff(f) > 1)[0]
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(f) - 1]
    return [(int(f[s]), int(f[e])) for s, e in zip(starts, ends)]


def mask(node: Node, channel: str, frames) -> np.ndarray:
    """True for the frames (any numbers) inside a locked range of the channel.
    A whole-channel lock is NOT included (check ``channel in node.locked``)."""
    f = np.asarray(frames, np.float64).reshape(-1)
    m = np.zeros(len(f), bool)
    for a, b in ranges(node, channel):
        m |= (f >= a - 1e-6) & (f <= b + 1e-6)
    return m


def any_locked(node: Node, channel: str) -> bool:
    return channel in node.locked or bool(ranges(node, channel))


def set_frames_cmds(node: Node, channel: str, frames, locked: bool) -> list[Command]:
    """Lock (or unlock) the given frames of a channel; one SetData."""
    return set_many_cmds(node, {channel: frames}, locked)


def set_many_cmds(node: Node, items: dict, locked: bool) -> list[Command]:
    """Lock (or unlock) frames of several channels of one node: {channel: frames}; one SetData."""
    have = {ch: [list(r) for r in rs] for ch, rs in getattr(node, "locked_frames", {}).items()}
    changed = False
    for channel, frames in items.items():
        if lockable(node, channel):
            changed |= _apply(have, channel, frames, locked)
    if not changed:
        return []
    return [SetData(node.id, "locked_frames", have, "Lock frames" if locked else "Unlock frames")]


def _apply(have: dict, channel: str, frames, locked: bool) -> bool:
    cur = _merge(have.get(channel, []))
    if locked:
        new = _merge(cur + [list(r) for r in _runs(frames)])
    else:
        drop = set(np.unique(np.asarray(frames, np.int64)).tolist())
        keep: list[list[int]] = []
        for a, b in cur:
            fr = [f for f in range(a, b + 1) if f not in drop]
            keep += [list(r) for r in _runs(fr)]
        new = _merge(keep)
    if new == cur:
        return False
    if new:
        have[channel] = new
    else:
        have.pop(channel, None)
    return True


def clear_cmds(node: Node, channels) -> list[Command]:
    have = dict(getattr(node, "locked_frames", {}))
    if not any(ch in have for ch in channels):
        return []
    for ch in channels:
        have.pop(ch, None)
    return [SetData(node.id, "locked_frames", have, "Unlock frames")]


def join_targets(frames, values, locked, reach: int = 3):
    """Soft targets for free frames next to locked runs: the locked path carried
    on with its edge slope, weight fading from 1 (next to the range) to 0.

    frames, values: one channel per solver row (sorted frames); locked: mask.
    Returns (row indices, target values, weights 0..1)."""
    frames = np.asarray(frames, np.int64)
    values = np.asarray(values, np.float64)
    locked = np.asarray(locked, bool)
    idx, tv, tw = [], [], []
    n = len(frames)
    i = 0
    while i < n:
        if not locked[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and locked[j + 1]:
            j += 1
        # edge slopes from the locked keys themselves
        s0 = (values[min(i + 1, j)] - values[i]) / max(frames[min(i + 1, j)] - frames[i], 1) if j > i else 0.0
        s1 = (values[j] - values[max(j - 1, i)]) / max(frames[j] - frames[max(j - 1, i)], 1) if j > i else 0.0
        for d in range(1, reach + 1):
            w = (reach + 1 - d) / (reach + 1)
            a = i - d
            if a >= 0 and not locked[a]:
                idx.append(a)
                tv.append(values[i] + s0 * (frames[a] - frames[i]))
                tw.append(w)
            b = j + d
            if b < n and not locked[b]:
                idx.append(b)
                tv.append(values[j] + s1 * (frames[b] - frames[j]))
                tw.append(w)
        i = j + 1
    return np.asarray(idx, np.int64), np.asarray(tv, np.float64), np.asarray(tw, np.float64)
