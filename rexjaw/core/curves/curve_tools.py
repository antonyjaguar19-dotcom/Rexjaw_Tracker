"""Curve Editor tools (3DE's Curve Editor Edit-menu scripts, written for
RexJaw): Euler flipping filter, reverse curves, export and import of curves as
text, import from CSV.

All work on ``ChannelData`` (``rexjaw.core.curves.channels``) and return new
data; the editor commits them as one undo step. No Qt.

Text format written by ``export_text`` (and read by ``import_text``)::

    # rexjaw curves 1
    curve <node name> <channel>
    <frame> <value>
    ...

``import_csv`` reads two columns (frame, value), with or without a header
line, separated by commas, semicolons, tabs or spaces.
"""
from __future__ import annotations

import csv
import io

import numpy as np

from rexjaw.core.curves.channels import ChannelData

ROTATION_CHANNELS = ("rx", "ry", "rz")


def _with_values(d: ChannelData, frames, values) -> ChannelData:
    order = np.argsort(np.asarray(frames), kind="stable")
    frames = np.asarray(frames)[order]
    values = np.asarray(values, np.float64)[order]
    valid = d.valid[order] if d.valid is not None and len(d.valid) == len(order) else None
    keyed = d.keyed[order] if d.keyed is not None and len(d.keyed) == len(order) else None
    return ChannelData(frames, values, valid, keyed, None, None, d.interp, d.is_track)


# ------------------------------------------------------------- euler filter


def unwrap_degrees(values) -> np.ndarray:
    """Add whole turns so no step between neighbours is more than 180 degrees."""
    v = np.asarray(values, np.float64)
    if len(v) < 2:
        return v.copy()
    return np.degrees(np.unwrap(np.radians(v)))


def euler_filter(d: ChannelData) -> ChannelData | None:
    """One rotation curve without jumps of whole turns (None when unchanged)."""
    if d is None or len(d.values) < 2:
        return None
    v = unwrap_degrees(d.values)
    if np.allclose(v, d.values):
        return None
    return _with_values(d, d.frames, v)


def euler_filter_xyz(frames, rx, ry, rz, order: str = "ZXY") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation curves of one node without flips: at every frame the Euler
    solution closest to the previous frame is taken, either (a, b, c) or the
    equivalent (a + 180, 180 - b, c + 180), each with whole turns added."""
    from rexjaw.core.solve import transforms as T

    r = np.stack([np.asarray(rx, float), np.asarray(ry, float), np.asarray(rz, float)], 1)
    if len(r) < 2:
        return r[:, 0].copy(), r[:, 1].copy(), r[:, 2].copy()
    # which channel is the middle one of the order: the alternate solution mirrors it
    axes = {"x": 0, "y": 1, "z": 2}
    mid = axes[order.lower()[1]]
    out = r.copy()
    for i in range(1, len(r)):
        prev = out[i - 1]
        cands = [r[i].copy()]
        alt = r[i] + 180.0
        alt[mid] = 180.0 - r[i][mid]
        if np.allclose(T.euler_to_matrix(alt, order), T.euler_to_matrix(r[i], order), atol=1e-6):
            cands.append(alt)
        best, bd = None, np.inf
        for c in cands:
            c = c + 360.0 * np.round((prev - c) / 360.0)
            dist = float(np.abs(c - prev).sum())
            if dist < bd:
                best, bd = c, dist
        out[i] = best
    return out[:, 0], out[:, 1], out[:, 2]


# ------------------------------------------------------------------ reverse


def reverse(d: ChannelData, first: int | None = None, last: int | None = None) -> ChannelData | None:
    """The curve played backwards between first and last (default: its own
    range): the value at frame f becomes the old value at first + last - f."""
    if d is None or not len(d.frames):
        return None
    f0 = int(d.frames.min()) if first is None else int(first)
    f1 = int(d.frames.max()) if last is None else int(last)
    frames = d.frames.astype(np.int64).copy()
    inside = (frames >= f0) & (frames <= f1)
    if not inside.any():
        return None
    frames[inside] = f0 + f1 - frames[inside]
    return _with_values(d, frames, d.values)


# ------------------------------------------------------------ text, csv


def export_text(curves) -> str:
    """curves: iterable of (node name, channel, ChannelData)."""
    lines = ["# rexjaw curves 1"]
    for name, channel, d in curves:
        lines.append(f"curve {name.replace(' ', '_')} {channel}")
        for f, v in zip(d.frames, d.values):
            lines.append(f"{int(f)} {float(v):.10g}")
    return "\n".join(lines) + "\n"


def import_text(text: str) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(node name, channel, frames, values) for every curve in export_text's
    format; a file of bare "frame value" lines gives one curve with no name."""
    out = []
    name = chan = ""
    frames: list[int] = []
    values: list[float] = []

    def flush():
        if frames:
            out.append((name, chan, np.array(frames, np.int32), np.array(values, np.float64)))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "curve":
            flush()
            frames, values = [], []
            name = parts[1] if len(parts) > 1 else ""
            chan = parts[2] if len(parts) > 2 else ""
            continue
        if len(parts) < 2:
            raise ValueError(f"cannot read line: {raw!r}")
        frames.append(int(round(float(parts[0]))))
        values.append(float(parts[1]))
    flush()
    return out


def import_csv(text: str) -> tuple[np.ndarray, np.ndarray]:
    """(frames, values) from the first two columns of a CSV text."""
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
    except csv.Error:
        dialect = csv.excel
    frames, values = [], []
    for row in csv.reader(io.StringIO(text), dialect):
        cells = [c.strip() for c in row if c.strip()]
        if len(cells) < 2:
            continue
        try:
            f, v = float(cells[0]), float(cells[1])
        except ValueError:
            if not frames:          # a header line
                continue
            raise ValueError(f"cannot read row: {row!r}") from None
        frames.append(int(round(f)))
        values.append(v)
    if not frames:
        raise ValueError("no frame, value rows found")
    f = np.array(frames, np.int32)
    v = np.array(values, np.float64)
    order = np.argsort(f, kind="stable")
    return f[order], v[order]


def as_data(frames, values, like: ChannelData | None = None) -> ChannelData:
    """New curve data (keeps the interpolation of `like`)."""
    interp = like.interp if like is not None else "linear"
    return ChannelData(np.asarray(frames, np.int32), np.asarray(values, np.float64), None, None, None, None,
                       interp, False)
