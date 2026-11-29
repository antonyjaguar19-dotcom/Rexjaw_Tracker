"""Lens metadata import (per-frame focal, focus distance, iris) from CSV or JSON.

CSV: a header row and one row per frame. Column names are matched loosely
(case and punctuation ignored): frame / frm / f / timecode-free frame number;
focal / focal_length / focal_mm / lens_focal; focus / focus_distance / focus_m
/ distance; iris / t_stop / f_stop / aperture / stop. A unit in the column
name (focus_mm, "Focus (ft)") sets the focus unit, else `focus_unit` is used.
Separator is detected (comma, semicolon, tab).

JSON: a list of per-frame objects with those keys, a dict of lists
({"frame": [...], "focal": [...]}), or a dict keyed by frame number.

The result becomes Lens curves: focal_mm, focus_m and iris (f-number). Iris is
stored as metadata only; no model uses it.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rexjaw.core.scene import Curve

_ALIASES = {
    "frame": ("frame", "frm", "f", "framenumber", "frameno", "fr"),
    "focal": ("focal", "focallength", "focalmm", "lensfocal", "zoom", "focallengthmm"),
    "focus": ("focus", "focusdistance", "focusm", "distance", "focusdist", "subjectdistance"),
    "iris": ("iris", "tstop", "fstop", "aperture", "stop", "fnumber"),
}
FOCUS_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048, "in": 0.0254}


@dataclass
class LensMetadata:
    frames: np.ndarray
    focal_mm: np.ndarray | None = None
    focus_m: np.ndarray | None = None
    iris: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.frames)


def _norm(name: str) -> tuple[str, str]:
    """(canonical column, unit found in the name)."""
    low = name.strip().lower()
    unit = ""
    m = re.search(r"[\(\[_ ](mm|cm|m|ft|in|feet|inch|inches|metres|meters)[\)\]]?\s*$", low)
    if m:
        unit = {"feet": "ft", "inch": "in", "inches": "in", "metres": "m", "meters": "m"}.get(m.group(1), m.group(1))
    key = re.sub(r"[^a-z]", "", low)
    for canon, names in _ALIASES.items():
        for n in names:
            if key == n or (unit and key == n + unit) or key == n + "mm" or key == n + "m":
                return canon, unit
    for canon, names in _ALIASES.items():
        if any(key.startswith(n) and len(n) > 2 for n in names):
            return canon, unit
    return "", unit


def _num(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    if s in ("inf", "infinity", "∞"):
        return 1e6
    m = re.match(r"^[tf/]*\s*([-+]?\d*\.?\d+(e[-+]?\d+)?)", s)
    if not m:
        raise ValueError(f"not a number: {v!r}")
    return float(m.group(1))


def _rows_from_json(data) -> list[dict]:
    if isinstance(data, list):
        return [dict(r) for r in data]
    if isinstance(data, dict):
        lists = {k: v for k, v in data.items() if isinstance(v, list)}
        if lists:
            n = max(len(v) for v in lists.values())
            return [{k: v[i] for k, v in lists.items() if i < len(v)} for i in range(n)]
        rows = []
        for k, v in data.items():
            if isinstance(v, dict):
                rows.append({"frame": k, **v})
        return rows
    raise ValueError("unrecognised JSON lens metadata")


def parse_metadata(text: str, kind: str = "csv", focus_unit: str = "m") -> LensMetadata:
    if kind == "json":
        rows = _rows_from_json(json.loads(text))
    else:
        sample = text[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if not rows:
        raise ValueError("no rows")
    cols: dict[str, str] = {}
    units: dict[str, str] = {}
    for name in rows[0].keys():
        if name is None:
            continue
        canon, unit = _norm(str(name))
        if canon and canon not in cols:
            cols[canon] = name
            units[canon] = unit
    if "frame" not in cols:
        raise ValueError("no frame column (expected one named frame)")
    if not ({"focal", "focus", "iris"} & cols.keys()):
        raise ValueError("no focal, focus or iris column")
    fscale = FOCUS_UNITS.get(units.get("focus") or focus_unit, None)
    if fscale is None:
        raise ValueError(f"unknown focus unit {focus_unit!r}")
    fl_scale = {"mm": 1.0, "cm": 10.0, "m": 1000.0}.get(units.get("focal") or "mm", 1.0)
    data: dict[int, dict[str, float]] = {}
    for r in rows:
        try:
            fr = int(round(_num(r[cols["frame"]])))
        except (ValueError, TypeError, KeyError):
            continue  # blank or comment line
        vals = data.setdefault(fr, {})
        for canon in ("focal", "focus", "iris"):
            if canon in cols:
                raw = r.get(cols[canon])
                if raw is None or str(raw).strip() == "":
                    continue
                v = _num(raw)
                if canon == "focus":
                    v = min(1e6, max(0.01, v * fscale)) if v < 1e6 else 1e6
                elif canon == "focal":
                    v *= fl_scale
                vals[canon] = v
    if not data:
        raise ValueError("no readable rows")
    frames = np.array(sorted(data), np.int32)

    def column(canon):
        if canon not in cols:
            return None
        v = np.array([data[f].get(canon, np.nan) for f in frames], np.float64)
        return None if np.all(np.isnan(v)) else v

    return LensMetadata(frames, column("focal"), column("focus"), column("iris"))


def read_metadata(path: str | Path, focus_unit: str = "m") -> LensMetadata:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    kind = "json" if path.suffix.lower() == ".json" or text.lstrip().startswith(("[", "{")) else "csv"
    return parse_metadata(text, kind, focus_unit)


def metadata_curves(meta: LensMetadata, frame_offset: int = 0, interp: str = "linear") -> dict[str, Curve]:
    """Lens channel -> Curve. Frames with no value for a channel are skipped."""
    out = {}
    for ch, v in (("focal_mm", meta.focal_mm), ("focus_m", meta.focus_m), ("iris", meta.iris)):
        if v is None:
            continue
        ok = np.isfinite(v)
        if ok.any():
            out[ch] = Curve(meta.frames[ok] + frame_offset, v[ok], interp)
    return out
