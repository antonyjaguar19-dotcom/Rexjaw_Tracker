"""Small helpers shared by the writers."""
from __future__ import annotations

import re

import numpy as np


def num(v: float) -> str:
    """Shortest text that reads back as the same double (12 significant digits)."""
    v = float(v)
    if not np.isfinite(v):
        raise ValueError("cannot write a non-finite number")
    if v == 0.0:
        return "0"
    s = f"{v:.12g}"
    return s


def nums(vals, sep: str = " ") -> str:
    return sep.join(num(v) for v in np.asarray(vals, float).reshape(-1))


class Namer:
    """Valid, unique identifiers for hosts that restrict node names."""

    def __init__(self, allow: str = r"A-Za-z0-9_", prefix: str = "n"):
        self._bad = re.compile(f"[^{allow}]")
        self.prefix = prefix
        self.used: set[str] = set()

    def __call__(self, name: str) -> str:
        base = self._bad.sub("_", (name or self.prefix).strip()) or self.prefix
        if base[0].isdigit():
            base = f"{self.prefix}{base}"
        cand, i = base, 1
        while cand.lower() in self.used:
            i += 1
            cand = f"{base}_{i}"
        self.used.add(cand.lower())
        return cand


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = (color or "#ffffff").lstrip("#")
    if len(c) != 6:
        return (1.0, 1.0, 1.0)
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def fps_label(fps: float) -> str:
    return f"{fps:.3f}".rstrip("0").rstrip(".")


HEADER_NOTE = "Written by RexJaw Tracker"
