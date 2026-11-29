"""Image sequences: find every frame of a sequence from one file or a pattern.

Patterns use '#' for padded digits (plate.####.exr), printf style (plate.%04d.exr)
or '@' for unpadded numbers (plate.@.exr). A file with no frame number is a
still, shown on every frame.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTENSIONS = {".exr", ".jpg", ".jpeg", ".png"}

_NUM_AT_END = re.compile(r"^(?P<head>.*?)(?P<num>\d+)(?P<tail>\.[^.\\/]+)$")
_HASHES = re.compile(r"#+")
_PRINTF = re.compile(r"%0?(\d*)d")


@dataclass
class Sequence:
    head: str            # directory + file name up to the frame number
    tail: str            # extension (and anything after the number)
    padding: int         # digits; 0 = unpadded
    frames: list[int] = field(default_factory=list)
    still: str = ""      # set when the source is a single image without a number

    @property
    def pattern(self) -> str:
        if self.still:
            return self.still
        token = "#" * self.padding if self.padding else "@"
        return f"{self.head}{token}{self.tail}"

    @property
    def first(self) -> int:
        return self.frames[0] if self.frames else 1

    @property
    def last(self) -> int:
        return self.frames[-1] if self.frames else 1

    @property
    def is_still(self) -> bool:
        return bool(self.still)

    def path(self, frame: int) -> str:
        if self.still:
            return self.still
        num = f"{frame:0{self.padding}d}" if self.padding else str(frame)
        return f"{self.head}{num}{self.tail}"

    def has(self, frame: int) -> bool:
        if self.still:
            return True
        # frames is sorted; bisect keeps this fast for long shots
        import bisect

        i = bisect.bisect_left(self.frames, frame)
        return i < len(self.frames) and self.frames[i] == frame

    def missing(self) -> list[int]:
        if self.still or not self.frames:
            return []
        have = set(self.frames)
        return [f for f in range(self.first, self.last + 1) if f not in have]


def _scan(head: str, tail: str) -> tuple[list[int], int]:
    """All frame numbers on disk for head+<digits>+tail, and the padding used."""
    folder = os.path.dirname(head) or "."
    prefix = os.path.basename(head)
    rx = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(tail) + r"$", re.IGNORECASE)
    frames: dict[int, str] = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return [], 0
    for name in names:
        m = rx.match(name)
        if m:
            frames.setdefault(int(m.group(1)), m.group(1))
    if not frames:
        return [], 0
    digits = list(frames.values())
    widths = {len(d) for d in digits}
    padded = any(d.startswith("0") and len(d) > 1 for d in digits)
    padding = min(widths) if (padded or len(widths) == 1) else 0
    return sorted(frames), padding


def detect(path: str | os.PathLike) -> Sequence:
    """Sequence from a pattern (####, %04d, @) or from any one frame of it."""
    p = str(path)
    name = os.path.basename(p)
    m = _HASHES.search(name) or _PRINTF.search(name)
    if m or "@" in name:
        if m and m.re is _HASHES:
            pad = len(m.group(0))
            token = m.group(0)
        elif m:
            pad = int(m.group(1) or 0)
            token = m.group(0)
        else:
            pad, token = 0, "@"
        i = p.rfind(token)
        head, tail = p[:i], p[i + len(token):]
        frames, found_pad = _scan(head, tail)
        return Sequence(head, tail, pad or found_pad, frames)

    m2 = _NUM_AT_END.match(name)
    if not m2:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        return Sequence("", "", 0, [1], still=p)
    head = os.path.join(os.path.dirname(p), m2.group("head")) if os.path.dirname(p) else m2.group("head")
    tail = m2.group("tail")
    frames, pad = _scan(head, tail)
    if not frames:
        raise FileNotFoundError(p)
    if pad == 0 and m2.group("num").startswith("0"):
        pad = len(m2.group("num"))
    return Sequence(head, tail, pad, frames)


def is_image(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS
