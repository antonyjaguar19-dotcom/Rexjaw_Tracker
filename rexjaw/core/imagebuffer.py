"""3DE-style image buffers: decode a plate once, keep it small. No Qt.

Modelled on 3DEqualizer4's image cache, as its online help and preferences
describe it:

* Imported images are converted into an internal 8 bit per channel format
  ("8 Bit Color Conversion"). Here the camera's colour transform (input
  colour space -> display / view) is baked in, so frames come out of the
  buffers display-ready and are shown and tracked without a further LUT.
* "Image Cache Size": the memory for the buffers, a share of the RAM
  (``percent``, 3DE suggests 50 %).
* "Image Cache Compression": every imported image is compressed on the fly
  (lossy, ``quality``; 3DE's best setting is about 10:1) and kept in memory;
  showing it again only decompresses it, no file access.
* "Buffer Compression File": the compressed images of a sequence go into one
  file, stored in the sequence directory, the project directory or a custom
  directory. A later session (or a frame dropped from memory) reads it from
  there instead of decoding the plate again: a plate is decoded once.
* "Don't Load Compressed Data into Memory" (``ssd_mode``): only the file
  positions are kept in memory, every frame is read from the buffer
  compression file (best on a local SSD).

Frames are keyed by plate pattern, layer, proxy level and colour key (the
transform baked in); each such combination has its own buffer file. A buffer
file record remembers the size and modification time of the source frame and
is ignored when the source changed. Alpha is not kept (3DE's buffers are RGB
unless asked otherwise): frames come back with alpha 1.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, NamedTuple

import numpy as np

log = logging.getLogger("rexjaw.plates")

STORES = ("sequence", "project", "custom")
EXT = ".rjbc"
_MAGIC = b"RJBC1\n"
_REC = struct.Struct("<iIqqI")      # frame, flags, source mtime_ns, source size, data length
_RAW = 1                            # flag: data is raw uint8 RGB (no compression)


class PlateKey(NamedTuple):
    """Key-like plate id (frame 0) for looking up a plate's buffer file."""
    pattern: str
    layer: str
    frame: int
    proxy: int
    color: str


@dataclass
class BufferSettings:
    enabled: bool = True
    percent: int = 50            # Image Cache Size: % of the RAM for the (compressed) buffers
    compress: bool = True        # Image Cache Compression
    quality: int = 92            # JPEG quality, 50..100 (95+ is close to lossless for tracking)
    ssd_mode: bool = False       # keep only file positions in memory
    store: str = "sequence"      # where buffer compression files go: sequence | project | custom
    custom_dir: str = ""


# ------------------------------------------------------------------ pixels


def bake(rgba: np.ndarray, lut=None) -> np.ndarray:
    """8 bit colour conversion: (h, w, 3) uint8 display values of a float frame.

    `lut` is a rexjaw.core.color.DisplayLUT (input -> display / view), or None
    for values that are display-ready already (clipped to 0..1)."""
    rgb = np.asarray(rgba[..., :3], np.float32)
    if lut is not None:
        from rexjaw.core.track.image import apply_lut

        rgb = apply_lut(lut, rgb)
    out = np.empty(rgb.shape, np.uint8)
    np.multiply(np.clip(rgb, 0.0, 1.0, out=rgb), 255.0, out=rgb)
    np.rint(rgb, out=rgb)
    out[...] = rgb
    return out


def encode(rgb8: np.ndarray, compress: bool, quality: int) -> tuple[bytes, int]:
    """(data, flags) of an (h, w, 3) uint8 frame."""
    if not compress:
        return np.ascontiguousarray(rgb8).tobytes(), _RAW
    import cv2

    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb8[..., ::-1]),
                           [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 10, 100)),
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes(), 0


# 8 bit value -> float16 bits of value / 255 (255 -> 1.0, so alpha comes out 1)
_TO_HALF = (np.arange(256) / 255.0).astype(np.float16).view(np.uint16).reshape(256, 1)


def decode(data: bytes, flags: int, shape: tuple[int, int]) -> np.ndarray:
    """float16 RGBA (h, w, 4), alpha 1, of stored frame data (about 10 ms at 2K)."""
    import cv2

    h, w = shape
    if flags & _RAW:
        rgba = cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2RGBA)
    else:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("corrupt buffer data")
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    return cv2.LUT(rgba, _TO_HALF).view(np.float16)


# ------------------------------------------------------------- buffer file


def _base_name(pattern: str) -> str:
    name = Path(pattern).name
    name = re.sub(r"[#@%].*$", "", name).rstrip("._-") or "plate"
    return re.sub(r"[^\w.-]+", "_", name)


def file_name(pattern: str, layer: str, proxy: int, color: str) -> str:
    """Buffer compression file name of a sequence / layer / proxy / colour."""
    tag = hashlib.sha1(f"{pattern}|{layer}".encode("utf-8")).hexdigest()[:8]
    lyr = re.sub(r"[^\w.-]+", "_", layer) if layer else "rgba"
    return f"{_base_name(pattern)}.{lyr}.p{int(proxy)}.{color or 'raw'}.{tag}{EXT}"


class BufferFile:
    """Append-only buffer compression file: a JSON header, then one record per
    frame. Several threads may read and append; the last record of a frame wins."""

    def __init__(self, path: Path, meta: dict):
        self.path = Path(path)
        self.meta = dict(meta)
        self.index: dict[int, tuple[int, int, int, int, int]] = {}   # frame -> offset, length, flags, mtime, size
        self._lock = threading.Lock()
        self._fh = None
        self._open()

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size < len(_MAGIC) + 4
        self._fh = open(self.path, "w+b" if new else "r+b")
        if new or not self._read_index():
            self._fh.seek(0)
            self._fh.truncate()
            head = json.dumps(self.meta).encode("utf-8")
            self._fh.write(_MAGIC + struct.pack("<I", len(head)) + head)
            self._fh.flush()
            self.index = {}

    def _read_index(self) -> bool:
        fh = self._fh
        fh.seek(0)
        if fh.read(len(_MAGIC)) != _MAGIC:
            return False
        n = struct.unpack("<I", fh.read(4))[0]
        try:
            meta = json.loads(fh.read(n).decode("utf-8"))
        except ValueError:
            return False
        if any(meta.get(k) != self.meta.get(k) for k in ("pattern", "layer", "proxy", "color", "shape")):
            return False       # another plate or setting: start over
        end = fh.seek(0, os.SEEK_END)
        pos = len(_MAGIC) + 4 + n
        while pos + _REC.size <= end:
            fh.seek(pos)
            frame, flags, mtime, size, length = _REC.unpack(fh.read(_REC.size))
            if pos + _REC.size + length > end:
                break                                  # cut short (crash while writing)
            self.index[frame] = (pos + _REC.size, length, flags, mtime, size)
            pos += _REC.size + length
        if pos < end:
            fh.truncate(pos)
        return True

    def has(self, frame: int, stat: tuple[int, int] | None) -> bool:
        e = self.index.get(frame)
        return e is not None and (stat is None or (e[3], e[4]) == tuple(stat))

    def read(self, frame: int, stat: tuple[int, int] | None) -> tuple[bytes, int] | None:
        with self._lock:
            e = self.index.get(frame)
            if e is None or (stat is not None and (e[3], e[4]) != tuple(stat)):
                return None
            self._fh.seek(e[0])
            return self._fh.read(e[1]), e[2]

    def append(self, frame: int, data: bytes, flags: int, stat: tuple[int, int] | None) -> None:
        mtime, size = stat or (0, 0)
        with self._lock:
            end = self._fh.seek(0, os.SEEK_END)
            self._fh.write(_REC.pack(int(frame), int(flags), int(mtime), int(size), len(data)))
            self._fh.write(data)
            self._fh.flush()
            self.index[int(frame)] = (end + _REC.size, len(data), flags, mtime, size)

    def frames(self) -> set[int]:
        return set(self.index)

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


# ----------------------------------------------------------------- buffers


STAT_TTL = 2.0              # seconds a file's stat is trusted (playback asks for every frame, often)
_stat_cache: dict[str, tuple[float, tuple[int, int] | None]] = {}


def source_stat(path: str) -> tuple[int, int] | None:
    """(mtime ns, size) of a source frame; None when it is missing. Looked up
    at most every STAT_TTL seconds per file: buffering checks the whole range
    many times a second, and a stat over a network share is slow."""
    now = time.monotonic()
    hit = _stat_cache.get(path)
    if hit is not None and now - hit[0] < STAT_TTL:
        return hit[1]
    try:
        st = os.stat(path)
        val = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        val = None
    if len(_stat_cache) > 200_000:
        _stat_cache.clear()
    _stat_cache[path] = (now, val)
    return val


class ImageBuffers:
    """The compressed image buffers of every plate, in memory and in buffer
    compression files. Keys are FrameKey-like objects with pattern, layer,
    frame, proxy and color attributes."""

    def __init__(self, settings: BufferSettings | None = None, ram_mb: int = 0, fallback_dir: str = ""):
        self.settings = settings or BufferSettings()
        self.ram_mb = int(ram_mb)
        self.fallback_dir = fallback_dir
        self.project_dir = ""                     # set by the app for store == "project"
        self._ram: "OrderedDict[Hashable, tuple[bytes, int]]" = OrderedDict()
        self._ram_bytes = 0
        self._raw_bytes = 0                       # what the buffers in memory would take uncompressed
        self._files: dict[tuple, BufferFile | None] = {}
        self._shapes: dict[tuple, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self._warned: set[str] = set()
        self.shape_of = None                      # key -> (height, width) of its frames, set by the plates

    # --------------------------------------------------------------- sizes

    @property
    def max_bytes(self) -> int:
        if not self.ram_mb:
            return 4 * 1024 ** 3
        return int(self.ram_mb * 1024 * 1024 * max(1, min(95, int(self.settings.percent))) / 100)

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._ram_bytes

    def ratio(self) -> float:
        """Compression ratio of the buffers in memory (0 when there are none)."""
        with self._lock:
            return self._raw_bytes / self._ram_bytes if self._ram_bytes else 0.0

    def _raw_size(self, key) -> int:
        h, w = self._shapes.get(self._plate(key), (0, 0))
        return int(h) * int(w) * 3

    def frame_bytes(self, width: int, height: int) -> int:
        """Expected memory of one buffered frame (what is stored for it so far, else a guess)."""
        with self._lock:
            n = len(self._ram)
            if n:
                return max(1, self._ram_bytes // n)
        raw = max(1, width * height * 3)
        return raw if not self.settings.compress else max(1, raw // 8)

    # --------------------------------------------------------------- files

    @staticmethod
    def _plate(key) -> tuple:
        return key.pattern, key.layer, int(key.proxy), key.color

    def directory(self, pattern: str) -> Path:
        s = self.settings
        if s.store == "sequence":
            return Path(pattern).parent
        if s.store == "project" and self.project_dir:
            return Path(self.project_dir)
        if s.store == "custom" and s.custom_dir:
            return Path(s.custom_dir)
        return Path(self.fallback_dir or ".")

    def _file(self, key, shape: tuple[int, int] | None = None) -> BufferFile | None:
        plate = self._plate(key)
        with self._lock:
            if plate in self._files:
                return self._files[plate]
        shape = shape or self._shapes.get(plate) or (self.shape_of(key) if self.shape_of is not None else None)
        if shape is None:
            return None
        self._shapes.setdefault(plate, (int(shape[0]), int(shape[1])))
        meta = {"pattern": key.pattern, "layer": key.layer, "proxy": int(key.proxy), "color": key.color,
                "shape": [int(shape[0]), int(shape[1])]}
        name = file_name(*plate)
        bf = None
        for d in (self.directory(key.pattern), Path(self.fallback_dir) if self.fallback_dir else None):
            if d is None:
                continue
            try:
                bf = BufferFile(d / name, meta)
                break
            except OSError as exc:
                if str(d) not in self._warned:
                    self._warned.add(str(d))
                    log.warning("Cannot write buffer compression files to %s (%s)", d, exc)
        with self._lock:
            self._files.setdefault(plate, bf)
            return self._files[plate]

    def open_file(self, key, shape: tuple[int, int]) -> BufferFile | None:
        """The buffer file of a key's plate (created when needed)."""
        self._shapes[self._plate(key)] = (int(shape[0]), int(shape[1]))
        return self._file(key, shape)

    def file_path(self, key) -> str:
        bf = self._file(key)
        return str(bf.path) if bf is not None else ""

    # -------------------------------------------------------------- frames

    def _remember(self, key, data: bytes, flags: int) -> None:
        """Keep compressed data in memory (unless SSD mode), dropping the oldest."""
        if self.settings.ssd_mode:
            return
        raw = self._raw_size(key)
        with self._lock:
            self._drop(key)
            self._ram[key] = (data, flags)
            self._ram_bytes += len(data)
            self._raw_bytes += raw
            while self._ram_bytes > self.max_bytes and len(self._ram) > 1:
                self._drop(next(iter(self._ram)))

    def _drop(self, key) -> None:
        """Forget a buffer in memory (lock held)."""
        old = self._ram.pop(key, None)
        if old is not None:
            self._ram_bytes -= len(old[0])
            self._raw_bytes -= self._raw_size(key)

    def has(self, key, stat=None) -> bool:
        with self._lock:
            if key in self._ram:
                return True
        bf = self._file(key)
        return bf is not None and bf.has(int(key.frame), stat)

    def ready(self, key, stat=None) -> bool:
        """Buffered where it is read from: in memory, or (SSD mode) in its file."""
        with self._lock:
            if key in self._ram:
                return True
        if not self.settings.ssd_mode:
            return False
        bf = self._file(key)
        return bf is not None and bf.has(int(key.frame), stat)

    def get(self, key, stat=None) -> np.ndarray | None:
        """float16 RGBA frame from the buffers, or None when it is not buffered."""
        plate = self._plate(key)
        with self._lock:
            hit = self._ram.get(key)
            if hit is not None:
                self._ram.move_to_end(key)
        if hit is None:
            bf = self._file(key)
            got = bf.read(int(key.frame), stat) if bf is not None else None
            if got is None:
                return None
            hit = got
            self._remember(key, *hit)
        shape = self._shapes.get(plate)
        try:
            return decode(hit[0], hit[1], shape)
        except (ValueError, TypeError) as exc:
            log.warning("Buffered frame %s unreadable (%s); decoding the plate again", key.frame, exc)
            with self._lock:
                self._drop(key)
            return None

    def put(self, key, rgb8: np.ndarray, stat=None) -> np.ndarray:
        """Buffer an 8 bit frame; returns it as it comes back out of the
        buffers (so the first look and every later one are the same)."""
        s = self.settings
        data, flags = encode(rgb8, s.compress, s.quality)
        shape = rgb8.shape[:2]
        bf = self.open_file(key, shape) if s.compress or s.ssd_mode else None
        if bf is not None:
            try:
                bf.append(int(key.frame), data, flags, stat)
            except OSError as exc:
                log.warning("Buffer compression file %s: %s", bf.path, exc)
        else:
            self._shapes[self._plate(key)] = (int(shape[0]), int(shape[1]))
        self._remember(key, data, flags)
        return decode(data, flags, shape)

    def frames(self, pattern: str, layer: str, proxy: int, color: str) -> set[int]:
        """Frames of a plate ready in the buffers: in memory, or (SSD mode) in its file."""
        with self._lock:
            out = {k.frame for k in self._ram if (k.pattern, k.layer, int(k.proxy), k.color)
                   == (pattern, layer, int(proxy), color)}
        if self.settings.ssd_mode:
            out |= self.file_frames(pattern, layer, proxy, color)
        return out

    def file_frames(self, pattern: str, layer: str, proxy: int, color: str) -> set[int]:
        """Frames of a plate in its buffer compression file."""
        bf = self._file(PlateKey(pattern, layer, 0, int(proxy), color))
        return bf.frames() if bf is not None else set()

    def import_file(self, key_of, frames) -> int:
        """Load a plate's buffer file into memory (Import Buffer Compression File).
        key_of(frame) gives the frame's key. Returns the frames loaded."""
        n = 0
        for f in frames:
            k = key_of(f)
            bf = self._file(k)
            got = bf.read(int(f), None) if bf is not None else None
            if got is not None:
                self._remember(k, *got)
                n += 1
        return n

    # -------------------------------------------------------------- admin

    def clear(self, pattern: str | None = None, delete_files: bool = False) -> None:
        """Free the buffers of one plate pattern, or of all (Clear Imagebuffers);
        optionally delete their buffer compression files too."""
        with self._lock:
            for k in [k for k in self._ram if pattern is None or k.pattern == pattern]:
                self._drop(k)
            plates = [pl for pl in self._files if pattern is None or pl[0] == pattern]
            files = [self._files.pop(pl) for pl in plates]
        for bf in files:
            if bf is None:
                continue
            bf.close()
            if delete_files:
                try:
                    bf.path.unlink()
                except OSError as exc:
                    log.warning("Cannot delete %s: %s", bf.path, exc)

    def close(self) -> None:
        with self._lock:
            files = list(self._files.values())
            self._files.clear()
        for bf in files:
            if bf is not None:
                bf.close()
