"""Plates: turn a camera's footage settings into decoded, cached frames.

Two tiers:

* ``cache`` (FrameCache): decoded float16 RGBA frames ready to show or track,
  an LRU with a byte budget.
* ``buffers`` (rexjaw.core.imagebuffer.ImageBuffers, optional): 3DE-style image
  buffers. With them on, a frame is decoded from the plate once, converted to
  8 bit display values (the camera's colour transform baked in, see
  ``color_of``), compressed and kept in memory and in a buffer compression
  file. The decoded tier then only holds the frames around the playhead and
  the tracker's look-ahead; everything else comes back from the buffers.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np

from rexjaw.core import image_io
from rexjaw.core.footage import Sequence, detect
from rexjaw.core.frame_cache import FrameCache
from rexjaw.core.imagebuffer import ImageBuffers, bake, source_stat
from rexjaw.core.scene import Camera

PROXY_LEVELS = (1, 2, 4)
READY_TTL = 2.0     # seconds a frame found buffered is not checked again (buffer_frames)


@dataclass(frozen=True)
class FrameKey:
    pattern: str
    layer: str
    frame: int
    proxy: int
    color: str = ""      # colour key baked into 3DE-style image buffers ("" = float frames, no buffers)


@dataclass
class PlateInfo:
    sequence: Sequence
    info: image_io.ImageInfo


class PlateManager:
    """Shared by every viewer: one cache, one sequence lookup per footage path."""

    def __init__(self, cache_mb: int = 8192, workers: int | None = None, processes: int = 0,
                 buffers: ImageBuffers | None = None):
        """processes > 0 decodes in that many worker processes (what the app
        uses, keeping the UI thread responsive); 0 decodes in threads.
        buffers: 3DE-style image buffers, used once ``color_of`` is set."""
        self.pool = None
        self.buffers = buffers
        # camera -> (colour key, DisplayLUT or None): the transform baked into the buffers
        self.color_of: Callable[[Camera], tuple[str, object]] | None = None
        self._luts: dict[str, object] = {}
        self._fill: ThreadPoolExecutor | None = None
        self._filling: set = set()
        self._gen = 0                  # bumped by clear_buffers: queued fills then do nothing
        self._inflight: dict = {}      # key -> Event: one thread decodes a frame, the others wait for it
        if processes > 0:
            from rexjaw.core.decode_pool import DecodePool

            self.pool = DecodePool(processes)
            self.pool.warm_up()
            workers = workers or processes + 2  # threads only wait on the processes
        self.cache = FrameCache(self._load, cache_mb * 1024 * 1024, workers)
        self._plates: dict[str, PlateInfo] = {}
        self._lock = threading.Lock()
        if buffers is not None:
            buffers.shape_of = self._shape_of

    # --------------------------------------------------------------- buffers

    def buffering(self) -> bool:
        """True when frames go through the 3DE-style image buffers."""
        return self.buffers is not None and self.buffers.settings.enabled and self.color_of is not None

    def _color(self, cam: Camera) -> str:
        if not self.buffering():
            return ""
        key, lut = self.color_of(cam)
        self._luts[key] = lut
        return key

    def _shape_of(self, key: FrameKey) -> tuple[int, int] | None:
        pi = self.plate(key.pattern)
        if pi is None:
            return None
        return pi.info.height // key.proxy, pi.info.width // key.proxy

    # ---------------------------------------------------------------- lookup

    def plate(self, footage: str, refresh: bool = False) -> PlateInfo | None:
        """Sequence and image info for a footage path, or None if nothing is found."""
        if not footage:
            return None
        with self._lock:
            if not refresh and footage in self._plates:
                return self._plates[footage]
        try:
            seq = detect(footage)
            first = seq.path(seq.first)
            info = image_io.probe(first)
        except (OSError, FileNotFoundError, ValueError):
            return None
        pi = PlateInfo(seq, info)
        with self._lock:
            self._plates[footage] = pi
            self._plates[seq.pattern] = pi
        return pi

    def _layer(self, cam: Camera) -> str:
        pi = self.plate(cam.footage) if cam.footage else None
        return image_io.footage_layer(cam, pi.info if pi is not None else None)

    def key(self, cam: Camera, frame: int, proxy: int) -> FrameKey | None:
        pi = self.plate(cam.footage)
        if pi is None:
            return None
        return FrameKey(pi.sequence.pattern, image_io.footage_layer(cam, pi.info), int(frame), int(proxy),
                        self._color(cam))

    # ---------------------------------------------------------------- frames

    def _load(self, key: FrameKey) -> np.ndarray | None:
        pi = self.plate(key.pattern)
        if pi is None or not pi.sequence.has(key.frame):
            return None
        if key.color and self.buffers is not None:
            return self._buffered(key, pi)
        return self._decode(key, pi)

    def _buffered(self, key: FrameKey, pi: PlateInfo) -> np.ndarray | None:
        """A frame from the image buffers; decoded from the plate (once) and
        buffered when it is not there yet."""
        stat = source_stat(pi.sequence.path(key.frame))
        while True:
            img = self.buffers.get(key, stat)
            if img is not None:
                return img
            with self._lock:
                ev = self._inflight.get(key)
                mine = ev is None
                if mine:
                    ev = self._inflight[key] = threading.Event()
            if mine:
                break
            ev.wait()               # another reader is decoding it: take it from the buffers
            if not self.buffers.has(key, stat):
                return self._decode_and_buffer(key, pi, stat, None)
        # buffered by another reader between the look above and taking the job?
        img = self.buffers.get(key, stat)
        if img is not None:
            with self._lock:
                self._inflight.pop(key, None)
            ev.set()
            return img
        return self._decode_and_buffer(key, pi, stat, ev)

    def _decode_and_buffer(self, key, pi, stat, ev) -> np.ndarray | None:
        try:
            raw = self._decode(key, pi)
            if raw is None:
                return None
            return self.buffers.put(key, bake(raw, self._luts.get(key.color)), stat)
        finally:
            if ev is not None:
                with self._lock:
                    self._inflight.pop(key, None)
                ev.set()

    def _decode(self, key: FrameKey, pi: PlateInfo) -> np.ndarray | None:
        path = pi.sequence.path(key.frame)
        if self.pool is not None and "|dw" not in key.layer:     # a data window has its own size
            shape = (pi.info.height // key.proxy, pi.info.width // key.proxy, 4)
            return self.pool.decode(path, key.layer, key.proxy, shape)
        return image_io.read(path, key.layer, key.proxy)

    def frame(self, cam: Camera, frame: int, proxy: int = 1) -> np.ndarray | None:
        """Cached frame or None (and starts loading it)."""
        k = self.key(cam, frame, proxy)
        if k is None:
            return None
        img = self.cache.get(k)
        if img is None and not self.cache.is_missing(k):
            self.cache.request(k)
        return img

    def frame_blocking(self, cam: Camera, frame: int, proxy: int = 1) -> np.ndarray | None:
        k = self.key(cam, frame, proxy)
        return None if k is None else self.cache.get_blocking(k)

    def is_missing(self, cam: Camera, frame: int, proxy: int = 1) -> bool:
        pi = self.plate(cam.footage)
        if pi is None:
            return True
        if not pi.sequence.has(frame):
            return True
        k = self.key(cam, frame, proxy)
        return k is not None and self.cache.is_missing(k)

    def frame_bytes(self, cam: Camera, proxy: int) -> int:
        """Memory one decoded frame takes (half-float RGBA); 0 when there is no plate."""
        pi = self.plate(cam.footage)
        if pi is None:
            return 0
        return max(1, (pi.info.width // proxy) * (pi.info.height // proxy) * 8)

    def capacity(self, cam: Camera, proxy: int) -> int:
        """How many decoded frames of this plate fit in the cache."""
        n = self.frame_bytes(cam, proxy)
        return self.cache.max_bytes // n if n else 0

    def buffer_capacity(self, cam: Camera, proxy: int) -> int:
        """How many frames of this plate the image buffers hold (in memory; in
        SSD mode the buffer file holds them all)."""
        pi = self.plate(cam.footage)
        if pi is None or not self.buffering():
            return 0
        if self.buffers.settings.ssd_mode:
            return 1 << 30
        n = self.buffers.frame_bytes(pi.info.width // proxy, pi.info.height // proxy)
        return self.buffers.max_bytes // n

    def buffer_frames(self, cam: Camera, frames: list[int], proxy: int, max_pending: int = 0) -> None:
        """Get frames into the image buffers in the background (decoded once,
        not kept decoded): what "Load Buffer" does for a whole range."""
        if not self.buffering():
            return
        pi = self.plate(cam.footage)
        if pi is None:
            return
        if self._fill is None:
            n = max(2, self.cache.workers)
            self._fill = ThreadPoolExecutor(max_workers=n, thread_name_prefix="rexjaw-buffer")
        color = self._color(cam)
        layer = image_io.footage_layer(cam, pi.info)      # the same for every frame
        seq = pi.sequence
        # frames found buffered a moment ago are not looked at again for a short
        # while: this runs on every frame change, over the whole range
        now = time.monotonic()
        seen = self.__dict__.setdefault("_ready_seen", {})
        stamp = (seq.pattern, layer, int(proxy), color, self._gen)
        if seen.get("stamp") != stamp or now - seen.get("t", 0.0) > READY_TTL:
            seen.clear()
            seen.update(stamp=stamp, t=now, frames=set())
        ready = seen["frames"]
        with self._lock:
            filling = set(self._filling)
        todo = []
        for f in frames:
            f = int(f)
            if f in ready or not seq.has(f):
                continue
            k = FrameKey(seq.pattern, layer, f, int(proxy), color)
            if k in filling:
                continue
            if self.cache.contains(k) or self.buffers.ready(k, source_stat(seq.path(f))):
                ready.add(f)
                continue
            todo.append(k)
        with self._lock:
            room = len(todo) if not max_pending else max(0, max_pending - len(self._filling))
            todo = todo[:room]
            self._filling.update(todo)
        for k in todo:
            self._fill.submit(self._fill_one, k, self._gen)

    def _fill_one(self, key: FrameKey, gen: int = 0) -> None:
        if gen != self._gen:
            return
        try:
            pi = self.plate(key.pattern)
            if pi is not None and not self.buffers.ready(key, source_stat(pi.sequence.path(key.frame))):
                self._buffered(key, pi)     # from the buffer file when it has it, else decoded once
        except Exception as exc:  # unreadable frame: the decoded tier reports it when shown
            self.cache.errors.setdefault(key, str(exc))
        finally:
            with self._lock:
                self._filling.discard(key)

    def buffers_pending(self) -> int:
        with self._lock:
            return len(self._filling)

    def prefetch(self, cam: Camera, frames: list[int], proxy: int, max_pending: int = 0) -> None:
        pi = self.plate(cam.footage)
        if pi is None:
            return
        pat = pi.sequence.pattern
        color = self._color(cam)
        keys = [FrameKey(pat, self._layer(cam), int(f), int(proxy), color) for f in frames]
        self.cache.prefetch(keys, self.frame_bytes(cam, proxy), max_pending)

    def unreadable(self, cam: Camera, proxy: int) -> int:
        """Frames of this plate that failed to decode."""
        pi = self.plate(cam.footage)
        if pi is None:
            return 0
        pat = pi.sequence.pattern
        layer = self._layer(cam)
        return sum(1 for k in list(self.cache.errors) if isinstance(k, FrameKey)
                   and k.pattern == pat and k.proxy == proxy and k.layer == layer)

    def cached_frames(self, cam: Camera, proxy: int) -> set[int]:
        """Frames ready without decoding the plate: decoded, or in the image buffers."""
        pi = self.plate(cam.footage)
        if pi is None:
            return set()
        pat = pi.sequence.pattern
        color = self._color(cam)
        layer = self._layer(cam)
        out = {k.frame for k in self.cache.keys()
               if isinstance(k, FrameKey) and k.pattern == pat and k.proxy == proxy and k.layer == layer
               and k.color == color}
        if color and self.buffers is not None:
            out |= self.buffers.frames(pat, layer, proxy, color)
        return out

    def forget(self, footage: str) -> None:
        with self._lock:
            pi = self._plates.pop(footage, None)
            if pi:
                self._plates.pop(pi.sequence.pattern, None)
        if pi:
            pat = pi.sequence.pattern
            self.cache.clear(lambda k: isinstance(k, FrameKey) and k.pattern == pat)
            if self.buffers is not None:
                self.buffers.clear(pat)      # frees memory; the buffer file stays for next time

    def clear_buffers(self, delete_files: bool = False) -> None:
        """Clear Imagebuffers: decoded frames and compressed buffers in memory
        (and, if asked, the buffer compression files)."""
        with self._lock:
            self._filling.clear()
            self._gen += 1
        self.cache.clear()
        if self.buffers is not None:
            self.buffers.clear(None, delete_files)

    def shutdown(self) -> None:
        if self._fill is not None:
            self._fill.shutdown(wait=False, cancel_futures=True)
        if self.buffers is not None:
            self.buffers.close()
        self.cache.shutdown()
        if self.pool is not None:
            self.pool.shutdown()
