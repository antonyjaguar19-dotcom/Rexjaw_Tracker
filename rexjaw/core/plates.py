"""Plates: turn a camera's footage settings into decoded, cached frames."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from rexjaw.core import image_io
from rexjaw.core.footage import Sequence, detect
from rexjaw.core.frame_cache import FrameCache
from rexjaw.core.scene import Camera

PROXY_LEVELS = (1, 2, 4)


@dataclass(frozen=True)
class FrameKey:
    pattern: str
    layer: str
    frame: int
    proxy: int


@dataclass
class PlateInfo:
    sequence: Sequence
    info: image_io.ImageInfo


class PlateManager:
    """Shared by every viewer: one cache, one sequence lookup per footage path."""

    def __init__(self, cache_mb: int = 8192, workers: int | None = None, processes: int = 0):
        """processes > 0 decodes in that many worker processes (what the app
        uses, keeping the UI thread responsive); 0 decodes in threads."""
        self.pool = None
        if processes > 0:
            from rexjaw.core.decode_pool import DecodePool

            self.pool = DecodePool(processes)
            self.pool.warm_up()
            workers = workers or processes + 2  # threads only wait on the processes
        self.cache = FrameCache(self._load, cache_mb * 1024 * 1024, workers)
        self._plates: dict[str, PlateInfo] = {}
        self._lock = threading.Lock()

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

    def key(self, cam: Camera, frame: int, proxy: int) -> FrameKey | None:
        pi = self.plate(cam.footage)
        if pi is None:
            return None
        return FrameKey(pi.sequence.pattern, cam.layer, int(frame), int(proxy))

    # ---------------------------------------------------------------- frames

    def _load(self, key: FrameKey) -> np.ndarray | None:
        pi = self.plate(key.pattern)
        if pi is None or not pi.sequence.has(key.frame):
            return None
        path = pi.sequence.path(key.frame)
        if self.pool is not None:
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

    def prefetch(self, cam: Camera, frames: list[int], proxy: int) -> None:
        keys = [k for k in (self.key(cam, f, proxy) for f in frames) if k is not None]
        self.cache.prefetch(keys)

    def cached_frames(self, cam: Camera, proxy: int) -> set[int]:
        pi = self.plate(cam.footage)
        if pi is None:
            return set()
        pat = pi.sequence.pattern
        return {k.frame for k in self.cache.keys()
                if isinstance(k, FrameKey) and k.pattern == pat and k.proxy == proxy and k.layer == cam.layer}

    def forget(self, footage: str) -> None:
        with self._lock:
            pi = self._plates.pop(footage, None)
            if pi:
                self._plates.pop(pi.sequence.pattern, None)
        if pi:
            pat = pi.sequence.pattern
            self.cache.clear(lambda k: isinstance(k, FrameKey) and k.pattern == pat)

    def shutdown(self) -> None:
        self.cache.shutdown()
        if self.pool is not None:
            self.pool.shutdown()
