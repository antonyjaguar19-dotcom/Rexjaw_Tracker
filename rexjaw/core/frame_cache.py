"""In-memory frame cache with a byte budget and background read-ahead."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Hashable

import numpy as np

Loader = Callable[[Hashable], "np.ndarray | None"]


class FrameCache:
    """LRU cache of decoded frames keyed by any hashable key.

    `loader(key)` decodes a frame (in a worker thread) and returns an array, or
    None when the frame does not exist. Missing frames are remembered too, so a
    gap in a sequence is not re-read on every pass.
    """

    MISSING = object()

    def __init__(self, loader: Loader, max_bytes: int, workers: int | None = None):
        self.loader = loader
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._items: "OrderedDict[Hashable, object]" = OrderedDict()
        self._sizes: dict[Hashable, int] = {}
        self._bytes = 0
        self._pending: dict[Hashable, Future] = {}
        n = self.workers = workers or max(2, (os.cpu_count() or 4) - 1)
        self._pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="rexjaw-read")
        self.errors: dict[Hashable, str] = {}

    # ------------------------------------------------------------------ access

    def get(self, key: Hashable) -> "np.ndarray | None":
        """Cached frame, or None if it is not cached (or known missing)."""
        with self._lock:
            v = self._items.get(key)
            if v is None:
                return None
            self._items.move_to_end(key)
            return None if v is self.MISSING else v  # type: ignore[return-value]

    def is_missing(self, key: Hashable) -> bool:
        with self._lock:
            return self._items.get(key) is self.MISSING

    def contains(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._items

    def request(self, key: Hashable) -> Future:
        """Start loading `key` unless it is cached or already loading."""
        with self._lock:
            if key in self._items:
                f: Future = Future()
                v = self._items[key]
                f.set_result(None if v is self.MISSING else v)
                return f
            f = self._pending.get(key)
            if f is not None and not f.done():
                return f
            # a cancelled load is never handed out again (QA B1, second form:
            # a done-callback that re-requested the frame got the same
            # cancelled future back and recursed until the stack overflowed).
            # A finished one is not handed out either (third form, QA B1c): its
            # result is in _items unless it was evicted since, so load again.
            f = self._pool.submit(self._load, key)
            self._pending[key] = f
            return f

    def get_blocking(self, key: Hashable, timeout: float | None = None) -> "np.ndarray | None":
        return self.request(key).result(timeout)

    def prefetch(self, keys: list[Hashable], frame_bytes: int = 0, max_pending: int = 0) -> None:
        """Load keys, most wanted first, as far as the whole budget reaches.

        Wanted frames that are cached already become the most recently used, so
        making room evicts frames outside the list first. `frame_bytes` is the
        size of one frame (0 = the average of the cached ones); `max_pending`
        caps the loads queued at once, so a jump on the timeline never waits
        behind a long queue (0 = no cap)."""
        wanted = keys[: max(1, self.max_bytes // (frame_bytes or self._estimate()))]
        with self._lock:
            for k in reversed(wanted):
                if k in self._items:
                    self._items.move_to_end(k)
            todo = [k for k in wanted if k not in self._items and k not in self._pending]
            active = len(self._pending)
        if max_pending:
            todo = todo[: max(0, max_pending - active)]
        for k in todo:
            self.request(k)

    def cancel_pending(self, keep: set[Hashable] | None = None) -> None:
        """Drop queued (not yet started) loads, e.g. after a jump on the timeline."""
        keep = keep or set()
        # Future.cancel() runs done-callbacks synchronously, and those callbacks
        # (the main window's frame-ready hook) read the cache, which takes this
        # lock. Collect under the lock, cancel after releasing it (QA B1).
        # Take the futures out of _pending BEFORE cancelling them, so a callback
        # that re-requests the frame starts a fresh load instead of receiving
        # the future being cancelled. Futures already running cannot be
        # cancelled; they go back into _pending unless something replaced them.
        with self._lock:
            candidates = [(k, self._pending.pop(k)) for k in list(self._pending) if k not in keep]
        for k, f in candidates:
            # A load that finished between the pop and here cannot be cancelled
            # either, but it must not go back: nothing would ever remove it
            # again (QA B1c). Only loads still running are put back.
            if not f.cancel() and not f.done():
                with self._lock:
                    self._pending.setdefault(k, f)

    # -------------------------------------------------------------- internals

    def _estimate(self) -> int:
        with self._lock:
            if not self._sizes:
                return 1
            return max(1, self._bytes // len(self._sizes))

    def _load(self, key: Hashable):
        try:
            arr = self.loader(key)
            self.errors.pop(key, None)
        except Exception as exc:  # unreadable file: remember as missing
            self.errors[key] = str(exc)
            arr = None
        with self._lock:
            self._pending.pop(key, None)
            value = self.MISSING if arr is None else arr
            size = 0 if arr is None else int(arr.nbytes)
            if key in self._items:
                self._bytes -= self._sizes.pop(key, 0)
            self._items[key] = value
            self._sizes[key] = size
            self._bytes += size
            self._evict()
        return arr

    def _evict(self) -> None:
        while self._bytes > self.max_bytes and len(self._items) > 1:
            k, _ = self._items.popitem(last=False)
            self._bytes -= self._sizes.pop(k, 0)

    # ------------------------------------------------------------------ admin

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes

    def set_limit(self, max_bytes: int) -> None:
        with self._lock:
            self.max_bytes = int(max_bytes)
            self._evict()

    def clear(self, match: Callable[[Hashable], bool] | None = None) -> None:
        with self._lock:
            for k in [k for k in self._items if match is None or match(k)]:
                del self._items[k]
                self._bytes -= self._sizes.pop(k, 0)
            for k in [k for k in self.errors if match is None or match(k)]:
                del self.errors[k]
        self.cancel_pending()

    def keys(self) -> list[Hashable]:
        with self._lock:
            return [k for k, v in self._items.items() if v is not self.MISSING]

    def shutdown(self) -> None:
        self.cancel_pending()
        self._pool.shutdown(wait=False, cancel_futures=True)
