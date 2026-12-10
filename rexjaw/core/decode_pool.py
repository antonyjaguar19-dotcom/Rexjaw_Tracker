"""Decode frames in worker processes so the UI thread never waits on Python's GIL.

The parent allocates a shared-memory block for each frame and keeps it open
while a worker writes into it (on Windows a block vanishes when its last handle
closes). The frame is then copied out and the block released.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory

import numpy as np


def _init_worker() -> None:
    from rexjaw.core.orphan import exit_with_parent

    exit_with_parent()
    try:
        import OpenImageIO as oiio

        oiio.attribute("threads", 1)       # parallelism comes from the processes
        oiio.attribute("exr_threads", 1)
    except Exception:
        pass


def _decode_into(path: str, layer: str, proxy: int, shm_name: str, shape: tuple) -> object:
    """Worker: decode into the named block. Returns None, or the array if the
    frame's size differs from what the parent expected."""
    from rexjaw.core import image_io

    img = image_io.read(path, layer, proxy)
    if tuple(img.shape) != tuple(shape):
        return img
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        np.ndarray(shape, np.float16, buffer=shm.buf)[...] = img
    finally:
        shm.close()
    return None


def _noop() -> int:
    return os.getpid()


def default_process_count() -> int:
    """Every logical core but four (UI, GPU upload, OS). Measured on a 12-core /
    24-thread CPU: 20 processes decode 4K EXR 1.8x faster than 11 with no UI lag."""
    logical = os.cpu_count() or 4
    return max(2, logical - 4)


class DecodePool:
    def __init__(self, processes: int | None = None):
        self.processes = processes or default_process_count()
        ctx = mp.get_context("spawn")
        self._pool = ProcessPoolExecutor(max_workers=self.processes, mp_context=ctx,
                                         initializer=_init_worker)

    def warm_up(self) -> None:
        """Start the worker processes now rather than on the first frame."""
        for _ in range(self.processes):
            self._pool.submit(_noop)

    def decode(self, path: str, layer: str, proxy: int, shape: tuple) -> np.ndarray:
        """Blocking decode in a worker process (call from a background thread)."""
        nbytes = int(np.prod(shape)) * 2
        shm = shared_memory.SharedMemory(create=True, size=max(1, nbytes))
        try:
            other = self._pool.submit(_decode_into, path, layer, proxy, shm.name, tuple(shape)).result()
            if other is not None:
                return other
            return np.ndarray(shape, np.float16, buffer=shm.buf).copy()
        finally:
            shm.close()
            shm.unlink()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
