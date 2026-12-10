"""Worker processes kept alive between parameter adjustments.

Starting one Python process per core takes seconds, often longer than the
search itself. A finished run hands its pool back; the next run takes it over
at once. An unused pool closes after IDLE_SECONDS so it does not hold memory.
"""
from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import Future, ProcessPoolExecutor

IDLE_SECONDS = 180.0
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

_lock = threading.Lock()
_idle: "WarmPool | None" = None
_timer: threading.Timer | None = None
_env_lock = threading.Lock()


class WarmPool:
    def __init__(self, workers: int):
        import multiprocessing as mp

        from rexjaw.core.adjust import _worker

        ctx = mp.get_context("spawn")
        self.workers = int(workers)
        self.event = ctx.Event()
        self.solver = os.environ.get("REXJAW_SOLVER_MODULE")
        self._worker = _worker
        self.executor = ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=_worker.init,
                                            initargs=(self.event,))

    def _submit(self, fn, *args) -> Future:
        # New processes inherit the environment: one maths thread each, set
        # before they import NumPy (the parent module may import it first).
        with _env_lock:
            old = {v: os.environ.get(v) for v in THREAD_VARS}
            os.environ.update({v: "1" for v in THREAD_VARS})
            try:
                return self.executor.submit(fn, *args)
            finally:
                for v, x in old.items():
                    if x is None:
                        os.environ.pop(v, None)
                    else:
                        os.environ[v] = x

    def submit(self, path: str, job: tuple) -> Future:
        return self._submit(self._worker.run, path, job)

    def warm(self) -> None:
        for _ in range(self.workers):
            self._submit(self._worker.warm)

    def shutdown(self, wait: bool = False) -> None:
        self.event.set()
        self.executor.shutdown(wait=wait, cancel_futures=True)


def _stop_timer() -> None:
    global _timer
    if _timer is not None:
        _timer.cancel()
        _timer = None


def _start_timer() -> None:
    global _timer
    _stop_timer()
    _timer = threading.Timer(IDLE_SECONDS, close_idle)
    _timer.daemon = True
    _timer.start()


def acquire(workers: int, exact: bool = False) -> WarmPool:
    """The idle pool if it is big enough (`exact`: if it has that many workers), else a new one."""
    global _idle
    with _lock:
        p, _idle = _idle, None
        _stop_timer()
    if p is not None and (p.workers == workers if exact else p.workers >= workers) and p.solver == os.environ.get("REXJAW_SOLVER_MODULE"):
        return p
    if p is not None:
        p.shutdown()
    return WarmPool(workers)


def release(p: WarmPool, discard: bool = False) -> None:
    global _idle
    if discard:
        p.shutdown()
        return
    with _lock:
        old, _idle = _idle, p
        _start_timer()
    if old is not None:
        old.shutdown()


def prewarm(workers: int = 0) -> None:
    """Start the workers ahead of a run (the Parameter Adjustment window opens)."""
    with _lock:
        if _idle is not None:
            _start_timer()
            return
    p = WarmPool(workers or os.cpu_count() or 1)
    p.warm()
    release(p)


def close_idle() -> None:
    global _idle
    with _lock:
        p, _idle = _idle, None
        _stop_timer()
    if p is not None:
        p.shutdown()


atexit.register(close_idle)
