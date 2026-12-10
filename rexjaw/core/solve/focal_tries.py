"""The focal search's tries, run at the same time in worker processes.

Each worker builds the same problem from the project and solves it from another
start focal, so the answers are those of the one-after-another search.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

log = logging.getLogger("rexjaw.solve")

MIN_OBS = 4000             # below this the tries are faster than starting workers


def _init() -> None:
    from rexjaw.core.orphan import exit_with_parent

    exit_with_parent()


def _try(blob: bytes, k: float, stage: int):
    import numpy as np

    from rexjaw.core.solve import pipeline as PL
    from rexjaw.core.solve.build import build_problem

    project, opts = pickle.loads(blob)
    b = build_problem(project, opts)
    b.start_stage = stage
    p, st = b.problem, b.state
    CH0 = st.CH.copy()
    try:
        st2, g = PL.solve_from_focal(b, CH0, k, opts, None, lambda *_a: None)
    except Exception:
        return None
    if g is None:
        return None
    err, kept, frames = PL._avg_err(p, st2), PL._keep(p), int(np.sum(g.reg))
    g.p = g.cancel = None
    return pickle.dumps((err, frames, st2, g, kept))


def usable(p) -> bool:
    return p.n_obs >= MIN_OBS and (os.cpu_count() or 1) >= 4 and mp.parent_process() is None


def run(project, opts, problem, factors, stage, cancel, prog):
    """[(error, state, grower, kept)] or None when the tries have to run in this process."""
    from rexjaw.core.solve.bundle import SolveCancelled

    try:
        blob = pickle.dumps((project, opts))
    except Exception:
        log.info("Focal search: the project cannot be sent to worker processes")
        return None
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    threads = str(max(1, (os.cpu_count() or 4) // (2 * len(factors))))
    os.environ.update({k: threads for k in old})
    pool = ProcessPoolExecutor(len(factors), mp_context=mp.get_context("spawn"), initializer=_init)
    try:
        jobs = [pool.submit(_try, blob, k, stage) for k in factors]
        while not all(j.done() for j in jobs):
            if cancel is not None and cancel():
                raise SolveCancelled()
            prog(sum(j.done() for j in jobs) / len(jobs), "Focal search")
            time.sleep(0.05)
        out = []
        for data in (j.result() for j in jobs):
            if data is not None:
                err, _n, st, g, kept = pickle.loads(data)
                g.p, g.cancel = problem, cancel
                out.append((err, st, g, kept))
        return out
    except SolveCancelled:
        raise
    except Exception as exc:
        log.warning("Focal search in worker processes failed (%s); running it here", exc)
        return None
    finally:
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for q in procs:
            q.terminate()
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
