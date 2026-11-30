"""Process-pool side of the parameter search. Kept tiny so maths libraries are
limited to one thread per process before NumPy is imported (the pool already
uses every core)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_STATE: dict = {}


def init(project_blob: bytes, cancel_event) -> None:
    _STATE["blob"] = project_blob
    _STATE["cancel"] = cancel_event


def run(job: tuple) -> dict:
    import pickle

    from rexjaw.core.adjust.search import run_trial

    project = pickle.loads(_STATE["blob"])   # a fresh copy for every trial
    ev = _STATE.get("cancel")
    return run_trial(project, *job, cancel=(ev.is_set if ev is not None else None))
