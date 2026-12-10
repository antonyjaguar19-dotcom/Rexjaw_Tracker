"""Process-pool side of the parameter search. Kept tiny so maths libraries are
limited to one thread per process before NumPy is imported (the pool already
uses every core)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_STATE: dict = {"path": None, "blob": b"", "cancel": None}


def init(cancel_event) -> None:
    from rexjaw.core.orphan import exit_with_parent

    _STATE["cancel"] = cancel_event
    exit_with_parent()


def warm() -> int:
    """Load what a trial needs, so the first trial does not wait for it."""
    import rexjaw.core.adjust.search  # noqa: F401
    import rexjaw.core.solve  # noqa: F401
    import rexjaw.core.solve.pipeline  # noqa: F401

    return os.getpid()


def run(path: str, job: tuple) -> dict:
    import pickle

    from rexjaw.core.adjust.search import run_trial

    if _STATE["path"] != path:
        with open(path, "rb") as f:
            _STATE["blob"], _STATE["path"] = f.read(), path
    project = pickle.loads(_STATE["blob"])   # a fresh copy for every trial
    ev = _STATE.get("cancel")
    return run_trial(project, *job, cancel=(ev.is_set if ev is not None else None))
