"""Parameter adjustment: search camera / lens values for the lowest solve error.

Every trial sets the parameter values on a copy of the project, runs a full
solve (``rexjaw.core.solve.solve`` with ``refine`` on by default) and records
``report.average_px``. Trials run in a process pool on all CPU cores, can be
cancelled at any time and never touch the caller's project.

Modes
-----
``brute``    every combination of each parameter's ``steps`` values between
             min and max. As in 3DE no grid is too big to start: the
             combinations are made as they are needed, a big grid runs its
             coarse values first, so a run that is stopped has covered the
             whole range, and the best trial so far is kept.
``adaptive`` the same grid first (keep it coarse), then ``rounds`` grids of
             FINE_STEPS values per parameter centred on the best value, each
             spanning +- one step of the previous grid. Adaptive parameters
             never make the run too big to start (3DE: "efficiently searched
             for a minimum using a low number of samples"): when their grid
             would pass JOINT_GRID_MAX solves (5 of them at 20 steps are 3.2
             million), it is thinned to at least 3 values each, only to find
             the right basin, and a Nelder-Mead search over the adaptive
             parameters takes over from its best trial instead of the fine
             grids.
``straight`` one solve from the start values with the solver itself solving
             the ticked parameters (focal, distortion, lens centre, rolling
             shutter; a filmback cannot be solved and stays at its start).

After brute / adaptive, ``polish`` runs a shrinking stencil search around the
best trial (spacing halved every iteration), so the answer is not limited to
the grid spacing.

Applying a trial = ``commands(project, trial)``: the parameter values plus that
trial's solve commands, for one ``session.batch`` (one undo step).
"""
from __future__ import annotations

import itertools
import math
import os
import pickle
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rexjaw.core.adjust import params as P
from rexjaw.core.adjust import pool
from rexjaw.core.commands import Command, Macro

MODES = ("brute", "adaptive", "straight")
FINE_STEPS = 5          # adaptive: values per parameter in each fine round
MODE_LABELS = {"brute": "Brute force (grid)", "adaptive": "Adaptive (coarse, then fine)",
               "straight": "Straight solve from start values"}
COARSE_FIRST = 1000     # a brute force grid bigger than this runs its coarse values first
KEEP_TRIALS = 20000     # results kept of a very long run (the worst are dropped)
JOINT_GRID_MAX = 600    # adaptive: solves a round may take before its parameters get fewer values


def adaptive_steps(settings: "AdjustSettings") -> tuple[dict[str, int], int]:
    """(values per adaptive parameter in the first grid, values per adaptive
    parameter in the fine rounds), so a round stays near JOINT_GRID_MAX solves."""
    act = settings.active()
    adapt = [p for p in act if (p.method or settings.mode) == "adaptive" and p.maximum > p.minimum]
    if not adapt:
        return {}, FINE_STEPS
    n_brute = math.prod(max(1, int(p.steps)) for p in act
                        if (p.method or settings.mode) != "adaptive" and p.maximum > p.minimum)
    share = max(1.0, JOINT_GRID_MAX / n_brute)
    kmax = max(3, int(math.floor(share ** (1.0 / len(adapt)) + 1e-9)))
    first = {p.key: max(1, min(int(p.steps), kmax)) for p in adapt}
    fine = max(3, min(FINE_STEPS, int(math.floor(JOINT_GRID_MAX ** (1.0 / len(adapt)) + 1e-9))))
    return first, fine


SIMPLEX_EVALS = 60     # Nelder-Mead budget per adaptive parameter


def thinned(settings: "AdjustSettings") -> bool:
    """True when the adaptive parameters got fewer grid values than their Steps."""
    first, _fine = adaptive_steps(settings)
    return any(first[p.key] < int(p.steps) for p in settings.active() if p.key in first)


def plan(settings: "AdjustSettings") -> int:
    """Trials of a brute / adaptive run before the polish (at most, for the search)."""
    act = settings.active()
    if not act:
        return 0
    first, fine = adaptive_steps(settings)
    k = [first.get(p.key, max(1, int(p.steps)) if p.maximum > p.minimum else 1) for p in act]
    n = math.prod(int(x) for x in k)            # Python integers: 20 steps of 15 parameters pass 64 bits
    n_adapt = sum(1 for p in act if (p.method or settings.mode) == "adaptive")
    if n_adapt and thinned(settings):
        return n + SIMPLEX_EVALS * len(first)
    return n + (fine ** max(1, n_adapt)) * max(0, settings.rounds) if n_adapt else n


def coarse_levels(n: int) -> list[list[int]]:
    """Indices 0..n-1 in growing sets: the ends and the middle first, then the
    values halfway between, down to every value."""
    have = sorted({0, (n - 1) // 2, n - 1})
    out = [have]
    while len(have) < n:
        have = sorted(set(have) | {(a + b) // 2 for a, b in zip(have, have[1:])})
        out.append(have)
    return out


def grid_sets(keys: list[str], grids: list[np.ndarray]):
    """Every combination of the grids' values, one dict at a time (a grid may
    have millions). Big grids come coarse first, see coarse_levels."""
    grids = [[float(x) for x in g] for g in grids]
    if math.prod(len(g) for g in grids) <= COARSE_FIRST:
        for combo in itertools.product(*grids):
            yield dict(zip(keys, combo))
        return
    levels = [coarse_levels(len(g)) for g in grids]
    for lv in range(max(len(x) for x in levels)):
        now = [x[min(lv, len(x) - 1)] for x in levels]
        before = [set(x[min(lv - 1, len(x) - 1)]) for x in levels] if lv else None
        for idx in itertools.product(*now):
            if before is not None and all(i in b for i, b in zip(idx, before)):
                continue                                  # done at a coarser level
            yield {k: g[i] for k, g, i in zip(keys, grids, idx)}


@dataclass
class ParamRange:
    key: str
    start: float
    minimum: float
    maximum: float
    steps: int = 11
    enabled: bool = True
    method: str = ""  # "" inherits AdjustSettings.mode; else "brute" | "adaptive"

    def grid(self) -> np.ndarray:
        if self.steps <= 1 or self.maximum <= self.minimum:
            return np.array([float(self.start)])
        return np.linspace(self.minimum, self.maximum, int(self.steps))


@dataclass
class AdjustSettings:
    params: list[ParamRange]
    mode: str = "brute"
    rounds: int = 2                   # adaptive: fine grids after the first
    polish: bool = True
    polish_iterations: int = 12      # local-search iterations after the grid (stops early)
    workers: int = 0                  # 0 = all cores, 1 = in this process
    refine: bool = True               # each trial refines the current solve
    solve: dict = field(default_factory=dict)   # other SolveOptions fields (cameras, frame_range, ...)
    keep_commands_mb: float = 256.0   # beyond this, the worst trials' commands are re-solved on demand
    network_calc: bool = False        # run trials on configured network calculation node when available
    score_groups: list = field(default_factory=list)   # Advanced Options: point groups the deviation is from (all if empty)

    def active(self) -> list[ParamRange]:
        return [p for p in self.params if p.enabled]


@dataclass
class Trial:
    index: int
    values: dict[str, float]
    stage: str = "grid"
    error: float = math.inf
    ok: bool = False
    message: str = ""
    seconds: float = 0.0
    solved_values: dict[str, float] = field(default_factory=dict)  # after the solve (straight mode)
    commands_blob: bytes | None = None
    start_blob: bytes | None = None   # solve this trial started from (None = the project as it was)

    @property
    def shown_values(self) -> dict[str, float]:
        return self.solved_values or self.values


@dataclass
class AdjustResult:
    settings: AdjustSettings
    trials: list[Trial] = field(default_factory=list)
    cancelled: bool = False
    seconds: float = 0.0
    messages: list[str] = field(default_factory=list)
    tried: int = 0                    # trials run (a very long run keeps only its KEEP_TRIALS best)

    @property
    def keys(self) -> list[str]:
        return [p.key for p in self.settings.active()]

    @property
    def best(self) -> Trial | None:
        ok = [t for t in self.trials if t.ok]
        # ties go to the lowest trial index, so the result never depends on completion order
        return min(ok, key=lambda t: (t.error, t.index)) if ok else None

    def ranked(self) -> list[Trial]:
        return sorted(self.trials, key=lambda t: (not t.ok, t.error, t.index))

    def uncertainty(self, key: str, tolerance: float = 0.05) -> tuple[float, float]:
        """Range of a parameter's values over the trials within `tolerance`
        (5 %) of the best error."""
        b = self.best
        if b is None:
            return (math.nan, math.nan)
        lim = b.error * (1.0 + tolerance) + 1e-12
        v = [t.shown_values[key] for t in self.trials if t.ok and t.error <= lim and key in t.shown_values]
        return (min(v), max(v))

    def series(self, key: str, grid_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(values, lowest error at each value) of one parameter, sorted by
        value; `grid_only` leaves out the local refinement trials."""
        best: dict[float, float] = {}
        for t in self.trials:
            if t.ok and key in t.shown_values and not (grid_only and t.stage == "refined"):
                v = round(float(t.shown_values[key]), 9)
                best[v] = min(best.get(v, math.inf), t.error)
        xs = np.array(sorted(best))
        return xs, np.array([best[x] for x in xs])

    def commands(self, project, trial: Trial) -> list[Command]:
        """Parameter values + the trial's solve commands, for one undo step."""
        cmds = P.value_commands(project, trial.values)
        if trial.commands_blob is None:  # dropped to save memory: solve it again
            again = run_trial(_copy(project), trial.index, trial.values, trial.stage,
                              _trial_options(self.settings, trial.stage), True, trial.start_blob)
            if not again["ok"]:
                raise RuntimeError(f"re-solving trial {trial.index} failed: {again['message']}")
            trial.commands_blob = again["commands"]
        return cmds + pickle.loads(trial.commands_blob)


def keep_best(trials: list[Trial], keep: int = KEEP_TRIALS) -> list[Trial]:
    """The list itself, or once it holds twice `keep` trials the best `keep` of them."""
    if len(trials) < 2 * keep:
        return trials
    best = sorted(trials, key=lambda t: (not t.ok, t.error, t.index))[:keep]
    return sorted(best, key=lambda t: t.index)


def _copy(project):
    return pickle.loads(pickle.dumps(project, protocol=pickle.HIGHEST_PROTOCOL))


# --------------------------------------------------------------------- trial

def _adjusted_flags(settings: AdjustSettings) -> dict[str, Any]:
    keys = [p.key for p in settings.active()]
    fields = [P.split_key(k)[1] for k in keys]
    return {
        "focal": any(f == "focal_mm" for f in fields),
        "dist": [f[5:] for f in fields if f.startswith("dist:")],
        "center": any(f in ("center_x", "center_y") for f in fields),
        "rs": any(f == "rs_readout" for f in fields),
    }


def _trial_options(settings: AdjustSettings, stage: str) -> dict[str, Any]:
    """SolveOptions keyword arguments of one trial."""
    o = dict(settings.solve)
    o["refine"] = bool(settings.refine)
    a = _adjusted_flags(settings)
    dist = list(o.get("solve_distortion", []))
    if stage == "straight":
        o["solve_focal"] = o.get("solve_focal", False) or a["focal"]
        o["solve_distortion"] = list(dict.fromkeys(dist + a["dist"]))
        o["solve_lens_center"] = o.get("solve_lens_center", False) or a["center"]
        o["solve_rolling_shutter"] = o.get("solve_rolling_shutter", False) or a["rs"]
    else:  # a searched value must stay where the search put it
        if a["focal"]:
            o["solve_focal"] = False
            o["animated_focal"] = False
        o["solve_distortion"] = [d for d in dist if d not in a["dist"]]
        if a["center"]:
            o["solve_lens_center"] = False
        if a["rs"]:
            o["solve_rolling_shutter"] = False
    if settings.network_calc:
        o["_network_calc"] = True
    if settings.score_groups:
        o["_score_groups"] = list(settings.score_groups)
    return o


def group_deviation(project, group_ids, camera_ids=None, default: float = math.inf) -> float:
    """3DE's Advanced Options: the deviation of the chosen point groups (and
    cameras) alone, from the points' solved errors."""
    keep_g = set(group_ids)
    keep_c = set(camera_ids) if camera_ids else None
    vals = []
    for g in project.groups:
        if g.id not in keep_g:
            continue
        for pt in g.points:
            for cid, c in pt.errors.items():
                if keep_c is not None and cid not in keep_c:
                    continue
                v = np.asarray(getattr(c, "values", ()), float)
                vals.append(v[np.isfinite(v)])
    allv = np.concatenate(vals) if vals else np.zeros(0)
    return float(allv.mean()) if len(allv) else default


def run_trial(project, index: int, values: dict[str, float], stage: str, options: dict[str, Any],
              keep_commands: bool = True, start: bytes | None = None,
              cancel: Callable[[], bool] | None = None) -> dict:
    """One trial on `project` (a throw-away copy): set values, solve, measure.
    `start`: another trial's solve to start from instead of the project's own."""
    from rexjaw.core.adjust.backend import load_solver, make_options

    t0 = time.perf_counter()
    out = {"index": index, "values": dict(values), "stage": stage, "error": math.inf, "ok": False,
           "message": "", "seconds": 0.0, "solved": {}, "commands": None}
    try:
        mod = load_solver()
        if start is not None:
            Macro("start", pickle.loads(start)).do(project)
        P.apply_values(project, values)
        opts_clean = dict(options)
        use_net = bool(opts_clean.pop("_network_calc", False))
        score_groups = opts_clean.pop("_score_groups", None)
        solve_opts = make_options(mod, **opts_clean)
        res = None
        if use_net:
            from rexjaw.core.netcalc import CLIENT, solve as net_solve
            if CLIENT.get("enabled") and CLIENT.get("mode") == "send" and CLIENT.get("host"):
                res = net_solve(project, solve_opts, cancel=cancel)
        if res is None:
            res = mod.solve(project, solve_opts, cancel=cancel)
        err = float(res.report.average_px)
        cmds = res.commands()
        if keep_commands:
            out["commands"] = pickle.dumps(cmds, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            Macro("trial", cmds).do(project)
            out["solved"] = {k: P.get_value(project, k) for k in values}
            if score_groups:
                err = group_deviation(project, score_groups, opts_clean.get("cameras"), err)
        except Exception:
            out["solved"] = dict(values)
        out["error"] = err if math.isfinite(err) else math.inf
        out["ok"] = math.isfinite(err)
        if not out["ok"]:
            out["message"] = "; ".join(res.report.messages) or "no error measured"
    except Exception as exc:
        out["message"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = time.perf_counter() - t0
    return out


# -------------------------------------------------------------------- search

class _Runner:
    def __init__(self, project, settings: AdjustSettings, progress, cancel):
        self.settings = settings
        self.progress = progress
        self.cancel = cancel or (lambda: False)
        self.result = AdjustResult(settings)
        self.blob = pickle.dumps(project, protocol=pickle.HIGHEST_PROTOCOL)
        self.project = project
        self.total = 0
        self.kept_bytes = 0
        self.pool: pool.WarmPool | None = None
        self.event = None
        self.blob_path = ""
        self.broken = False
        self.next_index = 0
        self.best: Trial | None = None      # as result.best, without looking through every trial

    # ---------------------------------------------------------------- pool
    def _workers(self, n_jobs: int) -> int:
        w = self.settings.workers or (os.cpu_count() or 1)
        return max(1, min(int(w), max(1, n_jobs)))

    def _start_pool(self, n_jobs: int) -> None:
        if self._workers(n_jobs) <= 1 or self.pool is not None:
            return
        self.pool = pool.acquire(self._workers(n_jobs), bool(self.settings.workers))
        self.event = self.pool.event
        fd, self.blob_path = tempfile.mkstemp(suffix=".rjadjust")
        with os.fdopen(fd, "wb") as f:
            f.write(self.blob)

    def close(self) -> None:
        if self.pool is not None:
            # a cancelled run may still have trials on their way out: never reuse it
            pool.release(self.pool, discard=self.result.cancelled or self.broken)
            self.pool = None
            try:
                os.unlink(self.blob_path)
            except OSError:
                pass   # a worker still reads it; the system's temp folder cleans up

    # ---------------------------------------------------------------- jobs
    def run_jobs(self, value_sets, stage: str, near: Trial | None = None, count: int | None = None) -> list[Trial]:
        """Run trials of `value_sets` (a list, or a generator of `count` sets: a
        brute force grid can have millions, so they are taken as workers come
        free). `near`: a finished trial close to these values; its solve is a
        better start than the project's own, so the solver needs far fewer steps.
        Returns the trials of a list; a generator's are only in the result."""
        listed = count is None
        if listed:
            value_sets = list(value_sets)
            count = len(value_sets)
        if self.result.cancelled or not count:
            return []
        opts = _trial_options(self.settings, stage)
        start = near.commands_blob if near is not None and self.settings.refine else None
        self.total = max(self.total, self.next_index + count)
        self._start_pool(count)
        done: list[Trial] = []

        def jobs():
            for v in value_sets:
                self.next_index += 1
                yield self.next_index - 1, v, stage, opts, True, start

        def record(d) -> None:
            t = self._record(d, start)
            if listed:
                done.append(t)

        if self.pool is None:
            for job in jobs():
                if self.cancel():
                    self.result.cancelled = True
                    break
                record(run_trial(_copy(self.project), *job, cancel=self.cancel))
            return done
        queue = jobs()
        ahead = 4 * self.pool.workers
        pending = {self.pool.submit(self.blob_path, j) for j in itertools.islice(queue, ahead)}
        while pending:
            finished, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for f in finished:
                try:
                    record(f.result())
                except Exception as exc:  # a crashed worker process
                    self.broken = True
                    if len(self.result.messages) < 5:
                        self.result.messages.append(f"trial lost: {exc}")
            if self.cancel():
                self.result.cancelled = True
                self.event.set()
                for f in pending:
                    f.cancel()
                break
            try:
                pending |= {self.pool.submit(self.blob_path, j)
                            for j in itertools.islice(queue, ahead - len(pending))}
            except Exception as exc:          # the pool itself is gone: no point in asking again
                self.broken = True
                self.result.messages.append(f"workers lost: {exc}")
                break
        # Trials arrive in process completion order; keep the record (and so
        # everything computed from it) in trial-index order.
        self.result.trials.sort(key=lambda t: t.index)
        return sorted(done, key=lambda t: t.index)

    def _record(self, d: dict, start: bytes | None = None) -> Trial:
        t = Trial(d["index"], d["values"], d["stage"], d["error"], d["ok"], d["message"], d["seconds"],
                  d["solved"], d["commands"], start)
        if t.stage != "straight":
            t.solved_values = {}
        self.result.trials.append(t)
        self.result.tried += 1
        if t.ok and (self.best is None or (t.error, t.index) < (self.best.error, self.best.index)):
            self.best = t
        self.result.trials = keep_best(self.result.trials)
        if t.commands_blob is not None:
            self.kept_bytes += len(t.commands_blob)
            self._trim()
        if self.progress is not None:
            self.progress(self.result.tried, self.total, t, self.best)
        return t

    def _trim(self) -> None:
        budget = self.settings.keep_commands_mb * 1e6
        if self.kept_bytes <= budget:
            return
        best = self.best
        for t in sorted(self.result.trials, key=lambda t: -t.error if t.ok else -math.inf):
            if self.kept_bytes <= budget * 0.8:
                break
            if t is best or t.commands_blob is None:
                continue
            self.kept_bytes -= len(t.commands_blob)
            t.commands_blob = None

    # -------------------------------------------------------------- stages
    def run(self) -> AdjustResult:
        t0 = time.perf_counter()
        s = self.settings
        act = s.active()
        try:
            if s.mode not in MODES:
                raise ValueError(f"mode must be one of {MODES}")
            if not act:
                raise ValueError("tick at least one parameter")
            if s.mode == "straight":
                if any(P.split_key(p.key)[1].startswith("filmback") for p in act):
                    self.result.messages.append("a filmback cannot be solved; it stays at its start value")
                self.run_jobs([{p.key: p.start for p in act}], "straight")
            else:
                methods = [p.method or s.mode for p in act]
                is_adapt = [m == "adaptive" for m in methods]
                n_adapt = sum(is_adapt)
                first, fine_steps = adaptive_steps(s)
                ranges = [(p.minimum, p.maximum, first.get(p.key, max(1, int(p.steps)))) for p in act]
                rounds = 1 + (max(0, s.rounds) if n_adapt > 0 else 0)
                simplex = n_adapt > 0 and thinned(s)
                if simplex:
                    rounds = 1                      # the coarse grid, then Nelder-Mead
                n_planned = plan(s)
                polish_extra = (s.polish_iterations * (1 + 2 * len(act)) if s.polish and act else 0)
                polish_keys = act
                self.total = n_planned + polish_extra
                steps = {}
                for r in range(rounds):
                    grids = []
                    for (lo, hi, k), p in zip(ranges, act):
                        if k > 1 and hi > lo:
                            grids.append(np.linspace(lo, hi, k))
                        elif r > 0 and lo == hi:
                            grids.append(np.array([lo]))
                        else:
                            grids.append(np.array([p.start]))
                    if r == 0:
                        steps = {p.key: (g[1] - g[0]) if len(g) > 1 else 0.0 for p, g in zip(act, grids)}
                    else:
                        for p, ad, g in zip(act, is_adapt, grids):
                            if ad and len(g) > 1:
                                steps[p.key] = g[1] - g[0]
                    sets = grid_sets([p.key for p in act], grids)
                    if r == 0:
                        self.run_jobs(sets, "grid", None, math.prod(len(g) for g in grids))
                    else:
                        self.run_jobs(_unseen(sets, self.result.trials), f"fine {r}", self.result.best)
                    best = self.result.best
                    if best is None or self.result.cancelled:
                        break
                    ranges = [
                        ((max(p.minimum, best.values[p.key] - steps[p.key]),
                          min(p.maximum, best.values[p.key] + steps[p.key]), fine_steps)
                         if ad and steps[p.key] > 0 else
                         (best.values[p.key], best.values[p.key], 1))
                        for p, ad, (lo, hi, k) in zip(act, is_adapt, ranges)
                    ]
                if simplex and not self.result.cancelled and self.result.best is not None:
                    self._simplex([p for p, ad in zip(act, is_adapt) if ad and steps.get(p.key, 0) > 0], steps)
                    for p, ad in zip(act, is_adapt):      # the polish works at the simplex's scale
                        if ad and steps.get(p.key, 0) > 0:
                            steps[p.key] /= 4.0
                if s.polish and polish_keys:
                    self._polish(polish_keys, steps)
        except Exception as exc:
            self.result.messages.append(str(exc))
            if isinstance(exc, ValueError):
                raise
        finally:
            self.close()
            self.result.seconds = time.perf_counter() - t0
        return self.result

    def _simplex(self, act: list[ParamRange], steps: dict[str, float]) -> None:
        """Nelder-Mead over the adaptive parameters from the best trial, in
        units of their grid steps, inside their ranges. Each evaluation is a
        trial (a full solve, started from the best one so far)."""
        if not act:
            return
        from scipy.optimize import minimize

        class _Stop(Exception):
            pass

        best0 = self.result.best
        keys = [p.key for p in act]
        x0 = np.array([best0.values[k] for k in keys])
        sc = np.array([steps[k] for k in keys])
        lo = np.array([p.minimum for p in act])
        hi = np.array([p.maximum for p in act])
        seen: dict[tuple, float] = {}

        def f(u):
            x = np.clip(x0 + np.asarray(u) * sc, lo, hi)
            key = tuple(np.round((x - x0) / sc, 6))
            if key in seen:
                return seen[key]
            if self.result.cancelled or self.cancel():
                self.result.cancelled = True
                raise _Stop
            v = dict(self.result.best.values if self.result.best is not None else best0.values)
            v.update({k: float(val) for k, val in zip(keys, x)})
            out = self.run_jobs([v], "adaptive", self.result.best)
            e = out[0].error if out and out[0].ok else 1e12
            seen[key] = e
            return e

        d = len(keys)
        simplex = np.vstack([np.zeros(d), 0.5 * np.eye(d)])
        try:
            minimize(f, np.zeros(d), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "maxfev": SIMPLEX_EVALS * d, "xatol": 1e-3,
                              "fatol": 1e-7, "adaptive": d > 2})
        except _Stop:
            pass

    def _polish(self, act: list[ParamRange], steps: dict[str, float]) -> None:
        """Local search around the best trial after the grid.

        Every iteration fits a quadratic to error^2 over the trials nearest
        the best (in grid steps) and tries, in parallel, its minimum plus two
        points along each principal axis of the fit, spaced where error^2
        should rise by 5 %. A narrow diagonal valley (focal against
        distortion) is then searched along its floor instead of across its
        walls. Without a usable fit it falls back to a +- h stencil on each
        axis with h halved each time nothing better turns up."""
        keys = [p.key for p in act if steps.get(p.key, 0) > 0]
        if not keys:
            return
        lim = {p.key: (p.minimum, p.maximum) for p in act}
        sc = np.array([steps[k] for k in keys])
        d = len(keys)
        h = 0.5
        stalled = 0
        for _ in range(max(0, self.settings.polish_iterations)):
            best = self.result.best
            if best is None or self.result.cancelled:
                return
            b0 = np.array([best.values[k] for k in keys])
            fit = local_quadratic([t for t in self.result.trials if t.ok], keys, best, sc)
            pts = []
            if fit is not None:
                xmin, lam, vec = fit
                pts.append(xmin)
                rise = 0.05 * best.error ** 2
                for li, v in zip(lam, vec.T):
                    r = float(np.clip(np.sqrt(2 * rise / li), 1e-5, 2.0))
                    pts += [r * v, -r * v]
            else:
                for i in range(d):
                    for sgn in (-1.0, 1.0):
                        e = np.zeros(d)
                        e[i] = sgn * h
                        pts.append(e)
            sets = []
            for x in pts:
                v = dict(best.values)
                for k, val in zip(keys, b0 + np.asarray(x) * sc):
                    v[k] = float(np.clip(val, *lim[k]))
                sets.append(v)
            sets = _unseen(sets, self.result.trials, tol=1e-7, steps=dict(zip(keys, sc)))
            if not sets:
                return
            before = best.error
            self.run_jobs(sets, "refined", best)
            after = self.result.best
            if after is None or after.error >= before * (1 - 1e-5):
                h /= 2.0
            if after is not None and after.error >= before * (1 - 1e-4):
                stalled += 1
                if stalled >= 2:
                    return
            else:
                stalled = 0


def _unseen(sets, trials, tol: float = 1e-9, steps: dict | None = None):
    """The value sets no trial has run yet (within tol, in grid steps when given)."""
    def scale(k, x):
        return steps[k] if steps and steps.get(k) else max(1.0, abs(x))

    return [v for v in sets
            if not any(all(k in t.values and abs(t.values[k] - x) <= tol * scale(k, x) for k, x in v.items())
                       for t in trials)]


def local_quadratic(trials: list[Trial], keys: list[str], best: Trial, scale: np.ndarray):
    """Quadratic fit of error^2 over the trials nearest the best, in units of
    `scale`. Returns (offset of the fitted minimum from the best (clamped to 2
    units), Hessian eigenvalues, eigenvectors) or None when the fit is not a
    bowl."""
    d = len(keys)
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    ncoef = 1 + d + len(pairs)
    # Independent of the order the trials come in (process completion order):
    # trial-index order, and ties in distance broken by trial index.
    trials = sorted(trials, key=lambda t: t.index)
    b0 = np.array([best.values[k] for k in keys])
    X = np.array([[t.values[k] for k in keys] for t in trials], float)
    X = (X - b0) / scale
    y = np.array([t.error ** 2 for t in trials])
    dist = np.abs(X).max(1)
    near = np.argsort(dist, kind="stable")[:max(2 * ncoef, 3 ** min(d, 3))]
    near = near[dist[near] <= 2.01]
    if len(near) < ncoef + 1:
        return None
    X, y = X[near], y[near]
    A = np.column_stack([np.ones(len(X))] + [X[:, i] for i in range(d)] +
                        [X[:, i] * X[:, j] for i, j in pairs])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    g = c[1:1 + d]
    H = np.zeros((d, d))
    for (i, j), v in zip(pairs, c[1 + d:]):
        if i == j:
            H[i, i] = 2 * v
        else:
            H[i, j] = H[j, i] = v
    lam, vec = np.linalg.eigh(H)
    if not np.all(lam > 1e-15):
        return None
    xmin = np.clip(np.linalg.solve(H, -g), -2.0, 2.0)
    return xmin, lam, vec


def run_adjustment(project, settings: AdjustSettings, progress: Callable | None = None,
                   cancel: Callable[[], bool] | None = None) -> AdjustResult:
    """Run a search. `progress(done, total, trial, best)` is called from the
    calling thread after every trial. The project is only read."""
    return _Runner(project, settings, progress, cancel).run()


def default_ranges(project, camera_ids=None) -> list[ParamRange]:
    """A ParamRange (off) for every adjustable parameter, at its current value."""
    return [ParamRange(d.key, d.current, d.default_min, d.default_max, 11, False)
            for d in P.list_parameters(project, camera_ids)]
