"""Track and solve as a team: the solve tells the tracker where every point must be, the
tracker gives the solve more and cleaner positions.

One round:

1. solve the camera from the tracks there are, with a robust scale that fits their noise;
2. leave out the positions that do not fit the camera move (a point on a moving car, a
   corner where two depths meet, a track that slipped);
3. look again for every point on the frames where it has no position, right where the
   camera says it is, and keep what is found there.

The rounds end when the camera stops changing. The artist's keyframes are never touched
and the project is not changed: the result is a list of commands, one undo step.
No trained models. No Qt.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from rexjaw.core.commands import Command
from rexjaw.core.geometry import xform
from rexjaw.core.solve.api import SolveOptions, SolveResult, solve
from rexjaw.core.solve.bundle import SolveCancelled
from rexjaw.core.track import data as D

ROUNDS = 3
CUT = 6.0                  # a position this many times the usual error off is left out ...
CUT_PX = 0.35              # ... and at least this many pixels
LOOSE = 3.0                # robust scale, times the usual error
FIND_Q = 0.80              # how alike a re-found feature must look ...
FIND_PX = 1.0              # ... and how near to its predicted place it must be (or 5 times the usual error)
IN_A_ROW = 3               # frames a re-found point must hold
MIN_FRAMES = 5             # fewer good positions than this: the point is left out


@dataclass
class TeamReport:
    rounds: list[dict] = field(default_factory=list)      # per round: error px, positions, cut, found
    cut_points: list[str] = field(default_factory=list)   # ids of points that fit no camera move
    cut: int = 0
    found: int = 0

    def text(self) -> str:
        n = len(self.cut_points)
        return (f"{len(self.rounds)} rounds: {self.cut} positions that do not fit were left out, {self.found} found again"
                + (f", {n} point{'s' if n != 1 else ''} left out" if n else ""))


def predict(project, cam, frames, X) -> np.ndarray:
    """(frames, points, 2) plate positions of world points as the solved camera sees them,
    rolling shutter and lens included; NaN behind the camera."""
    X = np.asarray(X, float).reshape(-1, 3)
    out = np.full((len(frames), len(X), 2), np.nan)
    rs = xform.row_time(cam, 1.0, 1.0) * 2.0          # frames from the first row to the last
    for k, f in enumerate(frames):
        view = xform.camera_view(project, cam, float(f))
        px, front = view.project(X)
        if rs > 0:
            M, vel, acc = xform.frame_motion(cam, float(f))
            for _ in range(4):
                dt = rs * (np.clip(np.nan_to_num(px[:, 1], nan=view.height / 2), -view.height, 2 * view.height)
                           / view.height - 0.5)
                R, C = xform.moved(M, vel, acc, dt)
                pc = np.einsum("nji,nj->ni", R, X - C)
                px, front = view.project(pc @ M[:3, :3].T + M[:3, 3])
        out[k] = np.where(front[:, None], px, np.nan)
    return out


def _usual(points, cid) -> tuple[float, dict[int, float]]:
    """The usual error (px) of the shot and of each frame."""
    by: dict[int, list] = {}
    for p in points:
        c = p.errors.get(cid)
        if p.solved and c is not None:
            for f, v in zip(c.frames, c.values):
                by.setdefault(int(f), []).append(float(v))
    every = np.concatenate([np.asarray(v) for v in by.values()]) if by else np.zeros(1)
    m = float(np.median(every))
    return m, {f: max(float(np.median(v)), 0.5 * m) for f, v in by.items()}


def _cut(project, cid, rep: TeamReport) -> list[Command]:
    """Leave out what does not fit the solved camera."""
    pts = [p for g in project.groups if g.kind == "camera" for p in g.points if not D.is_locked(p)]
    m, frame_m = _usual(pts, cid)
    cmds: list[Command] = []
    rep.cut_points = []
    for p in pts:
        t, c = D.track_of(p, cid), p.errors.get(cid)
        if not p.solved or c is None or not len(c):
            continue
        err = dict(zip((int(f) for f in c.frames), (float(v) for v in c.values)))
        bad = [int(f) for f, ok, key in zip(t.frames, t.valid, t.keyed)
               if ok and not key and err.get(int(f), 0.0) > max(CUT_PX, CUT * frame_m.get(int(f), m))]
        good = int(t.valid.sum()) - len(bad)
        if bad and (good < MIN_FRAMES or len(bad) > 0.6 * t.valid.sum()):
            rep.cut_points.append(p.id)
            bad = [int(f) for f, ok, key in zip(t.frames, t.valid, t.keyed) if ok and not key]
        if bad:
            rep.cut += len(bad)
            cmds += D.set_valid_cmds(project, p, cid, bad, False)
    return cmds


def _find(project, cid, tracker, first, last, rep: TeamReport, threads: int, cancel) -> list[Command]:
    """Look for every solved point on the frames where it has no position."""
    cam = project.find(cid)
    pts = [p for g in project.groups if g.kind == "camera" for p in g.points
           if p.solved and not D.is_locked(p) and p.id not in rep.cut_points and not getattr(p, "infinite", False)]
    if not pts:
        return []
    frames = list(range(first, last + 1))
    where = predict(project, cam, frames, [p.pos for p in pts])
    m, _ = _usual(pts, cid)
    near = max(FIND_PX, 5.0 * m)

    def one(i):
        if cancel is not None and cancel():
            return []
        p, t = pts[i], D.track_of(pts[i], cid)
        have = {int(f): xy for f, xy, ok in zip(t.frames, t.xy, t.valid) if ok}
        if not have:
            return []
        ends = D.endframes(project, p.id, cid)
        got: list = []
        for d in (1, -1):
            for f0 in sorted(have):
                if f0 + d in have or not first <= f0 + d <= last:
                    continue
                pat, A, run, f = None, np.eye(2), [], f0
                while first <= f + d <= last and f + d not in have:
                    if d > 0 and f in ends:
                        break
                    to = where[f + d - first, i]
                    here = have[f0] if f == f0 else where[f - first, i]
                    if not np.all(np.isfinite(to)) or not tracker.inside(to) or not tracker.mo.has(f, d):
                        break
                    if pat is None:
                        pat = tracker._take(f0, have[f0])
                        if pat is None:
                            break
                    A = tracker.mo.stretch(f, d, here) @ A
                    if not 0.3 < abs(np.linalg.det(A)) < 3.5:
                        break
                    f += d
                    if tracker.masks is not None and tracker.masks.covered(f, to[0], to[1]):
                        run = []
                        continue
                    hit = tracker.look(f, pat, to, A, reach=3, want=1)
                    if hit and hit[0].q >= FIND_Q and np.hypot(*(hit[0].c - to)) <= near:
                        run.append((f, hit[0].c, hit[0].q))
                        A = hit[0].A
                        if len(run) == IN_A_ROW:
                            got += run
                        elif len(run) > IN_A_ROW:
                            got.append(run[-1])
                    else:
                        run = []
        return got

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, range(len(pts))))
    cmds: list[Command] = []
    for p, got in zip(pts, res):
        if not got:
            continue
        best = {}
        for f, c, q in got:                       # found from both sides: the better look
            if f not in best or q > best[f][1]:
                best[f] = (c, q)
        t = D.track_of(p, cid)
        fr = sorted(f for f in best if not (np.isin(f, t.frames[t.keyed])))
        if not fr:
            continue
        rep.found += len(fr)
        nt = D.merge_frames(t, fr, [best[f][0] for f in fr], [True] * len(fr), [False] * len(fr))
        q = D.merge_curve(D.quality_curve(p, cid), fr, [best[f][1] for f in fr])
        cmds += D.track_edit_cmds(project, p, cid, nt, q, "Track and Solve")
    return cmds


def _scale(project, cid) -> float:
    m, _ = _usual(list(project.points()), cid)
    return float(np.clip(LOOSE * m, 0.06, 2.0))


def track_and_solve(project, tracker, camera_id: str, options: SolveOptions | None = None, first: int | None = None,
                    last: int | None = None, rounds: int = ROUNDS, progress=None, cancel=None, threads: int = 12):
    """(SolveResult, TeamReport). ``tracker``: a SureTracker on the camera's plate (SureRun
    makes one). The result's commands change the tracks and hold the last solve."""
    work = copy.deepcopy(project)
    keep_finetune, work.point_finetune = work.point_finetune, 0      # it would undo the robust weights
    cam = work.find(camera_id)
    first = int(cam.first_frame if first is None else first)
    last = int(cam.last_frame if last is None else last)
    opts = options or SolveOptions()
    rep, n = TeamReport(), max(1, int(rounds))
    say = progress or (lambda a, t: None)

    def run(o, k):
        r = solve(work, o, lambda a, t: say((k + 0.7 * a) / (n + 1), f"Round {k + 1}: {t}" if k < n else t), cancel)
        for c in r.commands():
            c.do(work)
        return r

    res = run(opts, 0)
    for k in range(n):
        if cancel is not None and cancel():
            raise SolveCancelled()
        robust = replace(opts, refine=True, robust_loss="cauchy", robust_scale_px=_scale(work, camera_id))
        res = run(robust, k)
        was = rep.cut, rep.found
        for c in _cut(work, camera_id, rep):
            c.do(work)
        say((k + 0.8) / (n + 1), f"Round {k + 1}: finding lost points again")
        for c in _find(work, camera_id, tracker, first, last, rep, threads, cancel):
            c.do(work)
        rep.rounds.append(dict(error_px=res.report.average_px, cut=rep.cut - was[0], found=rep.found - was[1]))
        total = sum(int(D.track_of(p, camera_id).valid.sum()) for p in work.points())
        if rep.cut + rep.found - sum(was) < 0.003 * max(total, 1):
            break
    if cancel is not None and cancel():
        raise SolveCancelled()
    res = run(replace(opts, refine=True, robust_loss="cauchy", robust_scale_px=_scale(work, camera_id)), n)
    cmds: list[Command] = []
    for p in project.points():                     # the tracks that changed
        q = work.try_find(p.id)
        a, b = D.track_of(p, camera_id), D.track_of(q, camera_id)
        if len(a.frames) != len(b.frames) or not np.array_equal(a.valid, b.valid) or not np.allclose(a.xy, b.xy):
            cmds += D.track_edit_cmds(project, p, camera_id, b, D.quality_curve(q, camera_id), "Track and Solve")
    work.point_finetune = keep_finetune
    res.report.messages.insert(0, "Track and Solve: " + rep.text())
    add_check(work, res.report, opts)
    return SolveResult(res.report, cmds + res.commands()), rep


def add_check(project, report, options=None) -> None:
    """The shot check (confidence.py) of a solved project, written into its report."""
    from rexjaw.core.solve.confidence import check

    c = check(project, options)
    if c is None:
        return
    report.weak_frames = [(cid, w.first, w.last, w.why) for cid, cc in c.cameras.items() for w in cc.weak]
    report.warnings += c.warnings(project)
    report.messages += ["Shot check: " + ln if k == 0 else ln for k, ln in enumerate(c.lines(project))]


__all__ = ["track_and_solve", "add_check", "TeamReport", "predict"]
