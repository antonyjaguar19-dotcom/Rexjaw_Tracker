"""Tracking runs: many points over many frames, forwards, backwards or both.

A run has three parts so the UI can do the middle one in a worker thread:

    run = TrackRun.prepare(project, camera_id, point_ids, "forward", frame, first, last)
    run.execute(source, progress=..., cancel=threading.Event())   # slow, no project access
    session.batch(run.label, run.commands(session.project))       # one undo step

Frames are visited in order and each frame is decoded once for all points;
points on the same frame are matched in parallel threads (the C++ kernels
release the GIL). Keyed frames are never overwritten: a run passing a key
restarts from it with a fresh reference pattern.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from rexjaw.core.commands import Command
from rexjaw.core.scene import Camera, Project
from rexjaw.core.track.data import (
    TrackSettings,
    endframes,
    is_locked,
    merge_curve,
    merge_frames,
    quality_curve,
    settings_for,
    target_points,
    track_edit_cmds,
    track_of,
)
from rexjaw.core.track.image import FrameView, ImageRecipe
from rexjaw.core.track.masks import MaskSet, masks_for
from rexjaw.core.track.matcher import KEYED, OCCLUDED, TRACKED, PointTracker, Step

DIRECTIONS = ("forward", "backward", "both")
Progress = Callable[[dict], None]


class PlateSource:
    """Full-resolution frames of a camera from a PlateManager, as FrameViews."""

    def __init__(self, plates, camera: Camera, lut=None, prefetch: int = 8):
        self.plates, self.camera, self.lut, self.ahead = plates, camera, lut, prefetch

    def size(self) -> tuple[int, int] | None:
        pi = self.plates.plate(self.camera.footage)
        return None if pi is None else (pi.info.width, pi.info.height)

    def prefetch(self, frames: list[int]) -> None:
        if self.ahead > 0 and frames:
            self.plates.prefetch(self.camera, frames[: self.ahead], 1)

    def get(self, frame: int) -> FrameView | None:
        pi = self.plates.plate(self.camera.footage)
        if pi is None or not pi.sequence.has(frame):
            return None
        img = self.plates.frame_blocking(self.camera, frame, 1)
        return None if img is None else FrameView(img, self.lut)


class ArraySource:
    """Frames from a dict or list of (h, w, 4) arrays (tests and scripts)."""

    def __init__(self, frames: dict[int, np.ndarray], lut=None):
        self.frames, self.lut = frames, lut

    def size(self) -> tuple[int, int] | None:
        for img in self.frames.values():
            return img.shape[1], img.shape[0]
        return None

    def prefetch(self, frames) -> None:
        pass

    def get(self, frame: int) -> FrameView | None:
        img = self.frames.get(frame)
        return None if img is None else FrameView(img, self.lut)


@dataclass
class PointJob:
    point_id: str
    name: str
    settings: TrackSettings
    recipe: ImageRecipe
    start: int
    end: int
    xy: tuple[float, float]
    anchors: dict[int, tuple[float, float]]
    direction: int
    tracker: PointTracker | None = None


@dataclass
class PointResult:
    point_id: str
    name: str
    steps: dict[int, Step] = field(default_factory=dict)
    stopped: str = ""


@dataclass
class TrackRun:
    camera_id: str
    direction: str
    first: int
    last: int
    jobs: dict[str, list[PointJob]] = field(default_factory=dict)  # "forward"/"backward" passes
    keys: dict[str, list[int]] = field(default_factory=dict)       # point id -> keyed frames used
    skipped: list[str] = field(default_factory=list)
    results: dict[str, PointResult] = field(default_factory=dict)
    cancelled: bool = False
    masks: MaskSet | None = None
    recipe_at: object = None      # fn(settings, frame) -> ImageRecipe: animated image controls
    threads: int = 0
    neighbors: bool = False       # predict each point from the motion of the others tracked with it

    # ----------------------------------------------------------- planning

    @classmethod
    def prepare(cls, project: Project, camera_id: str, point_ids, direction: str, frame: int,
                first: int, last: int) -> "TrackRun":
        """Plan a run from the current project state (read only)."""
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        cam = project.find(camera_id)
        if not isinstance(cam, Camera):
            raise ValueError("not a camera")
        first, last = int(min(first, last)), int(max(first, last))
        run = cls(camera_id, direction, first, last)
        run.masks = MaskSet(list(masks_for(project, camera_id, auto=False).values()))
        from rexjaw.core import image_controls as IC

        if IC.animated(cam):
            run.recipe_at = lambda s_, f, c=cam: ImageRecipe.for_settings(c, s_, f)
        run.jobs = {"forward": [], "backward": []}
        frame = int(min(max(frame, first), last))
        for p in target_points(project, point_ids):
            if is_locked(p):
                run.skipped.append(f"{p.name}: locked")
                continue
            s = settings_for(project, p.id).validated()
            recipe = ImageRecipe.for_settings(cam, s)
            t = track_of(p, camera_id)
            ok = t.valid & (t.frames >= first) & (t.frames <= last)
            keyed = ok & t.keyed
            anchors = {int(f): (float(x), float(y)) for f, (x, y) in zip(t.frames[keyed], t.xy[keyed])}

            ends = endframes(project, p.id, camera_id)

            def clip(start, end, d, ends=ends):
                """3DE: a curve ends on its endframe; a run going on from before
                it stops there, one going back from after it stops just after it."""
                if d > 0:
                    after = [e for e in ends if e >= start]
                    return min(end, after[0]) if after else end
                before = [e for e in ends if e < start]
                return max(end, before[-1] + 1) if before else end

            def make(start, end, d):
                xy = anchors.get(start)
                if xy is None:
                    i = int(np.searchsorted(t.frames, start))
                    xy = (float(t.xy[i, 0]), float(t.xy[i, 1]))
                return PointJob(p.id, p.name, s, recipe, start, end, xy, dict(anchors), d)

            if direction in ("forward", "backward"):
                d = 1 if direction == "forward" else -1
                cand = t.frames[ok]
                cand = cand[cand <= frame] if d > 0 else cand[cand >= frame]
                if len(cand) == 0:
                    run.skipped.append(f"{p.name}: no position at or {'before' if d > 0 else 'after'} "
                                       f"frame {frame}")
                    continue
                start = int(cand.max() if d > 0 else cand.min())
                end = clip(start, last if d > 0 else first, d)
                if start == end:
                    if start in ends:
                        run.skipped.append(f"{p.name}: ends on frame {start} (End Point there again to go on)")
                    continue
                run.jobs[direction].append(make(start, end, d))
            else:
                kf = sorted(anchors)
                if not kf:
                    cand = t.frames[ok]
                    if len(cand) == 0:
                        run.skipped.append(f"{p.name}: no position in the frame range")
                        continue
                    i = int(np.argmin(np.abs(cand - frame)))
                    kf = [int(cand[i])]
                run.keys[p.id] = kf
                fe, be = clip(kf[0], last, 1), clip(kf[-1], first, -1)
                if kf[0] < fe:
                    run.jobs["forward"].append(make(kf[0], fe, 1))
                if kf[-1] > be:
                    run.jobs["backward"].append(make(kf[-1], be, -1))
        return run

    @property
    def label(self) -> str:
        n = len({j.point_id for js in self.jobs.values() for j in js})
        what = {"forward": "forwards", "backward": "backwards", "both": "both ways"}[self.direction]
        return f"Track {n} point{'s' if n != 1 else ''} {what}"

    def total_steps(self) -> int:
        return sum(abs(j.end - j.start) for js in self.jobs.values() for j in js)

    @property
    def point_count(self) -> int:
        return len({j.point_id for js in self.jobs.values() for j in js})

    # ---------------------------------------------------------- execution

    def execute(self, source, progress: Progress | None = None,
                cancel: threading.Event | None = None) -> None:
        """Run every pass. Reads frames from source; never touches the project."""
        size = source.size()
        if size is None:
            raise RuntimeError("no footage to track on")
        total = max(1, self.total_steps())
        done = [0]
        nthreads = self.threads or min(8, os.cpu_count() or 2)
        passes = {}
        with ThreadPoolExecutor(max_workers=nthreads) as pool:
            for name, d in (("forward", 1), ("backward", -1)):
                jobs = self.jobs.get(name, [])
                if jobs:
                    passes[name] = self._run_pass(jobs, d, size, source, pool, progress, cancel, done, total)
                if cancel is not None and cancel.is_set():
                    self.cancelled = True
                    break
        self._combine(passes)

    def _run_pass(self, jobs, d, size, source, pool, progress, cancel, done, total):
        w, h = size
        for j in jobs:
            j.tracker = PointTracker(j.point_id, j.settings, j.recipe, w, h, d, j.anchors, self.masks)
            if self.recipe_at is not None:
                j.tracker.recipe_at = (lambda f, s=j.settings: self.recipe_at(s, f))
        lo = min(j.start for j in jobs) if d > 0 else max(j.start for j in jobs)
        hi = max(j.end for j in jobs) if d > 0 else min(j.end for j in jobs)
        frames = list(range(lo, hi + d, d))
        running: list[PointJob] = []
        for k, f in enumerate(frames):
            if cancel is not None and cancel.is_set():
                self.cancelled = True
                break
            starting = [j for j in jobs if j.start == f]
            stepping = [j for j in running if not j.tracker.stopped and (j.end - f) * d >= 0]
            if not starting and not stepping:
                running = [j for j in running if not j.tracker.stopped]
                if not any((j.start - f) * d > 0 for j in jobs):
                    break
                continue
            source.prefetch(frames[k + 1:])
            view = source.get(f)
            for j in starting:
                if view is None:
                    j.tracker.stopped = f"frame {f} is missing"
                    continue
                j.tracker.start(f, view, *j.xy)
                running.append(j)
            if stepping and self.neighbors:
                _neighbor_steps(stepping)
            if stepping:
                list(pool.map(lambda j: j.tracker.step(f, view), stepping))
                done[0] += len(stepping)
            running = [j for j in running if not j.tracker.stopped and (j.end - f) * d > 0]
            if progress is not None:
                cur = {j.point_id: (j.tracker.xy, j.tracker.steps[-1].quality if j.tracker.steps else 0.0)
                       for j in running}
                progress({"done": done[0], "total": total, "frame": f, "points": cur,
                          "active": len(running)})
            if not running and not any((j.start - f) * d > 0 for j in jobs):
                break
        return {j.point_id: j for j in jobs}

    # ----------------------------------------------------------- blending

    def _combine(self, passes: dict[str, dict[str, PointJob]]) -> None:
        fw, bw = passes.get("forward", {}), passes.get("backward", {})
        for pid in set(fw) | set(bw):
            jf, jb = fw.get(pid), bw.get(pid)
            name = (jf or jb).name
            res = PointResult(pid, name)
            sf = {s.frame: s for s in jf.tracker.steps} if jf and jf.tracker else {}
            sb = {s.frame: s for s in jb.tracker.steps} if jb and jb.tracker else {}
            stops = [j.tracker.stopped for j in (jf, jb) if j and j.tracker and j.tracker.stopped]
            res.stopped = "; ".join(stops)
            if self.direction != "both":
                res.steps = sf or sb
            else:
                res.steps = _blend(sf, sb, self.keys.get(pid, []))
            self.results[pid] = res

    # ------------------------------------------------------------- commit

    def commands(self, project: Project) -> list[Command]:
        """Undo commands writing the results into the project as it is now."""
        cmds: list[Command] = []
        for pid, res in self.results.items():
            p = project.try_find(pid)
            if p is None or p.KIND != "point" or is_locked(p):
                continue
            t = track_of(p, self.camera_id)
            keyed_now = set(t.frames[t.keyed].tolist())
            steps = [s for s in res.steps.values() if s.status != KEYED and s.frame not in keyed_now]
            if not steps:
                continue
            frames = [s.frame for s in steps]
            xy = [(s.x, s.y) for s in steps]
            valid = [s.status == TRACKED for s in steps]
            t = merge_frames(t, frames, xy, valid, [bool(getattr(s, "newkey", False)) for s in steps])
            kq = sorted(f for f in keyed_now if f in res.steps)   # keyed frames the run used: quality 1
            q = merge_curve(quality_curve(p, self.camera_id), frames + kq,
                            [s.quality for s in steps] + [1.0] * len(kq))
            cmds += track_edit_cmds(project, p, self.camera_id, t, q, "Track")
        return cmds

    def summary(self) -> str:
        n = sum(1 for r in self.results.values() for s in r.steps.values() if s.status == TRACKED)
        stops = [f"{r.name}: {r.stopped}" for r in self.results.values() if r.stopped]
        msg = f"{self.label}: {n} frames tracked"
        if self.cancelled:
            msg += " (stopped by the artist)"
        if stops:
            msg += ". Stopped: " + ", ".join(stops[:6]) + (" ..." if len(stops) > 6 else "")
        if self.skipped:
            msg += ". Skipped: " + ", ".join(self.skipped[:6])
        return msg


def _blend(sf: dict[int, Step], sb: dict[int, Step], keys: list[int]) -> dict[int, Step]:
    """Forward and backward results blended between keys.

    Between keys a < b the weight moves linearly from the forward run (which
    started at a) to the backward run (started at b), scaled by each frame's
    match quality. Before the first key only the backward run counts, after
    the last only the forward run.
    """
    out: dict[int, Step] = {}
    kf = sorted(keys)
    for f in sorted(set(sf) | set(sb)):
        a, b = sf.get(f), sb.get(f)
        if f in kf:
            out[f] = a or b
            continue
        i = int(np.searchsorted(kf, f))
        prev = kf[i - 1] if i > 0 else None
        nxt = kf[i] if i < len(kf) else None
        if prev is None:
            a = None
        if nxt is None:
            b = None
        if a is not None and b is not None and a.status == TRACKED and b.status == TRACKED:
            w = (f - prev) / (nxt - prev)
            wa, wb = (1 - w) * max(a.quality, 1e-3), w * max(b.quality, 1e-3)
            s = wa + wb
            out[f] = Step(f, (wa * a.x + wb * b.x) / s, (wa * a.y + wb * b.y) / s,
                          (wa * a.quality + wb * b.quality) / s, TRACKED)
        else:
            pick = [s for s in (a, b) if s is not None]
            good = [s for s in pick if s.status == TRACKED]
            if good:
                out[f] = good[0]
            elif pick:
                out[f] = pick[0]
    return out


def _neighbor_steps(jobs) -> None:
    """Give each tracker the median last motion of the other points (those that
    moved on their last frame), or None when there are none."""
    steps = {}
    for j in jobs:
        h = j.tracker.hist
        if len(h) >= 2 and j.tracker.steps and j.tracker.steps[-1].quality > 0:
            steps[j.point_id] = h[-1] - h[-2]
    for j in jobs:
        others = [v for pid, v in steps.items() if pid != j.point_id]
        j.tracker.neighbor_step = np.median(np.array(others), 0) if others else None


def run_tracking(session, source, camera_id: str, point_ids, direction: str, frame: int, first: int,
                 last: int, progress: Progress | None = None, cancel: threading.Event | None = None
                 ) -> TrackRun:
    """Plan, execute and commit in one call (scripts). One undo step."""
    run = TrackRun.prepare(session.project, camera_id, point_ids, direction, frame, first, last)
    run.execute(source, progress, cancel)
    session.batch(run.label, run.commands(session.project))
    return run


__all__ = ["TrackRun", "PlateSource", "ArraySource", "run_tracking", "DIRECTIONS", "OCCLUDED"]
