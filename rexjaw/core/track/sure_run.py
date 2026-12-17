"""A tracking run with the sure tracker (sure.py): the same plan, result and undo step as
TrackRun (engine.py), with another way of finding the feature.

    run = SureRun.prepare(project, camera_id, point_ids, "both", frame, first, last)
    run.execute(source, progress=..., cancel=threading.Event())
    session.batch(run.label, run.commands(session.project))

The picture's motion is measured once per plate and kept, so tracking more points on the
same shot starts at once.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from rexjaw.core.track.engine import PointJob, TrackRun
from rexjaw.core.track.image import ImageRecipe, to_track_image
from rexjaw.core.track.matcher import KEYED, TRACKED, Step
from rexjaw.core.track.motion import PictureMotion
from rexjaw.core.track.sure import Pictures, SureTrack, SureTracker, find_shutter

_KEPT: dict = {}               # (footage key, recipe) -> (Pictures, PictureMotion, frames measured for the shutter)
_KEPT_MOST = 2


def picture_recipe(recipe: ImageRecipe) -> ImageRecipe:
    """The tracking picture without smoothing: blur is compared, not added."""
    return replace(recipe, blur=0.0, highpass=False)


@dataclass
class _Done:
    """What TrackRun's blending reads from a finished job."""

    steps: list
    stopped: str = ""


@dataclass
class SureRun(TrackRun):
    shutter: float = 0.0
    trackers: dict = field(default_factory=dict)   # (box, quality) -> SureTracker, for track_and_solve
    check: bool = True          # follow every track back and cut it where it slipped

    def _pictures(self, source, recipe, frames, size, progress, cancel):
        """Pictures and motion of the plate, from an earlier run when there was one."""
        plate = getattr(source, "plates", None)
        if plate is not None:                         # the app: the plate as it was loaded, and its display transform
            lut = None if source.lut is None else hash(np.asarray(source.lut).tobytes())
            of = (id(plate.plate(source.camera.footage)), source.camera.footage, lut)
        else:
            of = id(getattr(source, "frames", source))
        key = (of, recipe) if self.recipe_at is None else (of, recipe, id(self))     # animated image controls
        have = _KEPT.get(key)
        if have is None:
            def load(f):
                view = source.get(f)
                at = recipe if self.recipe_at is None else picture_recipe(self.recipe_at(self._settings, f))
                return None if view is None else to_track_image(view.rgba, at, view.lut)

            held = None if plate is None else plate.plate(source.camera.footage)     # its id stays taken
            have = (Pictures(load), PictureMotion(*size), set(), held)
            while len(_KEPT) >= _KEPT_MOST:
                _KEPT.pop(next(iter(_KEPT)))
            _KEPT[key] = have
        pic, mo, seen, _held = have
        new = [f for f in frames if f not in mo.ahead or f not in mo.back]
        if new:
            say = None if progress is None else (
                lambda k, n: progress({"done": k, "total": n, "frame": frames[0], "points": {}, "active": 0,
                                       "what": "Measuring the picture's motion"}))
            mo.measure(frames, pic.small8, say, None if cancel is None else cancel.is_set)
        if len(set(frames) - seen) > (8 if seen else 0) and not (cancel is not None and cancel.is_set()):
            find_shutter(pic, mo, frames)
            seen.update(frames)
        self.shutter = mo.shutter
        return pic, mo

    def open(self, project, source, frames, progress=None, cancel=None):
        """(pictures, motion) of the plate with the camera's image settings, before there is
        a point to track. ``tracker`` works after it."""
        from rexjaw.core.track.data import TrackSettings

        recipe = picture_recipe(ImageRecipe.for_settings(project.find(self.camera_id), TrackSettings()))
        pic, mo = self._pictures(source, recipe, list(frames), source.size(), progress, cancel)
        self.trackers.setdefault((31.0, 31.0, 0.0), SureTracker(pic, mo, masks=self.masks))
        return pic, mo

    def tracker(self) -> SureTracker:
        """One of the run's trackers, for track_and_solve."""
        return next(iter(self.trackers.values()))

    def execute(self, source, progress=None, cancel: threading.Event | None = None) -> None:
        size = source.size()
        if size is None:
            raise RuntimeError("no footage to track on")
        jobs = [j for js in self.jobs.values() for j in js]
        groups: dict[ImageRecipe, list[PointJob]] = {}
        for j in jobs:
            groups.setdefault(picture_recipe(j.recipe), []).append(j)
        total, done, lock = max(1, len(jobs)), [0], threading.Lock()
        passes: dict[str, dict] = {"forward": {}, "backward": {}}
        side = {id(j): name for name, js in self.jobs.items() for j in js}
        show = _Live(progress, total, done, lock)
        for recipe, js in groups.items():
            self._settings = js[0].settings
            lo = min(min(j.start, j.end) for j in js)
            hi = max(max(j.start, j.end) for j in js)
            pic, mo = self._pictures(source, recipe, list(range(lo, hi + 1)), size, progress, cancel)
            trackers = self.trackers

            def one(j, trackers=trackers, pic=pic, mo=mo):
                if cancel is not None and cancel.is_set():
                    return
                s = j.settings
                k = (s.pattern_w, s.pattern_h, s.min_quality if s.stop_low else 0.0)
                t = trackers.get(k)
                if t is None:
                    t = trackers[k] = SureTracker(pic, mo, (s.pattern_w, s.pattern_h), masks=self.masks, keep=k[2])
                t.cancel = None if cancel is None else cancel.is_set
                steps, stopped = _follow_keys(t, j, self.check, show.of(j))
                show.end(j)
                with lock:
                    passes[side[id(j)]][j.point_id] = replace(j, tracker=_Done(steps, stopped))
                    done[0] += 1
                    if progress is not None:
                        last = steps[-1]
                        progress({"done": done[0], "total": total, "frame": last.frame, "what": "Tracking",
                                  "points": {j.point_id: ((last.x, last.y), last.quality)}, "active": total - done[0]})

            with ThreadPoolExecutor(self.threads or min(12, os.cpu_count() or 2)) as ex:
                list(ex.map(one, js))
        self.cancelled = cancel is not None and cancel.is_set()
        self._combine(passes)


class _Live:
    """Shows a run while it goes: the points on the frame that all of them have reached."""

    EVERY = 0.1                # seconds between two messages

    def __init__(self, progress, total, done, lock):
        self.progress, self.total, self.done, self.lock = progress, total, done, lock
        self.way: dict = {}    # job -> {frame: (xy, quality)}, jobs at work only
        self.last = 0.0

    def of(self, j: PointJob):
        if self.progress is None:
            return None
        mine: dict = {}
        with self.lock:
            self.way[id(j)] = (j, mine)

        def tell(f, xy, q):
            with self.lock:
                mine[f] = ((float(xy[0]), float(xy[1])), float(q))
                now = time.monotonic()
                if now - self.last < self.EVERY:
                    return
                self.last = now
                same = [(k, m) for k, m in self.way.values() if m and (k.end > k.start) == (j.end > j.start)]
                at = min((list(m)[-1] for _k, m in same), key=lambda g: g if j.end > j.start else -g)
                self.progress({"done": self.done[0], "total": self.total, "frame": at, "what": "Tracking",
                               "points": {k.point_id: m[at] for k, m in same if at in m},
                               "active": self.total - self.done[0]})

        return tell

    def end(self, j: PointJob) -> None:
        with self.lock:
            self.way.pop(id(j), None)


def _follow_keys(t: SureTracker, j: PointJob, check: bool, tell=None) -> tuple[list[Step], str]:
    """One job: from its start to its end, starting afresh at every keyframe on the way."""
    d = 1 if j.end > j.start else -1
    stops = sorted((f for f in j.anchors if (f - j.start) * d > 0 and (j.end - f) * d >= 0), key=lambda f: f * d)
    at, xy = j.start, np.asarray(j.xy, float)
    steps = [Step(at, float(xy[0]), float(xy[1]), 1.0, KEYED)]
    stopped = ""
    for goal in stops + [j.end]:
        if goal != at:
            key = goal in j.anchors
            got: SureTrack = (t.there_and_back if check else t.follow)(at, xy, goal, tell)
            for f, p, q in list(zip(got.frames, got.xy, got.quality))[1:]:
                if not (key and f == goal):
                    steps.append(Step(int(f), float(p[0]), float(p[1]), float(q), TRACKED))
            stopped = got.stopped
            if stopped == "stopped":
                break
        if goal in j.anchors and goal != at:
            at, xy = goal, np.asarray(j.anchors[goal], float)
            steps.append(Step(at, float(xy[0]), float(xy[1]), 1.0, KEYED))
            stopped = ""
    return steps, stopped


__all__ = ["SureRun", "picture_recipe"]
