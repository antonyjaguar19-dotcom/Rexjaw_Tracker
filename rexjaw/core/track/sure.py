"""Sure tracking: follows a pattern through motion blur and fast pans, and knows when it slipped.

Differences to the plain tracker (matcher.py):

* the search starts where the whole picture moved to (motion.py), not where the point's own
  past motion would take it;
* before two frames are compared, each is blurred the way the other one is, so a streaked
  pattern is compared with an equally streaked one;
* the best few places are kept on every frame, and the best path through all of them wins;
* patterns are compared with the pattern the artist chose for as long as it can be
  recognised; only then is a later one used, so the track does not creep away;
* every track is followed back from its end. Where the way back leaves the way there, the
  track slipped, and it is cut at that frame.

No trained models. Positions are plate pixels (first pixel centre at 0.5). No Qt.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.track import kernels
from rexjaw.core.track.motion import SHUTTERS, PictureMotion, smear

PATHS = 3                 # places kept per frame
REACH = 14                # search reach around the picture's motion, plate pixels
GOOD = 0.90               # below this a fresh pattern is taken from the last good frame
BEHIND = 0.35             # a place this much less alike than the best one is not looked at closer
ITERATIONS, CLOSE = 30, 5e-4      # of the fine match: steps at most, and the step (px) that ends it
KEEP = 0.62               # below this the feature is lost
AGREE = 1.5               # px the way back may differ from the way there
GROW = 1.5                # pattern pixels added per pixel of motion blur ...
MOST = 91                 # ... up to this size
PAD = 34                  # room around a pattern for the other frame's blur
WINDOW = 0.35             # how far the weight of a pattern reaches, share of its size


def _short(v, most: float = 60.0) -> np.ndarray:
    """A streak no longer than the room around a pattern."""
    n = float(np.hypot(*v[0]))
    return v if n <= most else np.stack([v[0] * most / n, v[1] * (most / n) ** 2])


class Pictures:
    """Grey tracking pictures of the plate, kept up to a memory limit."""

    def __init__(self, load, limit_mb: int = 3000):
        self._load, self._limit = load, limit_mb * 1024 * 1024
        self._have: OrderedDict[int, np.ndarray] = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def get(self, frame: int) -> np.ndarray | None:
        """float32 picture, about 0..1."""
        with self._lock:
            g = self._have.get(frame)
            if g is not None:
                self._have.move_to_end(frame)
        if g is None:
            g = self._load(frame)
            if g is None:
                return None
            g = np.clip(g * 60000.0 + 2000.0, 0, 65535).astype(np.uint16)
            with self._lock:
                if frame not in self._have:
                    self._have[frame] = g
                    self._size += g.nbytes
                    while self._size > self._limit and len(self._have) > 4:
                        self._size -= self._have.popitem(last=False)[1].nbytes
        return g

    def crop(self, frame: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
        g = self.get(frame)
        if g is None:
            return None
        h, w = g.shape
        if 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h:
            c = g[y0:y1, x0:x1]
        else:
            c = g[np.clip(np.arange(y0, y1), 0, h - 1)[:, None], np.clip(np.arange(x0, x1), 0, w - 1)[None]]
        return c.astype(np.float32) / 60000.0

    def small8(self, frame: int) -> np.ndarray | None:
        """uint8 picture for the motion measurement."""
        g = self.get(frame)
        return None if g is None else np.clip((g.astype(np.float32) - 2000.0) / 60000.0 * 255.0, 0, 255).astype(np.uint8)


@dataclass
class Pattern:
    """What a feature looks like on one frame."""

    frame: int
    c: np.ndarray                 # plate position of its centre
    img: np.ndarray               # raw samples around it, one a pixel, unturned
    streak: np.ndarray            # motion blur on that frame


@dataclass
class Place:
    """One possible place of the feature on a frame."""

    c: np.ndarray
    A: np.ndarray                 # pattern pixels -> plate pixels
    q: float
    cost: float = 0.0
    prev: "Place | None" = None
    pattern: Pattern | None = None


@dataclass
class SureTrack:
    frames: list = field(default_factory=list)
    xy: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    stopped: str = ""

    def as_dict(self) -> dict:
        return {f: (p, q) for f, p, q in zip(self.frames, self.xy, self.quality)}


class SureTracker:
    def __init__(self, pictures: Pictures, motion: PictureMotion, pattern=(31, 31), reach: float = REACH,
                 paths: int = PATHS, masks=None, keep: float = KEEP):
        self.pic, self.mo = pictures, motion
        self.tw, self.th = (max(9, int(round(v)) | 1) for v in pattern)
        self.reach, self.paths, self.masks = float(reach), int(paths), masks
        self.keep = float(keep)
        self.cancel = None             # () -> bool: stop where the track is, and keep it
        self.most = max(MOST, self.tw, self.th) | 1
        self._win: dict = {}

    # ---------------------------------------------------------------- pattern
    def _take(self, frame: int, c, streak=None) -> Pattern | None:
        c = np.asarray(c, float)
        streak = self.mo.blur(frame, c) if streak is None else streak
        w, h = self.most + 2 * PAD, self.most + 2 * PAD
        x0, y0 = int(np.floor(c[0] - w / 2)) - 3, int(np.floor(c[1] - h / 2)) - 3
        raw = self.pic.crop(frame, x0, y0, x0 + w + 7, y0 + h + 7)
        if raw is None:
            return None
        img = kernels.sample_patch(kernels.prefilter(raw), (c[0] - 0.5 - x0, c[1] - 0.5 - y0), np.eye(2), w, h)
        return Pattern(frame, c, img, streak)

    def _size(self, *streaks) -> tuple[int, int]:
        """The pattern's size for this comparison: a streaked pattern needs more picture around
        it to be as clear as a sharp one."""
        grow = GROW * max(float(np.hypot(*s[0])) for s in streaks)
        return tuple(min(self.most, int(round(v + grow)) | 1) for v in (self.tw, self.th))

    def _template(self, p: Pattern, A: np.ndarray, streak, size) -> np.ndarray:
        """The pattern blurred like the frame it is compared with."""
        try:
            v = np.linalg.solve(A, np.asarray(streak).T).T
        except np.linalg.LinAlgError:
            v = np.asarray(streak)
        img = smear(p.img, _short(v))
        w, h = size
        a, b = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
        return np.ascontiguousarray(img[a:a + h, b:b + w])

    def _window(self, w: int, h: int) -> np.ndarray:
        """Weights of the pattern's pixels: the middle counts most, so a neighbour at another
        depth pulls less."""
        k = (w, h)
        if k not in self._win:
            u = (np.arange(w) - 0.5 * (w - 1)) / (WINDOW * w)
            v = (np.arange(h) - 0.5 * (h - 1)) / (WINDOW * h)
            self._win[k] = np.exp(-0.5 * (u[None] ** 2 + v[:, None] ** 2)).astype(np.float32)
        return self._win[k]

    # ------------------------------------------------------------------ match
    def look(self, frame: int, p: Pattern, at, A, reach: float | None = None, want: int | None = None,
             model: str = "affine", streak=None) -> list[Place]:
        """The best places of pattern ``p`` on ``frame`` near plate position ``at``."""
        reach = self.reach if reach is None else reach
        want = self.paths if want is None else want
        at = np.asarray(at, float)
        if not (0 <= at[0] <= self.mo.w and 0 <= at[1] <= self.mo.h):
            return []
        mine = self.mo.blur(frame, at) if streak is None else streak
        w, h = self._size(mine, p.streak)
        T = self._template(p, A, mine, (w, h))
        other = _short((A @ p.streak.T).T)
        n = np.hypot(*other[0])
        half = 0.5 * np.hypot(w, h) * max(1.0, np.linalg.norm(A, 2)) + reach * 1.5 + 0.5 * n + 6
        x0, y0 = int(np.floor(at[0] - half)), int(np.floor(at[1] - half))
        size = int(np.ceil(2 * half)) + 1
        raw = self.pic.crop(frame, x0, y0, x0 + size, y0 + size)
        if raw is None:
            return []
        img = kernels.prefilter(smear(raw, other))
        local = at - 0.5 - [x0, y0]
        starts = []
        if reach >= 2:
            r = int(round(reach))
            S = kernels.sample_patch(img, local, A, w + 2 * r, h + 2 * r)
            M = np.array(kernels.ncc_map(S, T))
            for _ in range(want + 1):
                i, j = np.unravel_index(int(np.argmax(M)), M.shape)
                if M[i, j] < 0.35 or (starts and M[i, j] < top - BEHIND):
                    break
                top = max(M[i, j], 0.0) if not starts else top
                starts.append(local + A @ np.array([j - r, i - r], float))
                M[max(0, i - 4):i + 5, max(0, j - 4):j + 5] = -1
        else:
            starts.append(local)
        out: list[Place] = []
        coarse = w >= 45 and h >= 45 and len(starts) > 0
        for s in starts:
            r_ = self._fit(img, np.ascontiguousarray(T[::2, ::2]) if coarse else T, s, A * 2 if coarse else A, model)
            if r_ is None:
                continue
            c = np.array(r_["c"])
            if any(np.hypot(*(c + 0.5 + [x0, y0] - o.c)) < 0.75 for o in out):
                continue
            out.append(Place(c + 0.5 + [x0, y0], np.array(r_["A"]).reshape(2, 2) / (2 if coarse else 1), float(r_["ncc"]),
                             pattern=p))
        if coarse:                                # every second pixel found them; all pixels place them
            out.sort(key=lambda o: -o.q)
            fine = []
            for o in out[:want]:
                if fine and o.q < out[0].q - 0.1:
                    fine.append(o)
                    continue
                r_ = self._fit(img, T, o.c - 0.5 - [x0, y0], o.A, model)
                if r_ is not None:
                    o.c, o.A, o.q = np.array(r_["c"]) + 0.5 + [x0, y0], np.array(r_["A"]).reshape(2, 2), float(r_["ncc"])
                fine.append(o)
            out = fine
        out.sort(key=lambda o: -o.q)
        return out[:want]

    def _fit(self, img, T, c, A, model):
        """The fine match of one start, or None where it ran away."""
        for m in (model, "translation"):
            r_ = kernels.lk_refine(img, T, c, A, m, weights=self._window(T.shape[1], T.shape[0]), max_shift=6.0,
                                   max_iter=ITERATIONS, eps=CLOSE)
            if not r_["diverged"]:
                return r_
        return None

    def inside(self, c) -> bool:
        return self.tw / 2 <= c[0] <= self.mo.w - self.tw / 2 and self.th / 2 <= c[1] <= self.mo.h - self.th / 2

    # ------------------------------------------------------------------ follow
    def _stop(self) -> bool:
        return self.cancel is not None and self.cancel()

    def follow(self, start: int, xy, end: int, tell=None) -> SureTrack:
        """One way: from ``start`` to ``end`` (either side), the best path through the places."""
        d = 1 if end >= start else -1
        first = self._take(start, xy)
        out = SureTrack([start], [np.asarray(xy, float)], [1.0])
        if first is None:
            out.stopped = "missing frame"
            return out
        states = [Place(np.asarray(xy, float), np.eye(2), 1.0, pattern=first)]
        f = start
        while f != end:
            if self._stop():
                out.stopped = "stopped"
                break
            g = f + d
            if not self.mo.has(f, d):
                out.stopped = "missing frame"
                break
            found: list[Place] = []
            for s in states:
                move = self.mo.at(f, d, s.c)[0]
                J = self.mo.stretch(f, d, s.c)
                at, A = s.c + move, J @ s.A
                if not self.inside(at) or (self.masks is not None and self.masks.covered(g, at[0], at[1])):
                    continue
                got = self.look(g, s.pattern, at, A)
                if (not got or got[0].q < GOOD) and s.q >= self.keep and s.pattern.frame != f:
                    # the first pattern no longer fits well: try how the feature looked a moment ago
                    p2 = self._take(f, s.c)
                    if p2 is not None:
                        alt = self.look(g, p2, at, J)
                        if alt and (not got or alt[0].q > got[0].q + 0.03):
                            got = alt
                for o in got:
                    off = float(np.hypot(*(o.c - at)))
                    o.prev = s
                    o.cost = s.cost + (1.0 - o.q) + 0.004 * max(0.0, off - 2.0)
                    found.append(o)
            found = [o for o in found if o.q >= self.keep and self.inside(o.c)]
            if not found:
                out.stopped = "left the frame" if not any(
                    self.inside(s.c + self.mo.at(f, d, s.c)[0]) for s in states) else "lost the feature"
                break
            found.sort(key=lambda o: o.cost)
            keep: list[Place] = []
            for o in found:
                if all(np.hypot(*(o.c - k.c)) > 1.0 for k in keep):
                    keep.append(o)
                if len(keep) >= self.paths:
                    break
            states = keep
            f = g
            if tell is not None:
                tell(f, keep[0].c, keep[0].q)
        best = min(states, key=lambda o: o.cost)
        chain = []
        while best is not None:
            chain.append(best)
            best = best.prev
        chain.reverse()
        out.frames = [start + d * k for k in range(len(chain))]
        out.xy = [p.c for p in chain]
        out.quality = [p.q for p in chain]
        return out

    def there_and_back(self, start: int, xy, end: int, tell=None) -> SureTrack:
        """``follow``, checked by following the feature back from where it ended."""
        there = self.follow(start, xy, end, tell)
        while len(there.frames) > 1:
            back = self.follow(there.frames[-1], there.xy[-1], start).as_dict()
            if self._stop():                 # half a way back says nothing
                return there
            off = [np.hypot(*(back[f][0] - p)) if f in back else np.inf for f, p in zip(there.frames, there.xy)]
            if off[0] <= AGREE:
                return there
            # the two ways part where the track slipped: keep what lies before
            bad = [k for k, v in enumerate(off) if v > AGREE]
            cut = bad[-1]
            there = SureTrack(there.frames[:cut + 1], there.xy[:cut + 1], there.quality[:cut + 1],
                              f"slipped at frame {there.frames[min(cut + 1, len(there.frames) - 1)]}")
            if cut == 0:
                break
            # one more look at the shorter piece, at most
            back = self.follow(there.frames[-1], there.xy[-1], start).as_dict()
            if self._stop():
                return there
            off = [np.hypot(*(back[f][0] - p)) if f in back else np.inf for f, p in zip(there.frames, there.xy)]
            good = 0
            while good < len(off) and off[good] <= AGREE:
                good += 1
            return SureTrack(there.frames[:max(good, 1)], there.xy[:max(good, 1)], there.quality[:max(good, 1)],
                             there.stopped)
        return there

    def track(self, frame: int, xy, first: int, last: int, check: bool = True) -> SureTrack:
        """Both ways from ``frame``."""
        go = self.there_and_back if check else self.follow
        a = go(frame, xy, last) if last > frame else SureTrack([frame], [np.asarray(xy, float)], [1.0])
        b = go(frame, xy, first) if first < frame else SureTrack([frame], [np.asarray(xy, float)], [1.0])
        return SureTrack(b.frames[:0:-1] + a.frames, b.xy[:0:-1] + a.xy, b.quality[:0:-1] + a.quality,
                         "; ".join(s for s in (b.stopped, a.stopped) if s))


# ---------------------------------------------------------------------- shutter

def find_shutter(pictures: Pictures, motion: PictureMotion, frames, samples: int = 160) -> float:
    """The exposure as a share of a frame: the one that makes neighbouring frames look most
    alike once each is blurred like the other. 0 when the plate has no motion blur."""
    import cv2

    frames = [f for f in frames if motion.has(f, 1) and motion.has(f + 1, 1)]
    if not frames:
        return 0.0
    motion.shutter = 1.0
    cand = []
    for f in frames[::max(1, len(frames) // 12)]:
        g = pictures.small8(f)
        pts = cv2.goodFeaturesToTrack(g, 60, 0.02, 60, blockSize=9)
        for x, y in ([] if pts is None else pts.reshape(-1, 2)):
            xy = np.array([x + 0.5, y + 0.5])
            if not (90 < x < motion.w - 90 and 90 < y < motion.h - 90):
                continue
            to = xy + motion.at(f, 1, xy)[0]
            if not (90 < to[0] < motion.w - 90 and 90 < to[1] < motion.h - 90):
                continue
            cand.append((float(np.hypot(*(motion.speed(f, xy) - motion.speed(f + 1, to)))), f, xy, to))
    cand.sort(key=lambda t: -t[0])
    cand = cand[:samples]
    if len(cand) < 12 or cand[len(cand) // 2][0] < 1.5:
        motion.shutter = 0.0                 # the blur hardly changes: nothing to undo
        return 0.0
    t = SureTracker(pictures, motion, (25, 25), paths=1)
    scores = []
    for s in SHUTTERS:
        motion.shutter = float(s)

        def one(c):
            _d, f, xy, to = c
            p = t._take(f, xy)
            got = t.look(f + 1, p, to, motion.stretch(f, 1, xy), reach=6, want=1) if p is not None else []
            return got[0].q if got else 0.0

        with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as ex:
            scores.append(float(np.mean(list(ex.map(one, cand)))))
    k = int(np.argmax(scores))
    best = float(SHUTTERS[k])
    if 0 < k < len(scores) - 1:
        a, b, c = scores[k - 1], scores[k], scores[k + 1]
        if a - 2 * b + c < 0:
            best += 0.1 * 0.5 * (a - c) / (a - 2 * b + c)
    if scores[k] < scores[0] + 0.004:
        best = 0.0
    motion.shutter = float(np.clip(best, 0.0, 1.0))
    return motion.shutter
