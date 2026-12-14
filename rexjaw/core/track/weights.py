"""Point weights per camera, static or animated (as 3DE's point weighting).

Every point has weight settings for each camera it is tracked in, stored in
``Point.weighting[camera_id]`` (a JSON-safe dict, see ``WeightSettings``). A
camera without an entry uses the defaults with the point's own ``weight``
(old projects: the point weight applies on every camera).

The solver weight of a point's 2D position on a frame is

    base x timeline x position x automatic, clipped to 0..100

* base: the keyframed weight curve ``Point.curves["wkey:<camera_id>"]``
  (values 0..100) when "curve" is on and the curve has keys, else the static
  ``weight`` (0..100, default 1). The curve replaces the static weight.
* timeline blending: fade in over ``fade_in`` frames at the start and fade
  out over ``fade_out`` frames at the end of every valid run of frames.
* position blending: fades to 0 over the outer ``border`` % of the image
  width / height.
* automatic: from the tracker's match quality (``quality:<camera_id>``):
  0 below ``min_quality``, 1 at quality 1, linear in between.

Each of curve / timeline / position / automatic is switched on per point and
camera; all are off for new points. Weight 0 leaves a frame out of the solve.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from rexjaw.core.commands import Command, SetData
from rexjaw.core.scene import Curve, Point, Track2D

MAX_WEIGHT = 100.0


def key_channel(camera_id: str) -> str:
    """The keyframed weight curve of a point on one camera (values 0..100)."""
    return f"wkey:{camera_id}"


@dataclass
class WeightSettings:
    weight: float = 1.0          # static weight 0..100
    curve: bool = False          # use the keyframed curve wkey:<camera> instead of the static weight
    timeline: bool = False       # timeline blending (fade in / out at the run ends)
    fade_in: int = 5
    fade_out: int = 5
    position: bool = False       # position blending near the image border
    border: float = 10.0         # % of the image width / height
    auto: bool = False           # automatic weight from the match quality
    min_quality: float = 0.6

    def validated(self) -> "WeightSettings":
        s = replace(self)
        s.weight = float(min(MAX_WEIGHT, max(0.0, float(s.weight))))
        s.fade_in, s.fade_out = int(max(0, int(s.fade_in))), int(max(0, int(s.fade_out)))
        s.border = float(min(50.0, max(0.0, float(s.border))))
        s.min_quality = float(min(0.999, max(0.0, float(s.min_quality))))
        for b in ("curve", "timeline", "position", "auto"):
            setattr(s, b, bool(getattr(s, b)))
        return s

    def animated(self) -> bool:
        return self.curve or self.timeline or self.position or self.auto


_NAMES = {f.name for f in fields(WeightSettings)}


def settings(point: Point, camera_id: str) -> WeightSettings:
    """Weight settings of a point on a camera (defaults + the point weight when unset)."""
    d = getattr(point, "weighting", {}).get(camera_id)
    if d is None:
        return WeightSettings(weight=float(point.weight)).validated()
    return WeightSettings(**{k: v for k, v in d.items() if k in _NAMES}).validated()


def settings_cmds(point: Point, camera_ids, **changes) -> list[Command]:
    """One SetData changing the weight settings of a point on some cameras."""
    bad = set(changes) - _NAMES
    if bad:
        raise KeyError(f"no weight setting {sorted(bad)}")
    new = dict(getattr(point, "weighting", {}))
    for cid in camera_ids:
        s = replace(settings(point, cid), **changes).validated()
        new[cid] = asdict(s)
    if new == getattr(point, "weighting", {}):
        return []
    return [SetData(point.id, "weighting", new, "Set point weight")]


def static_weight(point: Point, camera_id: str) -> float:
    return settings(point, camera_id).weight


def excluded(point: Point) -> bool:
    """True when the point cannot count in any solve (passive, or weight 0 on every camera)."""
    if point.passive:
        return True
    cams = list(point.tracks) or [""]
    for cid in cams:
        s = settings(point, cid)
        if s.weight > 0 or s.curve:
            return False
    return True


# ------------------------------------------------------------------ factors


def fade_values(track: Track2D, fade_in: int, fade_out: int) -> np.ndarray:
    """Multiplier 0..1 for every frame of the track (0 on invalid frames).

    A valid run of frames a..b gets min(1, (f - a + 1) / (fade_in + 1),
    (b - f + 1) / (fade_out + 1)), so the weight ramps up over fade_in frames
    and down over fade_out frames. A gap in the frames also ends a run.
    """
    f = track.frames
    out = np.zeros(len(f))
    if len(f) == 0:
        return out
    v = track.valid
    i = 0
    n = len(f)
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and v[j + 1] and f[j + 1] == f[j] + 1:
            j += 1
        a, b = f[i], f[j]
        fr = f[i:j + 1].astype(np.float64)
        w = np.ones(len(fr))
        if fade_in > 0:
            w = np.minimum(w, (fr - a + 1) / (fade_in + 1))
        if fade_out > 0:
            w = np.minimum(w, (b - fr + 1) / (fade_out + 1))
        out[i:j + 1] = w
        i = j + 1
    return out


def weight_curve(track: Track2D, fade_in: int, fade_out: int) -> Curve | None:
    """Dense step curve of fade_values, or None for an empty track."""
    if len(track.frames) == 0:
        return None
    return Curve(track.frames, fade_values(track, fade_in, fade_out), "step")


def border_factor(xy, width: float, height: float, border_pct: float) -> np.ndarray:
    """1 inside, ramping to 0 over the outer border % of the image."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if border_pct <= 0 or width <= 0 or height <= 0:
        return np.ones(len(xy))
    mx, my = width * border_pct / 100.0, height * border_pct / 100.0
    dx = np.minimum(xy[:, 0], width - xy[:, 0]) / mx
    dy = np.minimum(xy[:, 1], height - xy[:, 1]) / my
    return np.clip(np.minimum(dx, dy), 0.0, 1.0)


def quality_factor(q, min_quality: float) -> np.ndarray:
    q = np.asarray(q, np.float64)
    return np.clip((q - min_quality) / max(1.0 - min_quality, 1e-6), 0.0, 1.0)


def frame_weights(point: Point, camera_id: str, frames, xy=None, size=None) -> np.ndarray:
    """Solver weights (0..100) of a point on a camera at frames (all frames of
    its track when they have a valid position; frames without one get 0).

    xy: the 2D positions at those frames (read from the track when None);
    size: (width, height) of the plate, for position blending."""
    frames = np.asarray(frames, np.int64).reshape(-1)
    out = np.zeros(len(frames))
    t = point.tracks.get(camera_id)
    if t is None or point.passive or not len(frames):
        return out
    s = settings(point, camera_id)
    tf = np.asarray(t.frames, np.int64)
    idx = np.searchsorted(tf, frames)
    idx = np.minimum(idx, max(len(tf) - 1, 0))
    on = (len(tf) > 0) & (tf[idx] == frames) if len(tf) else np.zeros(len(frames), bool)
    on &= np.asarray(t.valid, bool)[idx] if len(tf) else False
    if not np.any(on):
        return out
    c = point.curves.get(key_channel(camera_id))
    if s.curve and c is not None and len(c):
        base = np.clip(np.asarray(c.evaluate(frames.astype(np.float64)), np.float64), 0.0, MAX_WEIGHT)
    else:
        base = np.full(len(frames), s.weight)
    w = base
    if s.timeline:
        w = w * fade_values(t, s.fade_in, s.fade_out)[idx]
    if s.position and size is not None:
        pts = np.asarray(t.xy, np.float64)[idx] if xy is None else np.asarray(xy, np.float64).reshape(-1, 2)
        w = w * border_factor(pts, float(size[0]), float(size[1]), s.border)
    if s.auto:
        qc = point.curves.get(f"quality:{camera_id}")
        if qc is not None and len(qc):
            w = w * quality_factor(qc.evaluate(frames.astype(np.float64)), s.min_quality)
    out[on] = np.clip(w[on], 0.0, MAX_WEIGHT)
    return out


def frame_weight(point: Point, camera_id: str, frame: int, size=None) -> float:
    """Solver weight of a point on one frame (0 when it has no valid position)."""
    if point.passive:
        return 0.0
    t = point.tracks.get(camera_id)
    if t is None or t.at(int(frame)) is None:
        return 0.0
    d = getattr(point, "weighting", {}).get(camera_id)
    if d is None or not any(d.get(k) for k in ("curve", "timeline", "position", "auto")):
        # static weight (the views ask this for every point on every frame)
        w = float(point.weight) if d is None else float(d.get("weight", point.weight))
        return float(min(MAX_WEIGHT, max(0.0, w)))
    return float(frame_weights(point, camera_id, [int(frame)], None, size)[0])


def track_weights(point: Point, camera_id: str, size=None) -> tuple[np.ndarray, np.ndarray]:
    """(frames, weights) over a point's whole track on a camera (Curve Editor)."""
    t = point.tracks.get(camera_id)
    if t is None or not len(t.frames):
        return np.zeros(0, np.int64), np.zeros(0)
    fr = np.asarray(t.frames, np.int64)
    return fr, frame_weights(point, camera_id, fr, None, size)
