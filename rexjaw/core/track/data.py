"""Where tracking data lives in the project, and the undoable edits on it.

Layout (all JSON-safe, saved with the project):

* ``Point.tracks[camera_id]``: the 2D track (Track2D: frames, xy, valid, keyed).
* ``Point.curves["quality:<camera_id>"]``: match quality per tracked frame,
  0..1 (zero-mean normalised cross-correlation for pattern and corner
  tracking, a symmetry and contrast score for markers). Keyed frames hold 1.0.
* ``Point.weighting[camera_id]``: the point's weight on that camera, static
  (0..100) or animated (keyed curve ``wkey:<camera_id>``, timeline, position
  and automatic blending). See ``weights``. The fade lengths of the tracking
  settings switch timeline blending on for every camera of the point.
  ``weight:<camera_id>`` is no longer stored: the curve editor shows the
  resulting per-frame weight under that name (read-only).
* ``"track2d"`` in ``Point.locked``: the point is locked. Tracking and the
  2D editing tools leave its tracks alone.
* ``Project.extra["track"]``:

  - ``"defaults"``: tracking settings for points without their own.
  - ``"points"``: ``{point_id: {setting overrides..., "hidden": bool}}``.
  - ``"sets"``: ``{set name: [point ids]}``, the named point sets.
  - ``"masks"``: ``{mask_id: mask}``, occlusion masks (see masks.py).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields
from typing import Any, Iterable

import numpy as np

from rexjaw.core.commands import Command, SetCurve, SetTrack
from rexjaw.core.scene import Curve, Point, Project, Track2D

EXTRA_KEY = "track"
LOCK_CHANNEL = "track2d"

MODES = ("pattern", "marker", "corner")
DEFORMS = ("translation", "similarity", "affine")
TEMPLATE_UPDATES = ("fixed", "every", "drift")
PREDICTIONS = ("none", "velocity", "acceleration")
IMAGE_SOURCES = ("controls", "raw")
TRACK_CHANNELS = ("auto", "luma", "red", "green", "blue")
POLARITIES = ("auto", "bright", "dark")
DIRECTIONS = ("forward", "backward", "both")
BLURS = ("none", "low", "medium", "high")
BLUR_SIGMA = {"none": 0.0, "low": 0.8, "medium": 1.4, "high": 3.0}   # 3x3, 5x5 box-like
KEY_EVERY = 10               # Create Keyframes While Tracking: a keyframe every this many frames


def quality_channel(camera_id: str) -> str:
    return f"quality:{camera_id}"


def weight_channel(camera_id: str) -> str:
    return f"weight:{camera_id}"


@dataclass
class TrackSettings:
    """How one point is tracked. Sizes are full box sizes in plate pixels."""

    mode: str = "pattern"          # pattern | marker | corner
    pattern_w: float = 21.0
    pattern_h: float = 21.0
    search_w: float = 61.0
    search_h: float = 61.0
    angle: float = 0.0             # box rotation, degrees, clockwise on screen
    deform: str = "similarity"     # translation | similarity | affine
    template: str = "fixed"        # fixed | every | drift
    refresh_quality: float = 0.9   # drift: new template when quality drops below
    min_quality: float = 0.6       # stop when quality drops below
    predict: str = "velocity"      # none | velocity | acceleration
    image: str = "controls"        # controls (camera image controls) | raw
    channel: str = "auto"          # auto | luma | red | green | blue
    polarity: str = "auto"         # marker: auto | bright | dark
    max_occlusion: int = 100       # frames a mask may hide the point before it stops
    fade_in: int = 0               # weight fade length at the start of a track
    fade_out: int = 0              # ... and at its end
    direction: str = "forward"     # what Track (T) does for this point
    rgb: tuple = (1.0, 1.0, 1.0)  # channel weights of the tracking image (3DE: 1.000 1.000 1.000)
    blur: str = "medium"           # none | low (3x3) | medium (5x5) | high: blur before matching
    deep: int = 0                  # extra refinement passes per frame
    luma: bool = True              # compensate luminance changes (high-pass the image)
    ref_rotate: bool = True        # the reference pattern may rotate ...
    ref_scale: bool = True         # ... and scale (both off: translation only)
    keys_while: bool = False       # a keyframe every KEY_EVERY tracked frames
    stop_low: bool = True          # stop when quality drops below min_quality
    spline_boxes: bool = True      # draw the tracking boxes with round corners

    def effective_deform(self) -> str:
        if self.deform == "affine":
            return "affine"
        return "similarity" if (self.ref_rotate or self.ref_scale) else "translation"

    def validated(self) -> "TrackSettings":
        s = copy.copy(self)
        for name, choices in (("mode", MODES), ("deform", DEFORMS), ("template", TEMPLATE_UPDATES),
                              ("predict", PREDICTIONS), ("image", IMAGE_SOURCES),
                              ("channel", TRACK_CHANNELS), ("polarity", POLARITIES),
                              ("direction", DIRECTIONS), ("blur", BLURS)):
            if getattr(s, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        s.pattern_w = float(max(5.0, s.pattern_w))
        s.pattern_h = float(max(5.0, s.pattern_h))
        s.search_w = float(max(s.pattern_w + 2, s.search_w))
        s.search_h = float(max(s.pattern_h + 2, s.search_h))
        s.max_occlusion = int(max(0, s.max_occlusion))
        s.fade_in, s.fade_out = int(max(0, s.fade_in)), int(max(0, s.fade_out))
        s.deep = int(min(10, max(0, s.deep)))
        s.rgb = tuple(float(max(0.0, x)) for x in (list(s.rgb) + [0.0, 0.0, 0.0])[:3])
        return s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any], base: "TrackSettings | None" = None) -> "TrackSettings":
        s = copy.copy(base) if base is not None else cls()
        names = {f.name: f.type for f in fields(cls)}
        for k, v in d.items():
            if k in names:
                cur = getattr(s, k)
                setattr(s, k, type(cur)(v))
        return s


SETTING_NAMES = tuple(f.name for f in fields(TrackSettings))

# ------------------------------------------------------------------ extra


def track_extra(project: Project) -> dict[str, Any]:
    """Read-only view of Project.extra["track"] (empty dict when absent)."""
    return project.extra.get(EXTRA_KEY, {})


_MISSING = object()


class SetTrackExtra(Command):
    """Set (or delete, with value None) one entry under Project.extra["track"].

    path is a tuple of keys, e.g. ("points", point_id) or ("sets", "Ground").
    Only that entry is stored for undo, so many of these stay cheap.
    """

    def __init__(self, path: Iterable[str], value: Any, label: str = "Edit tracking data"):
        self.path = tuple(path)
        if not self.path:
            raise ValueError("path must not be empty")
        self.value = copy.deepcopy(value)
        self.old: Any = _MISSING
        self.created = 0        # containers do() created (undo removes them again)
        self.label = label

    def _parent(self, project: Project, create: bool) -> dict | None:
        d = project.extra
        for k in (EXTRA_KEY,) + self.path[:-1]:
            if k not in d:
                if not create:
                    return None
                d[k] = {}
            d = d[k]
        return d

    def _depth_present(self, project: Project) -> int:
        d, n = project.extra, 0
        for k in (EXTRA_KEY,) + self.path[:-1]:
            if not isinstance(d, dict) or k not in d:
                break
            d, n = d[k], n + 1
        return n

    def do(self, project: Project) -> None:
        before = self._depth_present(project)
        parent = self._parent(project, create=self.value is not None)
        self.created = self._depth_present(project) - before
        key = self.path[-1]
        if parent is None:
            self.old = _MISSING
            return
        old = parent.get(key, _MISSING)
        self.old = old if old is _MISSING else copy.deepcopy(old)
        if self.value is None:
            parent.pop(key, None)
        else:
            parent[key] = copy.deepcopy(self.value)

    def undo(self, project: Project) -> None:
        parent = self._parent(project, create=self.old is not _MISSING)
        if parent is None:
            return
        if self.old is _MISSING:
            parent.pop(self.path[-1], None)
        else:
            parent[self.path[-1]] = copy.deepcopy(self.old)
        # Remove the containers do() created, if they are empty again, so the
        # project is exactly as before (no {"track": {"points": {}}} left over).
        keys = (EXTRA_KEY,) + self.path[:-1]
        for n in range(len(keys), len(keys) - self.created, -1):
            d = project.extra
            for k in keys[:n - 1]:
                d = d.get(k, {})
            if isinstance(d.get(keys[n - 1]), dict) and not d[keys[n - 1]]:
                d.pop(keys[n - 1])
            else:
                break


# --------------------------------------------------------------- settings


def default_settings(project: Project) -> TrackSettings:
    return TrackSettings.from_dict(track_extra(project).get("defaults", {}))


def point_overrides(project: Project, point_id: str) -> dict[str, Any]:
    return dict(track_extra(project).get("points", {}).get(point_id, {}))


def settings_for(project: Project, point_id: str) -> TrackSettings:
    return TrackSettings.from_dict(point_overrides(project, point_id), default_settings(project))


def set_point_settings_cmds(project: Project, point_ids: Iterable[str], **values: Any) -> list[Command]:
    """Commands that change tracking settings (or "hidden") on points."""
    probe = TrackSettings.from_dict({k: v for k, v in values.items() if k in SETTING_NAMES})
    probe.validated()
    out: list[Command] = []
    for pid in point_ids:
        d = point_overrides(project, pid)
        for k, v in values.items():
            if k not in SETTING_NAMES and k != "hidden":
                raise KeyError(f"unknown tracking setting {k!r}")
            d[k] = type(getattr(probe, k))(v) if k in SETTING_NAMES else bool(v)
        out.append(SetTrackExtra(("points", pid), d, "Tracking settings"))
    return out


def set_default_settings_cmd(project: Project, **values: Any) -> Command:
    d = default_settings(project).to_dict()
    d.update(values)
    TrackSettings.from_dict(d).validated()
    return SetTrackExtra(("defaults",), TrackSettings.from_dict(d).to_dict(), "Default tracking settings")


def is_hidden(project: Project, point_id: str) -> bool:
    return bool(track_extra(project).get("points", {}).get(point_id, {}).get("hidden", False))


def is_locked(point: Point) -> bool:
    return LOCK_CHANNEL in point.locked


# ------------------------------------------------------------------- sets


def point_sets(project: Project) -> dict[str, list[str]]:
    """Named point sets, with ids of points that no longer exist left out."""
    alive = {p.id for p in project.points()}
    return {k: [i for i in v if i in alive] for k, v in track_extra(project).get("sets", {}).items()}


def set_point_set_cmd(name: str, point_ids: Iterable[str] | None) -> Command:
    """Create/replace a named set, or delete it with None."""
    name = name.strip()
    if not name:
        raise ValueError("a point set needs a name")
    ids = None if point_ids is None else list(dict.fromkeys(point_ids))
    return SetTrackExtra(("sets", name), ids, "Delete point set" if ids is None else "Point set")


# ----------------------------------------------------------------- tracks


def track_of(point: Point, camera_id: str) -> Track2D:
    t = point.tracks.get(camera_id)
    return t.copy() if t is not None else Track2D()


def quality_curve(point: Point, camera_id: str) -> Curve:
    c = point.curves.get(quality_channel(camera_id))
    return c.copy() if c is not None else Curve()


def merge_frames(track: Track2D, frames, xy, valid, keyed) -> Track2D:
    """Track with the given frames written over (or added to) the old ones."""
    frames = np.asarray(frames, np.int32).reshape(-1)
    if len(frames) == 0:
        return track.copy()
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    valid = np.broadcast_to(np.asarray(valid, bool), frames.shape)
    keyed = np.broadcast_to(np.asarray(keyed, bool), frames.shape)
    keep = ~np.isin(track.frames, frames)
    f = np.concatenate([track.frames[keep], frames])
    order = np.argsort(f, kind="stable")
    return Track2D(
        f[order],
        np.concatenate([track.xy[keep], xy])[order],
        np.concatenate([track.valid[keep], valid])[order],
        np.concatenate([track.keyed[keep], keyed])[order],
    )


def remove_frames(track: Track2D, frames) -> Track2D:
    keep = ~np.isin(track.frames, np.asarray(frames, np.int32))
    return Track2D(track.frames[keep], track.xy[keep], track.valid[keep], track.keyed[keep])


def merge_curve(curve: Curve, frames, values, remove=()) -> Curve:
    frames = np.asarray(frames, np.int32).reshape(-1)
    drop = np.concatenate([frames, np.asarray(remove, np.int32).reshape(-1)])
    keep = ~np.isin(curve.frames, drop)
    return Curve(np.concatenate([curve.frames[keep], frames]),
                 np.concatenate([curve.values[keep], np.asarray(values, np.float64).reshape(-1)]),
                 curve.interp)


def track_edit_cmds(project: Project, point: Point, camera_id: str, track: Track2D,
                    quality: Curve | None = None, label: str = "Edit track") -> list[Command]:
    """SetTrack (+ quality curve) for one point. Weights follow the track by
    themselves (track/weights.py), so nothing is baked; a weight curve baked by
    an older version is dropped."""
    cmds: list[Command] = [SetTrack(point.id, camera_id, track if len(track.frames) else None, label)]
    if quality is not None:
        q = quality
        if len(track.frames):
            keep = np.isin(q.frames, track.frames)
            q = Curve(q.frames[keep], q.values[keep], q.interp)
        cmds.append(SetCurve(point.id, quality_channel(camera_id), q if len(q) else None))
    if weight_channel(camera_id) in point.curves:
        cmds.append(SetCurve(point.id, weight_channel(camera_id), None))
    return cmds


def weight_cmds(point: Point, fade_in: int, fade_out: int) -> list[Command]:
    """Timeline weight blending on every camera of a point for new fade lengths
    (switched off when both are 0)."""
    from rexjaw.core.track import weights as W

    out: list[Command] = list(W.settings_cmds(point, list(point.tracks), timeline=bool(fade_in or fade_out),
                                              fade_in=int(fade_in), fade_out=int(fade_out)))
    for cam_id in point.tracks:
        if weight_channel(cam_id) in point.curves:
            out.append(SetCurve(point.id, weight_channel(cam_id), None))
    return out


def set_key_cmds(project: Project, point: Point, camera_id: str, frame: int, xy,
                 label: str = "Key point") -> list[Command]:
    """Place (or move) a keyed position at one frame."""
    t = merge_frames(track_of(point, camera_id), [frame], [xy], True, True)
    q = merge_curve(quality_curve(point, camera_id), [frame], [1.0])
    return track_edit_cmds(project, point, camera_id, t, q, label)


def toggle_key_cmds(project: Project, point: Point, camera_id: str, frame: int) -> list[Command]:
    """Mark a tracked frame as keyed, or a keyed frame as tracked."""
    t = track_of(point, camera_id)
    i = np.searchsorted(t.frames, frame)
    if i >= len(t.frames) or t.frames[i] != frame:
        return []
    t.keyed[i] = not t.keyed[i]
    if t.keyed[i]:
        t.valid[i] = True
    return track_edit_cmds(project, point, camera_id, t, None, "Toggle key")


def set_valid_cmds(project: Project, point: Point, camera_id: str, frames, valid: bool | None,
                   label: str = "Set valid frames") -> list[Command]:
    """Set frames valid/invalid (None toggles each). Frames with no position are skipped."""
    t = track_of(point, camera_id)
    m = np.isin(t.frames, np.asarray(list(frames), np.int32))
    if not m.any():
        return []
    t.valid[m] = ~t.valid[m] if valid is None else bool(valid)
    return track_edit_cmds(project, point, camera_id, t, None, label)


def delete_range_cmds(project: Project, point: Point, camera_id: str, first: int, last: int,
                      keys_too: bool = True, label: str = "Delete track frames") -> list[Command]:
    """Remove tracked frames (and keys, unless keys_too is False) in [first, last]."""
    t = track_of(point, camera_id)
    m = (t.frames >= first) & (t.frames <= last)
    if not keys_too:
        m &= ~t.keyed
    if not m.any():
        return []
    gone = t.frames[m]
    q = merge_curve(quality_curve(point, camera_id), [], [], remove=gone)
    return track_edit_cmds(project, point, camera_id, remove_frames(t, gone), q, label)


def end_track_cmds(project: Project, point: Point, camera_id: str, frame: int) -> list[Command]:
    """Make the frames after `frame` invalid (end the track here)."""
    t = track_of(point, camera_id)
    frames = t.frames[t.frames > frame]
    return set_valid_cmds(project, point, camera_id, frames, False, "End track")


# ------------------------------------------------------------- endframes
#
# 3DE's "endframe" key status: the 2D curve of a point ends on that frame and
# stays switched off until its next keyframe (a "startframe"). Kept per point
# and camera in Project.extra["track"]["endframes"]; tracking runs stop there.

def endframes(project: Project, point_id: str, camera_id: str) -> list[int]:
    """Frames a point's curve is set to end on (sorted)."""
    return sorted(int(f) for f in track_extra(project).get("endframes", {}).get(point_id, {}).get(camera_id, []))


def _set_endframes_cmd(project: Project, point_id: str, camera_id: str, frames, label: str) -> Command:
    cur = dict(track_extra(project).get("endframes", {}).get(point_id, {}))
    frames = sorted({int(f) for f in frames})
    if frames:
        cur[camera_id] = frames
    else:
        cur.pop(camera_id, None)
    return SetTrackExtra(("endframes", point_id), cur or None, label)


def is_switched_off(project: Project, point_id: str, camera_id: str, track: Track2D, frame: int) -> bool:
    """True on the frames after an endframe, up to the next keyframe."""
    ends = [e for e in endframes(project, point_id, camera_id) if e < frame]
    if not ends:
        return False
    e = ends[-1]
    keys = track.frames[track.keyed & track.valid]
    return not bool(((keys > e) & (keys <= frame)).any())


def toggle_endframe_cmds(project: Project, point: Point, camera_id: str, frame: int,
                         xy=None, unkey: bool = False) -> tuple[list[Command], str]:
    """End Point / Toggle Endframe: make `frame` the point's endframe (a key at
    its position there, the frames after it switched off up to the next key),
    or, when it already is one, undo that. xy: the position to key when the
    curve has none on the frame. Returns (commands, "set" | "removed" | "")."""
    t = track_of(point, camera_id)
    ends = endframes(project, point.id, camera_id)
    later_keys = t.frames[t.keyed & t.valid & (t.frames > frame)]
    stop = int(later_keys.min()) if len(later_keys) else None
    span = (t.frames > frame) & (True if stop is None else (t.frames < stop))
    if frame in ends:
        cmds = [_set_endframes_cmd(project, point.id, camera_id, [e for e in ends if e != frame],
                                   "Remove endframe")]
        t2 = t.copy()
        t2.valid[span] = True
        if unkey:                                   # Remove Keyframe on an endframe: no key left
            t2.keyed[t2.frames == frame] = False
        cmds += track_edit_cmds(project, point, camera_id, t2, None, "Remove endframe")
        return cmds, "removed"
    here = t.at(frame)
    if here is None:
        if xy is None:
            return [], ""
        here = (float(xy[0]), float(xy[1]))
    t2 = merge_frames(t, [frame], [here], True, True)
    span2 = (t2.frames > frame) & (True if stop is None else (t2.frames < stop))
    t2.valid[span2] = False
    q = merge_curve(quality_curve(point, camera_id), [frame], [1.0])
    cmds = [_set_endframes_cmd(project, point.id, camera_id, ends + [frame], "Set endframe")]
    cmds += track_edit_cmds(project, point, camera_id, t2, q, "Set endframe")
    return cmds, "set"


def interpolate_keys(track: Track2D, first: int | None = None, last: int | None = None,
                     spline: bool = True) -> Track2D:
    """Fill every non-keyed frame between consecutive keys with interpolated positions
    (manual keyframe mode). Interpolated frames are valid and not keyed."""
    k = track.keyed & track.valid
    kf = track.frames[k]
    if len(kf) < 2:
        return track.copy()
    lo = kf[0] if first is None else max(kf[0], first)
    hi = kf[-1] if last is None else min(kf[-1], last)
    frames = np.arange(lo, hi + 1, dtype=np.int32)
    frames = frames[~np.isin(frames, kf)]
    if len(frames) == 0:
        return track.copy()
    interp = "spline" if spline and len(kf) > 2 else "linear"
    kx, ky = track.xy[k, 0], track.xy[k, 1]
    x = Curve(kf, kx, interp).evaluate(frames)
    y = Curve(kf, ky, interp).evaluate(frames)
    return merge_frames(track, frames, np.stack([x, y], 1), True, False)


def target_points(project: Project, ids: Iterable[str]) -> list[Point]:
    """Points among ids (groups expand to their points), in project order."""
    want = set(ids)
    out = []
    for g in project.groups:
        for p in g.points:
            if p.id in want or g.id in want:
                out.append(p)
    return out
