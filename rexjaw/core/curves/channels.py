"""Every animated value in a project as one kind of thing: a channel.

A channel is (node id, channel name). Names follow docs/CONVENTIONS.md, plus
families the graph editor shows for points and lenses:

* ``2d:x:<camera_id>`` and ``2d:y:<camera_id>``: x and y of
  ``Point.tracks[camera_id]`` (plate pixels). Editing writes a ``SetTrack``
  (through the tracking team's ``track_edit_cmds`` so the quality curve is
  trimmed and the weight curve re-baked).
* ``err:<camera_id>``: ``Point.errors[camera_id]``, the per-frame solve error.
  Read-only (the solver writes it).
* ``quality:<camera_id>``: the tracker's match quality (a ``Point.curves``
  entry written by the tracking tools). Read-only here.
* ``weight:<camera_id>``: the point's resulting solver weight per frame on
  that camera (static or animated, see track/weights.py). Read-only.
* ``wkey:<camera_id>``: the keyframed weight curve (0..100) used when the
  point's "keyframed curve" weighting is on. Editable.
* ``raw:<channel>`` on a camera / object: the unfiltered solve the post
  filter starts from (solve/postfilter.py). Read-only.
* ``global:<channel>`` on an object point group: its motion in world space
  (its parent groups and pivot applied), the Curve Editor's Show Curves in
  Global Space. Derived and read-only.
* ``dyn:<param>`` on a lens: the value a dynamic distortion table
  (``Lens.dynamic[param]``) gives at each frame's focal and focus. Derived and
  read-only; "Bake" turns it into an editable ``dist:<param>`` curve.

Everything else is a ``Node.curves`` entry (``tx``, ``focal``, ``focal_mm``,
``dist:<param>``, ``weight`` ...), written with ``SetCurve``.

Locks: a channel is locked when its name is in ``Node.locked``, except that a
2D track is locked as a whole with ``"track2d"`` in ``Point.locked`` (the
tracking team's convention); both ``2d:x`` and ``2d:y`` of every camera follow
that one lock.

Channel data is held as ``ChannelData`` while editing. ``build_commands()``
turns changed channels into undo commands and refuses locked and read-only
channels, so no tool can change a locked channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from rexjaw.core.commands import Command, SetCurve, SetTrack
from rexjaw.core.scene import Camera, Curve, Lens, Node, Point, PointGroup, Project, Track2D

TRACK = "2d:"
ERROR = "err:"
QUALITY = "quality:"
DYNAMIC = "dyn:"
WEIGHT = "weight:"
WKEY = "wkey:"
RAW = "raw:"
GLOBAL = "global:"
TRACK_LOCK = "track2d"
READONLY_KINDS = ("error", "quality", "dynamic", "weight", "raw", "global")
CAMERA_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz", "focal", "focus_m")
GROUP_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
LENS_CHANNELS = ("focal_mm", "focus_m")
NEW_CURVE_INTERP = "spline"  # a curve created by inserting the first key

# Axis colours (x red, y green, z blue), then a palette for everything else.
AXIS_COLORS = {"x": "#e5534b", "y": "#57ab5a", "z": "#539bf5"}
OTHER_COLORS = ("#e8a33d", "#c678dd", "#56d4dd", "#d4d456", "#f69d50", "#b083f0", "#6cb6ff", "#e275ad")
FOCAL_COLOR = "#e8a33d"


def track_channel(axis: str, camera_id: str) -> str:
    return f"{TRACK}{axis}:{camera_id}"


def error_channel(camera_id: str) -> str:
    return f"{ERROR}{camera_id}"


def channel_kind(channel: str) -> str:
    """"track", "error", "quality", "dynamic" or "curve"."""
    if channel.startswith(TRACK):
        return "track"
    if channel.startswith(ERROR):
        return "error"
    if channel.startswith(QUALITY):
        return "quality"
    if channel.startswith(DYNAMIC):
        return "dynamic"
    if channel.startswith(WEIGHT):
        return "weight"
    if channel.startswith(RAW):
        return "raw"
    if channel.startswith(GLOBAL):
        return "global"
    return "curve"


def lock_name(channel: str) -> str:
    """Name stored in Node.locked for a channel."""
    return TRACK_LOCK if channel.startswith(TRACK) else channel


def track_parts(channel: str) -> tuple[str, str]:
    """(axis, camera id) of a 2d: channel."""
    _, axis, cam = channel.split(":", 2)
    return axis, cam


def axis_of(channel: str) -> str:
    """"x", "y", "z" or "" for colouring."""
    if channel.startswith(TRACK):
        return track_parts(channel)[0]
    if len(channel) == 2 and channel[0] in "tr" and channel[1] in "xyz":
        return channel[1]
    return ""


def channel_color(channel: str) -> str:
    ax = axis_of(channel)
    if ax:
        return AXIS_COLORS[ax]
    if channel in ("focal", "focal_mm"):
        return FOCAL_COLOR
    if channel.startswith(ERROR):
        return "#f47067"
    if channel.startswith(QUALITY):
        return "#8ddb8c"
    if channel.startswith(RAW):
        return "#8e9196"
    h = sum(ord(c) * (i + 1) for i, c in enumerate(channel))
    return OTHER_COLORS[h % len(OTHER_COLORS)]


@dataclass(frozen=True)
class ChannelRef:
    node_id: str
    channel: str

    @property
    def kind(self) -> str:
        return channel_kind(self.channel)

    @property
    def readonly(self) -> bool:
        return self.kind in READONLY_KINDS


@dataclass
class ChannelData:
    """Keys of one channel. For curves valid is all True and keyed all False.
    For tracks every tracked frame is one key."""

    frames: np.ndarray
    values: np.ndarray
    valid: np.ndarray = None  # type: ignore[assignment]
    keyed: np.ndarray = None  # type: ignore[assignment]
    tangents: np.ndarray | None = None
    slopes: np.ndarray | None = None
    interp: str = "linear"
    is_track: bool = False

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, np.int32).reshape(-1)
        self.values = np.asarray(self.values, np.float64).reshape(-1)
        n = len(self.frames)
        self.valid = np.ones(n, bool) if self.valid is None else np.asarray(self.valid, bool).reshape(-1)
        self.keyed = np.zeros(n, bool) if self.keyed is None else np.asarray(self.keyed, bool).reshape(-1)
        if self.tangents is not None:
            self.tangents = np.asarray(self.tangents, np.int8).reshape(-1)
        if self.slopes is not None:
            self.slopes = np.asarray(self.slopes, np.float64).reshape(-1, 2)

    def __len__(self) -> int:
        return len(self.frames)

    def copy(self) -> "ChannelData":
        return ChannelData(self.frames.copy(), self.values.copy(), self.valid.copy(), self.keyed.copy(),
                           None if self.tangents is None else self.tangents.copy(),
                           None if self.slopes is None else self.slopes.copy(),
                           self.interp, self.is_track)

    def same(self, other: "ChannelData") -> bool:
        return (np.array_equal(self.frames, other.frames) and np.array_equal(self.values, other.values)
                and np.array_equal(self.valid, other.valid) and np.array_equal(self.keyed, other.keyed)
                and self.interp == other.interp
                and _same_opt(self.tangents, other.tangents) and _same_opt(self.slopes, other.slopes))

    def full_tangents(self) -> np.ndarray:
        return np.zeros(len(self), np.int8) if self.tangents is None else self.tangents

    def full_slopes(self) -> np.ndarray:
        return np.full((len(self), 2), np.nan) if self.slopes is None else self.slopes

    def to_curve(self) -> Curve:
        t, s = self.tangents, self.slopes
        if t is not None and not t.any() and (s is None or not np.isfinite(s).any()):
            t = s = None  # all automatic: store the plain curve
        return Curve(self.frames, self.values, self.interp, t, s)

    def evaluate(self, x) -> np.ndarray:
        """Values at frames x. Tracks interpolate linearly between valid
        samples and give NaN outside them or across gaps."""
        x = np.atleast_1d(np.asarray(x, np.float64))
        if len(self) == 0:
            return np.full(x.shape, np.nan)
        if not self.is_track:
            return np.atleast_1d(self.to_curve().evaluate(x))
        f = self.frames[self.valid].astype(np.float64)
        v = self.values[self.valid]
        if len(f) == 0:
            return np.full(x.shape, np.nan)
        out = np.interp(x, f, v)
        ii = np.clip(np.searchsorted(f, x, side="right") - 1, 0, len(f) - 1)
        nxt = np.clip(ii + 1, 0, len(f) - 1)
        gap = (f[nxt] - f[ii] > 1) & (x > f[ii])
        out[(x < f[0]) | (x > f[-1]) | gap] = np.nan
        return out


def _same_opt(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


# ------------------------------------------------------------------- discovery


def node_channels(project: Project, node: Node) -> list[str]:
    """Channels the graph editor offers on a node: the conventional ones for
    its kind plus any other curve it already has."""
    out: list[str] = []
    if isinstance(node, Camera):
        out += CAMERA_CHANNELS
    elif isinstance(node, PointGroup):
        if node.kind != "camera":
            out += GROUP_CHANNELS
    elif isinstance(node, Lens):
        out += LENS_CHANNELS
        out += [f"dist:{k}" for k in sorted(node.distortion)]
        out += [f"{DYNAMIC}{k}" for k in sorted(node.dynamic)]
    elif isinstance(node, Point):
        known = [c.id for c in project.cameras if c.id in node.tracks]
        known += [c for c in node.tracks if c not in known]
        for cam_id in known:
            out += [track_channel("x", cam_id), track_channel("y", cam_id)]
        for cam_id in known:
            out += [f"{WEIGHT}{cam_id}", f"{WKEY}{cam_id}"]
        out += [error_channel(c) for c in node.errors]
    for ch in sorted(node.curves):
        if ch not in out:
            out.append(ch)
    return out


def channel_name(project: Project, channel: str) -> str:
    """Short display name of a channel (camera names instead of ids)."""
    if channel.startswith(TRACK):
        axis, cam = track_parts(channel)
        c = project.try_find(cam)
        return f"{axis} ({c.name if c else cam})"
    if channel.startswith(RAW):
        return f"{channel[len(RAW):]} (raw solve)"
    if channel.startswith(GLOBAL):
        return f"{channel[len(GLOBAL):]} (global)"
    for prefix, word in ((ERROR, "error"), (QUALITY, "quality"), (WEIGHT, "weight"), (WKEY, "weight keys")):
        if channel.startswith(prefix):
            c = project.try_find(channel[len(prefix):])
            return f"{word} ({c.name if c else '?'})"
    if channel.startswith(DYNAMIC):
        return f"{channel[len(DYNAMIC):]} (dynamic)"
    return channel


def channel_label(project: Project, ref: ChannelRef) -> str:
    node = project.try_find(ref.node_id)
    return f"{node.name if node else '?'} {channel_name(project, ref.channel)}"


# ------------------------------------------------------------------ read/write


def is_locked(project: Project, ref: ChannelRef) -> bool:
    node = project.try_find(ref.node_id)
    return node is not None and lock_name(ref.channel) in node.locked


def is_writable(project: Project, ref: ChannelRef) -> bool:
    return project.try_find(ref.node_id) is not None and not ref.readonly and not is_locked(project, ref)


def read(project: Project, ref: ChannelRef) -> ChannelData | None:
    """Current keys of a channel, or None when it has no data yet."""
    node = project.try_find(ref.node_id)
    if node is None:
        return None
    k = ref.kind
    if k == "track":
        axis, cam = track_parts(ref.channel)
        trk = getattr(node, "tracks", {}).get(cam)
        if trk is None:
            return None
        return ChannelData(trk.frames, trk.xy[:, 0 if axis == "x" else 1], trk.valid, trk.keyed, is_track=True)
    if k == "dynamic":
        return _dynamic_data(project, node, ref.channel[len(DYNAMIC):])
    if k == "weight":
        return _weight_data(project, node, ref.channel[len(WEIGHT):])
    if k == "global":
        return _global_data(project, node, ref.channel[len(GLOBAL):])
    if k == "error":
        c = getattr(node, "errors", {}).get(ref.channel[len(ERROR):])
    else:
        c = node.curves.get(ref.channel)
    if c is None:
        return None
    return ChannelData(c.frames, c.values, tangents=c.tangents, slopes=c.slopes, interp=c.interp)


def _global_data(project: Project, group: Node, ch: str) -> ChannelData | None:
    """World-space tx..rz of an object group at the frames of its curves."""
    if not isinstance(group, PointGroup) or ch not in GROUP_CHANNELS:
        return None
    frames = sorted({int(f) for c in GROUP_CHANNELS for f in getattr(group.curves.get(c), "frames", [])})
    if not frames:
        return None
    from rexjaw.core.solve import transforms as T

    k = GROUP_CHANNELS.index(ch)
    vals = []
    for f in frames:
        try:
            M = T.group_to_world(project, group, float(f)) @ T.pivot_frame(group)
        except ValueError:
            return None
        if k < 3:
            vals.append(float(M[k, 3]))
        else:
            R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
            vals.append(float(T.matrix_to_euler(R, group.rotation_order)[k - 3]))
    if k >= 3:
        vals = list(np.degrees(np.unwrap(np.radians(vals))))
    return ChannelData(np.asarray(frames), np.asarray(vals), interp="linear")


def _weight_data(project: Project, point: Node, cam_id: str) -> ChannelData | None:
    if not isinstance(point, Point) or cam_id not in point.tracks:
        return None
    from rexjaw.core.track.weights import track_weights

    cam = project.try_find(cam_id)
    size = (cam.width, cam.height) if isinstance(cam, Camera) and cam.width and cam.height else None
    fr, w = track_weights(point, cam_id, size)
    if not len(fr):
        return None
    return ChannelData(fr, w, interp="linear")


def lens_frame_range(project: Project, lens: Node) -> tuple[Camera | None, int, int]:
    """First camera using a lens and the frame range of all cameras using it."""
    cams = [c for c in project.cameras if c.lens_id == lens.id]
    if not cams:
        return None, 1, 100
    return cams[0], min(c.first_frame for c in cams), max(c.last_frame for c in cams)


def _dynamic_data(project: Project, lens: Node, param: str) -> ChannelData | None:
    if not isinstance(lens, Lens) or param not in lens.dynamic:
        return None
    from rexjaw.core.lens import focal_at, focus_at
    from rexjaw.core.lens.dynamic import evaluate_table

    cam, first, last = lens_frame_range(project, lens)
    frames = np.arange(first, last + 1)
    vals = np.empty(len(frames))
    for i, f in enumerate(frames):
        try:
            vals[i] = evaluate_table(lens.dynamic[param], focal_at(cam, lens, f), focus_at(cam, lens, f))
        except (KeyError, ValueError, TypeError):
            vals[i] = np.nan
    ok = np.isfinite(vals)
    return ChannelData(frames[ok], vals[ok], interp="linear")


def static_value(project: Project, ref: ChannelRef, frame: float) -> float:
    """Value a channel has where there are no keys (first key of a new curve)."""
    node = project.try_find(ref.node_id)
    ch = ref.channel
    if node is None:
        return 0.0
    if ch.startswith("dist:") and isinstance(node, Lens):
        from rexjaw.core.lens import lens_params

        cam, _, _ = lens_frame_range(project, node)
        try:
            return float(lens_params(node, frame, cam).get(ch[5:], node.distortion.get(ch[5:], 0.0)))
        except (KeyError, ValueError):
            return float(node.distortion.get(ch[5:], 0.0))
    if ch == "focal" and isinstance(node, Camera):
        lens = project.try_find(node.lens_id)
        return float(lens.value("focal_mm", frame)) if isinstance(lens, Lens) else 35.0
    if ch == "focus_m" and isinstance(node, Camera):
        lens = project.try_find(node.lens_id)
        return float(lens.value("focus_m", frame)) if isinstance(lens, Lens) else 10.0
    if ch.startswith(WKEY) and isinstance(node, Point):
        from rexjaw.core.track.weights import static_weight

        return static_weight(node, ch[len(WKEY):])
    try:
        return float(node.value(ch, frame))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def empty_data(ref: ChannelRef) -> ChannelData:
    """Empty key set to insert the first key into."""
    if ref.kind == "track":
        return ChannelData([], [], is_track=True)
    return ChannelData([], [], interp=NEW_CURVE_INTERP)


@dataclass
class CommitResult:
    commands: list[Command] = field(default_factory=list)
    changed: list[ChannelRef] = field(default_factory=list)
    skipped: list[ChannelRef] = field(default_factory=list)   # locked or read-only


def build_commands(project: Project, changes: dict[ChannelRef, ChannelData]) -> CommitResult:
    """Undo commands for changed channels. Locked and read-only channels are
    skipped (reported in ``skipped``); unchanged ones are left out."""
    res = CommitResult()
    tracks: dict[tuple[str, str], dict[str, ChannelData]] = {}
    for ref, data in changes.items():
        if not is_writable(project, ref):
            res.skipped.append(ref)
            continue
        if ref.kind == "track":
            axis, cam = track_parts(ref.channel)
            tracks.setdefault((ref.node_id, cam), {})[axis] = data
            continue
        old = read(project, ref)
        if old is not None and old.same(data):
            continue
        if old is None and not len(data):
            continue
        res.commands.append(SetCurve(ref.node_id, ref.channel, data.to_curve() if len(data) else None))
        res.changed.append(ref)
    for (pid, cam), axes in tracks.items():
        point = project.find(pid)
        old = point.tracks.get(cam)
        new = _merge_track(old, axes)
        if new is None or (old is not None and new == old):
            continue
        res.commands.extend(_track_cmds(project, point, cam, new))
        res.changed.extend(ChannelRef(pid, track_channel(a, cam)) for a in axes)
    return res


def _track_cmds(project: Project, point: Point, cam: str, track: Track2D) -> list[Command]:
    """SetTrack, plus the tracking team's quality trim and weight re-bake."""
    try:
        from rexjaw.core.track.data import quality_channel, track_edit_cmds
    except ImportError:  # tracking package missing: plain SetTrack
        return [SetTrack(point.id, cam, track if len(track.frames) else None, "Edit 2D track")]
    q = point.curves.get(quality_channel(cam))
    return track_edit_cmds(project, point, cam, track, q.copy() if q is not None else None, "Edit 2D track")


def _lookup(frames: np.ndarray, src_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index into src, hit mask) for each frame."""
    if not len(src_frames):
        return np.zeros(len(frames), int), np.zeros(len(frames), bool)
    idx = np.clip(np.searchsorted(src_frames, frames), 0, len(src_frames) - 1)
    return idx, src_frames[idx] == frames


def _merge_track(old: Track2D | None, axes: dict[str, ChannelData]) -> Track2D | None:
    """New Track2D from edited x and/or y key sets. An axis not handed in keeps
    its old values (interpolated on frames that are new)."""
    sets = list(axes.values())
    if not sets:
        return None
    frames = sets[0].frames
    for d in sets[1:]:
        if not np.array_equal(d.frames, frames):
            frames = np.union1d(frames, d.frames).astype(np.int32)
    n = len(frames)
    xy = np.zeros((n, 2))
    for i, a in enumerate("xy"):
        d = axes.get(a)
        if d is not None:
            src_f, src_v = d.frames, d.values
        elif old is not None:
            src_f, src_v = old.frames, old.xy[:, i]
        else:
            src_f, src_v = np.zeros(0, np.int32), np.zeros(0)
        idx, hit = _lookup(frames, src_f)
        xy[hit, i] = src_v[idx[hit]]
        if (~hit).any() and len(src_f):
            xy[~hit, i] = np.interp(frames[~hit], src_f, src_v)
    valid = np.ones(n, bool)
    keyed = np.zeros(n, bool)
    if old is not None:
        idx, hit = _lookup(frames, old.frames)
        valid[hit] = old.valid[idx[hit]]
        keyed[hit] = old.keyed[idx[hit]]
    for d in sets:  # edited flags win over the old ones
        idx, hit = _lookup(frames, d.frames)
        valid[hit] = d.valid[idx[hit]]
        keyed[hit] = d.keyed[idx[hit]]
    return Track2D(frames, xy, valid, keyed)


def commit(session, changes: dict[ChannelRef, ChannelData], label: str) -> CommitResult:
    """Write changed channels as one undo step. Returns what changed and what
    was skipped because it is locked or read-only."""
    res = build_commands(session.project, changes)
    if res.commands:
        session.batch(label, res.commands)
    return res


def set_lock(session, refs: Iterable[ChannelRef], locked: bool, label: str = "") -> int:
    """Lock or unlock channels as one undo step. Returns how many lock names changed."""
    from rexjaw.core.commands import Macro, SetLocked

    by_node: dict[str, list[str]] = {}
    for r in refs:
        node = session.project.try_find(r.node_id)
        if node is None or r.readonly:
            continue
        name = lock_name(r.channel)
        if (name in node.locked) != locked and name not in by_node.get(r.node_id, []):
            by_node.setdefault(r.node_id, []).append(name)
    n = sum(len(c) for c in by_node.values())
    if n:
        cmds = [SetLocked(nid, chs, locked) for nid, chs in by_node.items()]
        session.run(Macro(label or f"{'Lock' if locked else 'Unlock'} {n} channel{'s' if n != 1 else ''}", cmds))
    return n
