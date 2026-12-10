"""Manual Tracking edit scripts of 3DE, written for RexJaw: Reverse Tracking
Curves, Reel in Points (whole curve or the current frame), Reverse Reel in
Points, Insert Track and Edit 2D Tracks (move, scale, smooth a range).

Every function returns undoable commands; no Qt. Tracks are camera frames,
pixels with the origin top-left (Track2D).
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import AddNode, Command, SetAttr, SetResult, SetTrack
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Point, Track2D
from rexjaw.core.solve import transforms as T

# --------------------------------------------------------------- reverse


def reverse_track(track: Track2D, first: int, last: int) -> Track2D:
    """Time reversed: frame f becomes first + last - f."""
    fr = (first + last) - track.frames
    order = np.argsort(fr, kind="stable")
    return Track2D(fr[order], track.xy[order], track.valid[order], track.keyed[order])


def reverse_cmds(project, points, cam) -> list[Command]:
    """Reverse Tracking Curves: every selected point's 2D track in the camera,
    reversed in time over the camera's frames."""
    out: list[Command] = []
    for p in points:
        t = p.tracks.get(cam.id)
        if t is None or not len(t.frames):
            continue
        out.append(SetTrack(p.id, cam.id, reverse_track(t, int(cam.first_frame), int(cam.last_frame)),
                            "Reverse tracking curves"))
    return out


# --------------------------------------------------------------- reel in


def backprojected(project, point, cam, frames, distort: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(xy, ok) of the point's 3D position seen through the camera at the frames
    (plate pixels, lens distortion applied when `distort`)."""
    group = project.group_of(point.id)
    xy = np.full((len(frames), 2), np.nan)
    ok = np.zeros(len(frames), bool)
    for i, f in enumerate(frames):
        view = xform.camera_view(project, cam, float(f))
        X = xform.point_world(project, point, float(f), group)
        uv, front = view.project(X[None]) if distort else view.project_ideal(X[None])
        if front[0] and np.all(np.isfinite(uv[0])):
            xy[i], ok[i] = uv[0], True
    return xy, ok


def reel_in_track(project, point, cam, frames, distort: bool = True, crop: float = 1.1,
                  tracked_only: bool = False, keep_rest: bool = True) -> Track2D:
    """The point's track with the frames replaced by its backprojection (only
    those frames when not `keep_rest`). Frames outside the plate grown by
    `crop` (1.1 = 10% overscan) are left out."""
    old = point.tracks.get(cam.id) or Track2D()
    frames = np.asarray(sorted(set(int(f) for f in frames)), np.int64)
    if tracked_only:
        frames = frames[np.isin(frames, old.frames[old.valid])]
    xy, ok = backprojected(project, point, cam, frames, distort)
    w, h = cam.width, cam.height
    mx, my = w * (crop - 1) / 2, h * (crop - 1) / 2
    inside = ok & (xy[:, 0] >= -mx) & (xy[:, 0] <= w + mx) & (xy[:, 1] >= -my) & (xy[:, 1] <= h + my)
    keep = ~np.isin(old.frames, frames[inside]) & keep_rest
    fr = np.concatenate([old.frames[keep], frames[inside]])
    pos = np.concatenate([old.xy[keep], xy[inside]])
    val = np.concatenate([old.valid[keep], np.ones(int(inside.sum()), bool)])
    key = np.concatenate([old.keyed[keep], np.zeros(int(inside.sum()), bool)])
    o = np.argsort(fr, kind="stable")
    return Track2D(fr[o], pos[o], val[o], key[o])


def reel_in_cmds(project, points, cam, frames, mode: str = "overwrite", distort: bool = True,
                 crop: float = 1.1, tracked_only: bool = False) -> tuple[list[Command], list[Point]]:
    """Reel in Points: the 2D tracks of calculated points replaced by their
    backprojected 3D positions over `frames` ("overwrite"), or written to new
    points named "<name>_prj3d" ("new"). (commands, new points)."""
    out: list[Command] = []
    new: list[Point] = []
    for p in points:
        if not p.solved:
            continue
        t = reel_in_track(project, p, cam, frames, distort, crop, tracked_only, keep_rest=mode != "new")
        if mode == "new":
            q = Point(name=f"{p.name}_prj3d", color=p.color)
            g = project.group_of(p.id)
            out.append(AddNode(q, g.id))
            out.append(SetTrack(q.id, cam.id, t, "Reel in points"))
            new.append(q)
        else:
            out.append(SetTrack(p.id, cam.id, t, "Reel in points"))
    return out, new


def reverse_reel_in_cmds(project, points, cam, first: int, last: int, distort: bool = True
                         ) -> tuple[list[Command], list[str]]:
    """Reverse Reel in Points: each point's 3D position moved onto its tracked
    rays (kept at its distance from the camera), averaged over the frames, and
    made its exact survey position. (commands, names that could not be done)."""
    out: list[Command] = []
    failed: list[str] = []
    for p in points:
        t = p.tracks.get(cam.id)
        g = project.group_of(p.id)
        acc = []
        for f in range(int(first), int(last) + 1):
            xy = t.at(f) if t is not None else None
            if xy is None:
                continue
            view = xform.camera_view(project, cam, float(f))
            o, d = view.ray(np.asarray([xy]), distorted=distort)
            X = xform.point_world(project, p, float(f), g)
            depth = float(np.dot(X - o[0], d[0]))
            if not np.isfinite(depth) or depth <= 0:
                continue
            W = o[0] + d[0] * depth
            G = T.group_to_world(project, g, float(f)) if g.kind == "object" else np.eye(4)
            acc.append(xform.apply(T.invert(G), W[None])[0])
        if not acc:
            failed.append(p.name)
            continue
        pos = tuple(float(v) for v in np.mean(acc, 0))
        out.append(SetAttr(p.id, "survey_pos", pos))
        if p.survey != "lineup":
            out.append(SetAttr(p.id, "survey", "exact"))
        out += [SetResult(p.id, "pos", pos), SetResult(p.id, "solved", True)]
    return out, failed


# --------------------------------------------------------------- insert


def _valid_at(t: Track2D) -> dict[int, np.ndarray]:
    return {int(f): xy for f, xy, ok in zip(t.frames, t.xy, t.valid) if ok}


def insert_track(target: Track2D, source: Track2D, first: int | None = None, last: int | None = None
                 ) -> Track2D:
    """Insert Track: fill the target's missing frames (all of them, or those in
    first..last) with the source's positions, offset so they join the target:
    in a gap the offset blends from the gap's start to its end; before the
    target's start or after its end it is the offset at that end."""
    tv, sv = _valid_at(target), _valid_at(source)
    if not sv:
        return target.copy()
    lo = min(sv) if first is None else int(first)
    hi = max(sv) if last is None else int(last)
    fill = [f for f in range(lo, hi + 1) if f not in tv and f in sv]
    if not fill:
        return target.copy()
    tf = np.array(sorted(tv), np.int64)

    def offset_at(f):
        return tv[f] - sv[f] if f in sv else None

    rows = []
    for f in fill:
        i = int(np.searchsorted(tf, f))
        before = next((int(b) for b in tf[:i][::-1] if offset_at(int(b)) is not None), None)
        after = next((int(a) for a in tf[i:] if offset_at(int(a)) is not None), None)
        if before is not None and after is not None:
            w = (f - before) / (after - before)
            off = (1 - w) * offset_at(before) + w * offset_at(after)
        elif before is not None:
            off = offset_at(before)
        elif after is not None:
            off = offset_at(after)
        else:
            off = np.zeros(2)
        rows.append((f, sv[f] + off))
    keep = ~np.isin(target.frames, [f for f, _ in rows])
    fr = np.concatenate([target.frames[keep], [f for f, _ in rows]])
    xy = np.concatenate([target.xy[keep], np.array([v for _, v in rows])])
    val = np.concatenate([target.valid[keep], np.ones(len(rows), bool)])
    key = np.concatenate([target.keyed[keep], np.zeros(len(rows), bool)])
    o = np.argsort(fr, kind="stable")
    return Track2D(fr[o], xy[o], val[o], key[o])


# --------------------------------------------------------------- edit tool


def edit_track(track: Track2D, first: int, last: int, dx: float = 0.0, dy: float = 0.0,
               smooth: int = 0, fade: int = 0) -> Track2D:
    """Edit 2D Tracks Tool: in first..last, move the track by (dx, dy) and/or
    smooth it (moving average over 2*smooth+1 frames). `fade` frames on each
    side blend the move in and out so the curve stays continuous."""
    t = track.copy()
    v = t.valid
    if smooth > 0:
        sel = np.nonzero(v & (t.frames >= first) & (t.frames <= last))[0]
        vf, vxy = t.frames[v], t.xy[v]
        for i in sel:
            f = t.frames[i]
            m = np.abs(vf - f) <= smooth
            t.xy[i] = vxy[m].mean(0)
    if dx or dy:
        w = np.zeros(len(t.frames))
        f = t.frames.astype(float)
        w[(f >= first) & (f <= last)] = 1.0
        if fade > 0:
            a = (f >= first - fade) & (f < first)
            w[a] = (f[a] - (first - fade)) / fade
            b = (f > last) & (f <= last + fade)
            w[b] = ((last + fade) - f[b]) / fade
        t.xy = t.xy + np.outer(w * v, (dx, dy))
    return t


# --------------------------------------------------------------- deform track
#
# Buffer Track keeps a copy of the track; Create Key / Import Keys mark frames
# where the artist has put the point right; Deform Track bends the buffered
# curve through those keys (the offset at each key, blended linearly between
# keys; Auto Extend holds the first and last offsets to the ends); Restore
# Track puts the buffered curve back. The buffer and keys live in
# Project.extra["track"]["deform"][point id][camera id].


def _track_dict(t: Track2D) -> dict:
    return {"frames": t.frames.tolist(), "xy": t.xy.tolist(), "valid": t.valid.tolist(),
            "keyed": t.keyed.tolist()}


def _track_from(d: dict) -> Track2D:
    return Track2D(d["frames"], d["xy"], d["valid"], d["keyed"])


def deform_state(project, point_id: str, camera_id: str) -> dict | None:
    from rexjaw.core.track.data import track_extra

    return track_extra(project).get("deform", {}).get(point_id, {}).get(camera_id)


def _set_state(point_id: str, camera_id: str, state: dict | None, label: str) -> Command:
    from rexjaw.core.track.data import SetTrackExtra

    return SetTrackExtra(("deform", point_id, camera_id), state, label)


def buffer_track_cmds(project, points, cam) -> list[Command]:
    return [_set_state(p.id, cam.id, {"buffer": _track_dict(p.tracks[cam.id]), "keys": {}}, "Buffer track")
            for p in points if cam.id in p.tracks]


def restore_track_cmds(project, points, cam) -> list[Command]:
    out: list[Command] = []
    for p in points:
        st = deform_state(project, p.id, cam.id)
        if st is not None:
            out.append(SetTrack(p.id, cam.id, _track_from(st["buffer"]), "Restore track"))
    return out


def _with_keys(st: dict, keys: dict) -> dict:
    return {"buffer": st["buffer"], "keys": {str(int(f)): [float(v[0]), float(v[1])] for f, v in keys.items()}}


def set_key_cmds(project, points, cam, frame: int) -> list[Command]:
    """Create Key: the track's position at the frame is a deform key."""
    out: list[Command] = []
    for p in points:
        st = deform_state(project, p.id, cam.id)
        t = p.tracks.get(cam.id)
        xy = t.at(int(frame)) if t is not None else None
        if st is None or xy is None:
            continue
        keys = {int(k): v for k, v in st["keys"].items()}
        keys[int(frame)] = xy
        out.append(_set_state(p.id, cam.id, _with_keys(st, keys), "Create deform key"))
    return out


def remove_key_cmds(project, points, cam, frame: int) -> list[Command]:
    out: list[Command] = []
    for p in points:
        st = deform_state(project, p.id, cam.id)
        if st is None or str(int(frame)) not in st["keys"]:
            continue
        keys = {int(k): v for k, v in st["keys"].items() if int(k) != int(frame)}
        out.append(_set_state(p.id, cam.id, _with_keys(st, keys), "Remove deform key"))
    return out


def import_keys_cmds(project, points, cam) -> list[Command]:
    """Import Keys: the track's keyframes become deform keys."""
    out: list[Command] = []
    for p in points:
        st = deform_state(project, p.id, cam.id)
        t = p.tracks.get(cam.id)
        if st is None or t is None:
            continue
        keys = {int(k): v for k, v in st["keys"].items()}
        for f, xy, ok, k in zip(t.frames, t.xy, t.valid, t.keyed):
            if ok and k:
                keys[int(f)] = xy
        out.append(_set_state(p.id, cam.id, _with_keys(st, keys), "Import deform keys"))
    return out


def deformed(buffer: Track2D, keys: dict, extend: bool = False) -> Track2D:
    """The buffered curve bent through the keys (frame -> xy)."""
    t = buffer.copy()
    kf = sorted(int(f) for f in keys if buffer.at(int(f)) is not None)
    if not kf:
        return t
    off = np.array([np.asarray(keys[f] if f in keys else keys[str(f)], float) - buffer.at(f) for f in kf])
    f = t.frames.astype(float)
    for c in range(2):
        o = np.interp(f, kf, off[:, c])
        if not extend:
            o = np.where((f < kf[0]) | (f > kf[-1]), 0.0, o)
        t.xy[:, c] = t.xy[:, c] + np.where(t.valid, o, 0.0)
    for k in kf:
        i = int(np.searchsorted(t.frames, k))
        t.keyed[i] = True
    return t


def deform_cmds(project, points, cam, extend: bool = False) -> list[Command]:
    out: list[Command] = []
    for p in points:
        st = deform_state(project, p.id, cam.id)
        if st is None or not st["keys"]:
            continue
        keys = {int(k): v for k, v in st["keys"].items()}
        out.append(SetTrack(p.id, cam.id, deformed(_track_from(st["buffer"]), keys, extend),
                            "Auto extend" if extend else "Deform track"))
    return out


# ------------------------------------------------------------- push points


def push_points_cmds(project, cam, frame: int, points, direction: str, factor: float = 0.01,
                     pivot: str = "camera") -> list:
    """Push Points Tool: move survey (and calculated) positions in the
    camera's screen space. "away" / "towards" move along the line from the
    pivot (the camera, or the first point with pivot "point"); "up", "down",
    "left", "right" move along the camera's axes. The step is `factor` times
    the point's distance from the pivot."""
    pts = [p for p in points if p.survey != "free" or p.solved]
    if not pts:
        return []
    C = T.camera_to_world(cam, float(frame))
    R = C[:3, :3]

    def where(p):
        G = xform.group_to_world(project, project.group_of(p.id), frame)
        local = np.asarray(p.pos if p.solved else p.survey_pos, float)
        return G, xform.apply(G, local)[0]
    if pivot == "point":
        P0, moving = where(pts[0])[1], pts[1:]
    else:
        P0, moving = C[:3, 3], pts
    axes = {"up": R[:, 1], "down": -R[:, 1], "right": R[:, 0], "left": -R[:, 0]}
    out = []
    for p in moving:
        G, X = where(p)
        dist = float(np.linalg.norm(X - P0))
        if dist <= 1e-12:
            continue
        d = (X - P0) / dist * (1 if direction == "away" else -1) if direction in ("away", "towards") \
            else axes[direction]
        delta = T.invert(G)[:3, :3] @ (d * dist * float(factor))
        if p.survey != "free":
            out.append(SetAttr(p.id, "survey_pos", tuple(float(v) for v in np.asarray(p.survey_pos) + delta)))
        if p.solved:
            out.append(SetResult(p.id, "pos", tuple(float(v) for v in np.asarray(p.pos) + delta)))
    return out
