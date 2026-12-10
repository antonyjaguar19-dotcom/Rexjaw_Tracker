"""Matching a point's pattern from one image into another: a different frame
of another camera (Align Point To Reference Pattern) or the other camera of a
stereo pair (Match Point To Other Stereo Camera, Track Homologous Stereo
Points). The pattern tracker is reused: it takes the pattern in the source
image and makes one step into the target image, starting the search at a
guess of where the point is there."""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command
from rexjaw.core.scene import Camera, Project
from rexjaw.core.track.data import merge_curve, merge_frames, quality_curve, settings_for, track_edit_cmds, track_of
from rexjaw.core.track.image import FrameView, ImageRecipe
from rexjaw.core.track.matcher import TRACKED, PointTracker, Step


def match_into(project: Project, point_id: str, cam: Camera, src: FrameView, src_xy, dst: FrameView,
               guess_xy) -> Step | None:
    """The point's pattern at src_xy in `src`, found in `dst` near guess_xy.
    None when it is not found well enough (the point's own min quality)."""
    s = settings_for(project, point_id).validated()
    recipe = ImageRecipe.for_camera(cam, s.image, s.channel)
    t = PointTracker(point_id, s, recipe, dst.w, dst.h)
    t.start(0, src, float(src_xy[0]), float(src_xy[1]))
    t.neighbor_step = np.asarray(guess_xy, float) - np.asarray(src_xy, float)
    st = t.step(1, dst)
    return st if st is not None and st.status == TRACKED else None


def key_cmds(project: Project, point, camera_id: str, results: dict[int, Step], label: str) -> list[Command]:
    """The matched positions written into a track as keys (quality kept)."""
    if not results:
        return []
    frames = sorted(results)
    xy = [(results[f].x, results[f].y) for f in frames]
    t = merge_frames(track_of(point, camera_id), frames, xy, True, True)
    q = merge_curve(quality_curve(point, camera_id), frames, [results[f].quality for f in frames])
    return track_edit_cmds(project, point, camera_id, t, q, label)


def reference_keys(point, camera_id: str) -> list[tuple[str, int]]:
    """(camera id, frame) of the point's keyed positions in other cameras."""
    out = []
    for cid, t in point.tracks.items():
        if cid == camera_id:
            continue
        for f in t.frames[t.keyed & t.valid]:
            out.append((cid, int(f)))
    return out


def stereo_guess(project: Project, point, cam: Camera, partner: Camera, frame: int, xy, w=None, h=None):
    """Where the point is in the partner camera: its 3D position seen there
    when it is calculated, else its position in this camera."""
    from rexjaw.core.geometry import xform

    if point.solved and xform.has_motion(partner):
        px, front = xform.camera_view(project, partner, frame, w, h).project(
            xform.point_world(project, point, frame)[None])
        if front[0] and np.isfinite(px[0]).all():
            return px[0]
    return np.asarray(xy, float)


def track_stereo(project: Project, point, cam: Camera, partner: Camera, frames, get_src, get_dst,
                 w=None, h=None, cancel=None) -> dict[int, Step]:
    """Track Homologous Stereo Points: the point at each frame of this camera
    matched into the partner camera's frame. The guess follows the last match
    (offset between the two cameras) when the point is not calculated."""
    t = track_of(point, cam.id)
    out: dict[int, Step] = {}
    offset = None
    for f in frames:
        xy = t.at(int(f))
        if xy is None:
            continue
        if cancel is not None and cancel():
            break
        src, dst = get_src(int(f)), get_dst(int(f))
        if src is None or dst is None:
            continue
        guess = stereo_guess(project, point, cam, partner, int(f), xy, w, h)
        if not point.solved and offset is not None:
            guess = np.asarray(xy, float) + offset
        st = match_into(project, point.id, cam, src, xy, dst, guess)
        if st is not None:
            out[int(f)] = st
            offset = np.array([st.x, st.y]) - np.asarray(xy, float)
    return out
