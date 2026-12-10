"""Automatic tracking (3DE's Autotracking window, Auto...).

Features are found on the first frame (corners, Shi-Tomasi), followed frame
by frame with a pyramidal Lucas-Kanade tracker and kept only when tracking
back lands where they started (forward-backward check). Every `interval`
frames, and whenever fewer than half of the wanted points are alive, new
features are found where there are none yet. Areas inside the camera's
autotracking masks are left out. Tracks shorter than `min_length` frames are
dropped.

The settings are the camera's Autotracking Settings (Attribute Editor):

* ``at_points``      active points per frame
* ``at_min_length``  minimum track length (frames)
* ``at_interval``    search interval (frames)
* ``at_search_pct``  search area size, % of the image width
* ``at_pattern_pct`` pattern size, % of the image width
* ``at_min_dist_pct`` minimum distance between points, % of the image width
* ``at_sensitivity`` 0..1: how weak a corner may be
* ``at_luma``        compensate luminance changes (normalise each frame)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from rexjaw.core.commands import AddNode, Command
from rexjaw.core.scene import Point, Track2D
from rexjaw.core.track.data import SetTrackExtra
from rexjaw.core.track.masks import inside, mask_shape, masks_for, outline


@dataclass
class AutoSettings:
    points: int = 40
    min_length: int = 15
    interval: int = 10
    search_pct: float = 5.0
    pattern_pct: float = 2.0
    min_dist_pct: float = 5.0
    sensitivity: float = 0.5
    luma: bool = False

    @classmethod
    def of_camera(cls, cam) -> "AutoSettings":
        d = cls()
        return cls(int(getattr(cam, "at_points", d.points)), int(getattr(cam, "at_min_length", d.min_length)),
                   int(getattr(cam, "at_interval", d.interval)), float(getattr(cam, "at_search_pct", d.search_pct)),
                   float(getattr(cam, "at_pattern_pct", d.pattern_pct)),
                   float(getattr(cam, "at_min_dist_pct", d.min_dist_pct)),
                   float(getattr(cam, "at_sensitivity", d.sensitivity)), bool(getattr(cam, "at_luma", d.luma)))


@dataclass
class AutoTrack:
    frames: list[int] = field(default_factory=list)
    xy: list[tuple[float, float]] = field(default_factory=list)


def to_gray(rgba: np.ndarray, luma: bool = False) -> np.ndarray:
    """uint8 grey image for the tracker (display-ish: clipped, gamma 2.2)."""
    a = np.asarray(rgba, np.float32)
    g = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32) if a.ndim == 3 else a
    g = np.clip(g, 0, None)
    if luma:
        g = g / max(float(np.percentile(g, 99)), 1e-6)
    g = np.clip(g, 0, 1) ** (1 / 2.2)
    return (g * 255 + 0.5).astype(np.uint8)


def _mask_image(project, cam_id: str, frame: int, w: int, h: int) -> np.ndarray:
    """255 where features may be found: outside the autotracking spline masks
    (inside them when Invert Spline Mask is on) and, with Image Mask Enabled,
    where the mask footage is bright (dark when inverted)."""
    import cv2

    cam = project.try_find(cam_id)
    m = np.full((h, w), 255, np.uint8)
    if getattr(cam, "spline_mask_on", True):
        spl = np.zeros((h, w), np.uint8)
        for mk in masks_for(project, cam_id, auto=True).values():
            poly = outline(mk, mask_shape(mk, frame))
            if poly is not None and len(poly) >= 3:
                cv2.fillPoly(spl, [np.round(poly - 0.5).astype(np.int32)], 255)
        m &= spl if getattr(cam, "spline_mask_invert", False) else ~spl
    img = image_mask(cam, frame, w, h)
    if img is not None:
        m &= img
    return m


def image_mask(cam, frame: int, w: int, h: int) -> np.ndarray | None:
    """The camera's mask footage at a frame as 0 / 255 (None: no image mask)."""
    if cam is None or not getattr(cam, "image_mask_on", False) or not getattr(cam, "mask_footage", ""):
        return None
    lo, hi, step = int(cam.mask_start), int(cam.mask_end), max(1, int(cam.mask_step))
    if not (lo <= frame <= hi) or (frame - lo) % step:
        return None
    import re

    from rexjaw.core import image_io

    path = re.sub(r"#+", lambda mm: f"{frame:0{len(mm.group())}d}", cam.mask_footage).replace("@", str(frame))
    try:
        a = np.asarray(image_io.read(path), np.float32)
    except Exception:
        return None
    if a.ndim == 3:
        alpha = a[..., 3] if a.shape[2] == 4 else None
        use_alpha = cam.mask_type == "alpha" or (cam.mask_type == "auto" and alpha is not None
                                                  and float(alpha.min()) < 0.99)
        a = alpha if (use_alpha and alpha is not None) else a[..., :3] @ np.array([0.2126, 0.7152, 0.0722],
                                                                                np.float32)
    import cv2

    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) if a.shape != (h, w) else a
    on = a > 0.5
    if getattr(cam, "image_mask_invert", False):
        on = ~on
    return np.where(on, 255, 0).astype(np.uint8)


def run(project, cam, get_frame: Callable[[int], np.ndarray | None], first: int, last: int,
        settings: AutoSettings | None = None, progress: Callable[[int, int], bool] | None = None
        ) -> list[AutoTrack]:
    """Tracks found between first and last. get_frame(f) -> (h, w, 3|4) floats.
    progress(done, total) returning False stops."""
    import cv2

    s = settings or AutoSettings.of_camera(cam)
    img = get_frame(first)
    if img is None:
        return []
    h, w = img.shape[:2]
    pat = max(5, int(round(w * s.pattern_pct / 100)) | 1)
    search = max(pat + 2, int(round(w * s.search_pct / 100)))
    levels = int(np.clip(np.ceil(np.log2(max(search / pat, 1.0))) + 1, 1, 5))
    min_dist = max(3.0, w * s.min_dist_pct / 100)
    quality = float(np.clip(0.2 * (1.0 - s.sensitivity) + 0.002, 0.001, 0.5))
    lk = dict(winSize=(pat, pat), maxLevel=levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    done: list[AutoTrack] = []
    alive: list[AutoTrack] = []
    prev = to_gray(img, s.luma)

    def detect(gray, f):
        mask = _mask_image(project, cam.id, f, w, h)
        for t in alive:
            x, y = t.xy[-1]
            cv2.circle(mask, (int(x), int(y)), int(min_dist), 0, -1)
        want = s.points - len(alive)
        if want <= 0:
            return
        pts = cv2.goodFeaturesToTrack(gray, want, quality, min_dist, mask=mask, blockSize=max(3, pat // 3 | 1))
        if pts is None:
            return
        for x, y in pts.reshape(-1, 2):
            alive.append(AutoTrack([f], [(float(x) + 0.5, float(y) + 0.5)]))

    detect(prev, first)
    total = max(1, last - first)
    for k, f in enumerate(range(first + 1, last + 1)):
        if progress is not None and progress(k, total) is False:
            break
        img = get_frame(f)
        if img is None:
            break
        gray = to_gray(img, s.luma)
        if alive:
            p0 = np.array([t.xy[-1] for t in alive], np.float32).reshape(-1, 1, 2) - 0.5
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **lk)
            pb, stb, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **lk)
            fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
            ok = (st.reshape(-1) == 1) & (stb.reshape(-1) == 1) & (fb < 0.7)
            p1 = p1.reshape(-1, 2) + 0.5
            ok &= (p1[:, 0] > 1) & (p1[:, 0] < w - 1) & (p1[:, 1] > 1) & (p1[:, 1] < h - 1)
            keep = []
            mimg = image_mask(cam, f, w, h)
            for t, good, xy in zip(alive, ok, p1):
                if good and not _in_masks(project, cam.id, f, xy, mimg):
                    t.frames.append(f)
                    t.xy.append((float(xy[0]), float(xy[1])))
                    keep.append(t)
                else:
                    done.append(t)
            alive[:] = keep
        if (f - first) % max(1, s.interval) == 0 or len(alive) < s.points // 2:
            detect(gray, f)
        prev = gray
    done += alive
    return [t for t in done if len(t.frames) >= s.min_length]


def _in_masks(project, cam_id, f, xy, img=None) -> bool:
    cam = project.try_find(cam_id)
    if getattr(cam, "spline_mask_on", True):
        hit = False
        for mk in masks_for(project, cam_id, auto=True).values():
            poly = outline(mk, mask_shape(mk, f))
            if poly is not None and inside(poly, float(xy[0]), float(xy[1])):
                hit = True
                break
        if hit != bool(getattr(cam, "spline_mask_invert", False)):
            return True
    if img is not None:
        x, y = int(xy[0]), int(xy[1])
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1] and img[y, x] == 0:
            return True
    return False


def is_auto(project, point_id: str) -> bool:
    from rexjaw.core.track.data import track_extra

    return bool(track_extra(project).get("auto", {}).get(point_id))


def commands(project, cam, group, tracks: list[AutoTrack], prefix: str = "at") -> tuple[list[Command], list[Point]]:
    """Points for the tracks (in `group`), each flagged as autotracked."""
    taken = {p.name for p in project.points()}
    cmds: list[Command] = []
    made: list[Point] = []
    i = 1
    for t in tracks:
        while f"{prefix}_{i:04d}" in taken:
            i += 1
        name = f"{prefix}_{i:04d}"
        taken.add(name)
        p = Point(name=name)
        n = len(t.frames)
        keyed = np.zeros(n, bool)
        keyed[0] = True
        p.tracks[cam.id] = Track2D(np.asarray(t.frames), np.asarray(t.xy), np.ones(n, bool), keyed)
        cmds.append(AddNode(p, group.id))
        cmds.append(SetTrackExtra(("auto", p.id), True, "Autotracked point"))
        made.append(p)
    return cmds, made
