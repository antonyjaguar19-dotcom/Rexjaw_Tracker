"""From a plate to a solved camera in one go: track the points, pick more where the picture
has too few, solve the camera, let both correct each other (team.py), and check the shot.

    res = whole_shot(project, camera_id, source, SolveOptions(solve_focal=True))
    session.batch("Track and Solve", res.commands())

The project is not changed. Keyframes the artist set are kept as they are. No Qt.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from rexjaw.core.commands import AddNode, Command
from rexjaw.core.scene import Point, PointGroup
from rexjaw.core.solve.api import SolveOptions, SolveResult
from rexjaw.core.solve.bundle import SolveCancelled
from rexjaw.core.solve.team import TeamReport, track_and_solve
from rexjaw.core.track import data as D
from rexjaw.core.track.autotrack import _mask_image
from rexjaw.core.track.sure_run import SureRun

POINTS = 60                # wanted on every frame
ENOUGH = 0.6               # more are picked on frames with less than this share of them
PASSES = 5
BOX = 31                   # box of a picked point on a 1920 wide plate
APART = 0.028              # least distance between points, share of the picture's width


def _seen(project, cam_id, first, last) -> dict[int, list]:
    """Positions of the points on every frame."""
    out: dict[int, list] = {f: [] for f in range(first, last + 1)}
    for g in project.groups:
        for p in g.points:
            t = D.track_of(p, cam_id)
            for f, xy, ok in zip(t.frames, t.xy, t.valid):
                if ok and int(f) in out:
                    out[int(f)].append(xy)
    return out


def pick(project, cam_id: str, pictures, motion, frame: int, have, want: int) -> np.ndarray:
    """(n, 2) good places for new points on ``frame``, away from the ones in ``have``,
    spread over the whole picture."""
    import cv2

    g = pictures.small8(frame)
    if g is None or want <= 0:
        return np.zeros((0, 2))
    h, w = g.shape
    apart = max(8.0, APART * w)
    mask = _mask_image(project, cam_id, frame, w, h)
    m = int(BOX * w / 1920)
    edge = np.zeros_like(mask)
    edge[m:h - m, m:w - m] = 255
    mask &= edge
    for x, y in have:
        cv2.circle(mask, (int(x), int(y)), int(apart), 0, -1)
    got = cv2.goodFeaturesToTrack(g, 12 * want, 0.004, apart, mask=mask, blockSize=max(5, m // 2 | 1))
    if got is None:
        return np.zeros((0, 2))
    got = got.reshape(-1, 2) + 0.5
    # the clearest corners first, but from every part of the picture in turn
    cells: dict = {}
    for x, y in got:
        cells.setdefault((int(6 * x / w), int(4 * y / h)), []).append((x, y))
    load: dict = {}
    for x, y in have:
        k = (int(6 * x / w), int(4 * y / h))
        load[k] = load.get(k, 0) + 1
    out = []
    while len(out) < want and cells:
        k = min(cells, key=lambda c: (load.get(c, 0), c))
        out.append(cells[k].pop(0))
        load[k] = load.get(k, 0) + 1
        if not cells[k]:
            del cells[k]
    return np.array(out, float).reshape(-1, 2)


def whole_shot(project, camera_id: str, source, options: SolveOptions | None = None, first: int | None = None,
               last: int | None = None, retrack: bool = True, points: int = POINTS, progress=None,
               cancel=None) -> SolveResult:
    """``retrack``: also the points that have tracks already are tracked again from their
    keyframes. ``points``: wanted on every frame; 0 uses only the points there are.
    ``cancel``: a threading.Event."""
    t0 = time.perf_counter()
    work = copy.deepcopy(project)
    cam = work.find(camera_id)
    first = int(cam.first_frame if first is None else first)
    last = int(cam.last_frame if last is None else last)
    size = source.size()
    if size is None:
        raise ValueError("Track and Solve needs a camera with footage")
    say = progress or (lambda a, t: None)
    cmds: list[Command] = []

    def do(new):
        new = list(new)
        cmds.extend(copy.deepcopy(new))            # the commands' nodes must not be the ones edited here
        for c in new:
            c.do(work)

    def stopped():
        if cancel is not None and cancel.is_set():
            raise SolveCancelled()

    def track(ids, a, b):
        run = SureRun.prepare(work, camera_id, ids, "both", (first + last) // 2, first, last)
        if run.point_count:
            def tell(d):
                say(a + (b - a) * d["done"] / max(d["total"], 1),
                    d.get("what", "Tracking") + (f": {d['done']} of {d['total']}" if d["total"] > 1 else ""))

            run.execute(source, tell, cancel)
            stopped()
            do(run.commands(work))
        return run

    run = None
    old = [p.id for g in work.groups if g.kind == "camera" for p in g.points
           if not D.is_locked(p) and (t := D.track_of(p, camera_id)).valid.any()
           and (int(t.valid.sum()) <= int((t.valid & t.keyed).sum()) or (retrack and (t.valid & t.keyed).any()))]
    if old:
        run = track(old, 0.0, 0.25)
    added = 0
    if points > 0:
        group = next((g for g in work.groups if g.kind == "camera"), None)
        seen = _seen(work, camera_id, first, last)
        if group is None:
            group = PointGroup(kind="camera", name=work.tde_name("group"), camera_id=camera_id)
            do([AddNode(group)])
            group = work.find(group.id)
        for k in range(PASSES):
            stopped()
            count = np.array([len(seen[f]) for f in range(first, last + 1)])
            low = np.nonzero(count < ENOUGH * points)[0]
            if not len(low):
                break
            if run is None:                        # pictures and their motion, before the first pick
                run = SureRun(camera_id, "both", first, last)
            pic, mo = run.open(work, source, range(first, last + 1),
                               lambda d: say(0.05 + 0.1 * d["done"] / max(d["total"], 1), d["what"]), cancel)
            stopped()
            # one frame in the middle of every thin stretch, the clearest one near it
            at = []
            for part in np.split(low, np.nonzero(np.diff(low) > 1)[0] + 1):
                n = max(1, int(np.ceil(len(part) / 40)))
                for piece in np.array_split(part, n):
                    mid = first + int(piece[len(piece) // 2])
                    near = [f for f in range(mid - 3, mid + 4) if first + piece[0] <= f <= first + piece[-1]]
                    centre = np.array([size[0] / 2, size[1] / 2])
                    at.append(min(near, key=lambda f: (float(np.hypot(*mo.blur(f, centre)[0])), abs(f - mid))))
            ids = []
            box = float(max(15, int(round(BOX * size[0] / 1920)) | 1))
            for f in at:
                for xy in pick(work, camera_id, pic, mo, f, seen[f], points - len(seen[f])):
                    p = Point(name=work.next_point_name(group))
                    do([AddNode(p, group.id)])
                    do(D.set_key_cmds(work, work.find(p.id), camera_id, f, tuple(map(float, xy))))
                    ids.append(p.id)
            if not ids:
                break
            do(D.set_point_settings_cmds(work, ids, pattern_w=box, pattern_h=box))
            added += len(ids)
            a = 0.25 + 0.06 * k
            new = track(ids, a, a + 0.06)
            run = new if new.trackers else run
            seen = _seen(work, camera_id, first, last)
    if run is None or not run.trackers:
        run = SureRun(camera_id, "both", first, last)
        run.open(work, source, range(first, last + 1), None, cancel)
    stopped()
    res, rep = track_and_solve(work, run.tracker(), camera_id, options, first, last,
                               progress=lambda a, t: say(0.55 + 0.45 * a, t),
                               cancel=None if cancel is None else cancel.is_set)
    res.report.seconds = time.perf_counter() - t0
    if added:
        res.report.messages.insert(1, f"{added} new points were picked where the picture had too few")
    return SolveResult(res.report, cmds + res.commands())


__all__ = ["whole_shot", "pick", "TeamReport"]
