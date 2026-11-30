"""Synthetic shot for the Phase 7 tests (no tests here): a free camera move
seen through a 35 mm lens with known "classic" distortion, solved once with a
wrong lens (30 mm, no distortion) as the artist's starting point."""
import numpy as np

from rexjaw.core import lens as lensmod
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve import synthetic as sy

TRUE_FOCAL = 35.0
TRUE_DIST = 0.04
DIST = "Distortion"


def make_shot(frames=20, points=60, noise=0.1, seed=3, start_focal=30.0, presolve=True):
    rng = np.random.default_rng(seed)
    cam = sy.SynthCamera("Cam", np.arange(1, frames + 1), sy.free_move(frames), focal=lambda s: TRUE_FOCAL)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, points), name="Set")],
                        noise=noise, seed=seed)
    p = s.project
    c, lens = p.cameras[0], p.lenses[0]
    lens.model = "classic"
    lens.distortion = lensmod.get_model("classic").defaults() | {DIST: TRUE_DIST}
    W, H = p.extra["plate_size"][c.id]
    for pt in p.points():
        tr = pt.tracks.get(c.id)
        if tr is None:
            continue
        tr.xy = np.array([lensmod.distort(c, lens, int(f), xy[None], W, H)[0] for f, xy in zip(tr.frames, tr.xy)])
        ok = (tr.xy[:, 0] >= 0) & (tr.xy[:, 0] < W) & (tr.xy[:, 1] >= 0) & (tr.xy[:, 1] < H)
        tr.valid = tr.valid & ok
    lens.focal_mm = start_focal
    lens.distortion = dict(lens.distortion) | {DIST: 0.0}
    if presolve:
        s.batch("Solve", solve(p, SolveOptions()).commands())
    s.undo_stack.clear()
    return s, truth
