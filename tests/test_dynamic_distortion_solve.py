"""The solver handles distortion that changes per frame: a lens's dynamic
table (by focus distance or by focal length) is applied frame by frame and
its values can be solved, as 3DE's Dynamic Lens Distortion does."""
from __future__ import annotations

import numpy as np

from rexjaw.core import lens as lensmod
from rexjaw.core.scene import Curve, Track2D
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve.synthetic import SynthCamera, SynthGroup, box_points, build

NAME = "Distortion - Degree 2"
FRAMES = np.arange(1, 61)


def _shot(by: str, truth_values, stops):
    rng = np.random.default_rng(3)
    focal = (lambda s: 24.0 + 36.0 * (s - 1) / 59.0) if by == "focal" else (lambda s: 30.0)

    def pose(s):
        t = (s - 1) / 59.0
        return np.array([-150.0 + 300.0 * t, 20.0 * np.sin(3 * t), 120.0 * t]), np.array([0.0, 25.0 - 50.0 * t, 0.0])

    cam = SynthCamera("cam", FRAMES, pose, focal=focal)
    s, truth = build([cam], [SynthGroup("camera", box_points(rng, 80))], noise=0.05, seed=4)
    c = s.project.cameras[0]
    lens = s.project.lenses[0]
    lens.model = "radial_standard_deg4"
    lens.dynamic_mode = by
    if by == "focus":
        c.curves["focus_m"] = Curve(list(FRAMES), list(np.linspace(1.5, 8.0, len(FRAMES))))
        c.focus_mode = "animated"
    else:
        c.curves["focal"] = Curve(list(FRAMES), [focal(float(f)) for f in FRAMES])
    lens.dynamic = {NAME: {"by": by, by: list(stops), "values": list(truth_values)}}
    W, H = s.project.extra["plate_size"][c.id]
    for pt in s.project.points():
        tr = pt.tracks.get(c.id)
        if tr is None:
            continue
        xy = np.array([lensmod.distort(c, lens, float(f), np.asarray(p, float)[None], W, H)[0]
                       for f, p in zip(tr.frames, tr.xy)])
        s.set_track(pt.id, c.id, Track2D(list(tr.frames), xy, np.ones(len(xy), bool)))
    lens.dynamic = {NAME: {"by": by, by: list(stops), "values": [0.0] * len(stops)}}
    return s


def _solved_values(s):
    return np.array(s.project.lenses[0].dynamic[NAME]["values"], float)


def test_dynamic_table_by_focus_is_solved():
    truth = [0.07, 0.04, 0.02]
    s = _shot("focus", truth, [1.5, 4.0, 8.0])
    res = solve(s.project, SolveOptions(solve_distortion=[NAME]))
    assert any("dynamic table by focus" in m for m in res.report.messages)
    s.batch("Solve", res.commands())
    assert np.allclose(_solved_values(s), truth, atol=0.004)
    assert res.report.average_px < 0.15


def test_dynamic_table_by_focal_follows_the_zoom():
    truth = [0.08, 0.035, 0.008]
    s = _shot("focal", truth, [24.0, 42.0, 60.0])
    res = solve(s.project, SolveOptions(solve_distortion=[NAME]))
    s.batch("Solve", res.commands())
    assert np.allclose(_solved_values(s), truth, atol=0.006)
    assert res.report.average_px < 0.15


def test_known_table_is_applied_per_frame_not_held():
    truth = [0.07, 0.04, 0.02]
    s = _shot("focus", truth, [1.5, 4.0, 8.0])
    s.project.lenses[0].dynamic[NAME]["values"] = list(truth)     # known lens: nothing to solve
    res = solve(s.project, SolveOptions())
    assert res.report.average_px < 0.15
