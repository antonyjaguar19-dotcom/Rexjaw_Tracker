"""Wireframe overlay renders: every edge where the plate shows it, and fast enough for a lidar scan."""
from __future__ import annotations

import time

import numpy as np

from rexjaw.core.geometry import xform
from rexjaw.core.render.draw import EDGE_STEPS, wire_segments
from tests.phase9_util import solved_shot


def view_of(distorted=True):
    s, _t, cam, _p = solved_shot()
    if distorted:
        lens = s.project.lenses[0]
        lens.model = "3de4_radial_standard_deg4"
        lens.distortion = {**dict(lens.distortion or {}), "Distortion - Degree 2": 0.12}
    return xform.camera_view(s.project, cam, 5.0, 1920, 1080)


def in_view(view, n, seed=1, spread=1.6):
    """World points in front of the camera, on the plate and around it."""
    rng = np.random.default_rng(seed)
    uv = (rng.uniform(-0.5, 0.5, (n, 2)) * spread + 0.5) * (view.width, view.height)
    o, d = view.ray(uv, distorted=False)
    return o + d * rng.uniform(300, 900, (n, 1))


def on_plate(view, uv):
    return uv[((uv >= 0) & (uv <= (view.width, view.height))).all(1)]


def test_lines_lie_where_the_plate_shows_them():
    view = view_of()
    assert view.distorting
    v = in_view(view, 60)
    edges = np.random.default_rng(2).integers(0, 60, (80, 2))
    got = np.concatenate([s.reshape(-1, 2) for s in wire_segments(view, v, edges)])
    t = np.linspace(0, 1, EDGE_STEPS + 1)[None, :, None]
    want, front = view.project((v[edges[:, 0], None] * (1 - t) + v[edges[:, 1], None] * t).reshape(-1, 3))
    want = on_plate(view, want[front & np.isfinite(want).all(1)])
    assert len(want) > 100
    far = np.array([np.abs(got - w).sum(1).min() for w in want])
    # a short edge is one straight piece: its inner steps are not listed
    assert np.mean(far < 1e-6) > 0.9 and far.max() < 12


def test_an_edge_that_passes_the_camera_is_drawn_up_to_it():
    view = view_of(False)
    fwd = -view.cam2world[:3, 2]
    v = np.array([view.center + fwd * 500 + (10, 0, 0), view.center - fwd * 500 + (10, 0, 0)])
    seg = wire_segments(view, v, [[0, 1]])
    assert seg and np.isfinite(seg[0]).all()
    assert wire_segments(view, v[[1, 1]] + [[0, 0, 0], [5, 0, 0]], [[0, 1]]) == []      # all behind
    assert wire_segments(view, v, np.zeros((0, 2), int)) == []


def test_a_scan_is_drawn_in_seconds():
    view = view_of()
    v = in_view(view, 100_000)
    i = np.arange(len(v) - 1)
    v[i[::2] + 1] = v[i[::2]] + 0.5                    # short edges, as in a scan
    t = time.perf_counter()
    n = sum(len(s) for s in wire_segments(view, v, np.stack([i, i + 1], 1)[::2]))
    assert n > 10_000
    assert time.perf_counter() - t < 20               # edge by edge this took minutes
