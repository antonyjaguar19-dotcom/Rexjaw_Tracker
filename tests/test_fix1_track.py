"""Fix round 1: tracking defects (M9, m4, m14)."""
from __future__ import annotations

import numpy as np
import pytest


# ------------------------------------------------------------------ M9
def _slip_frames(n=24, slip_at=14, slip=14.0):
    """A texture moving 1.5 px per frame that suddenly shifts by `slip` px: what
    a tracker sees when it slides onto a look-alike feature."""
    from rexjaw.core.track.synthetic import render, texture

    tex, margin = texture(320, 240, seed=5)
    frames, path = {}, []
    for i in range(n):
        dx = 1.5 * i + (slip if i >= slip_at else 0.0)
        b = np.array([dx, 0.3 * i])
        g = render(tex, margin, 320, 240, np.eye(2), b, 0.7, 0.005)
        frames[1 + i] = np.dstack([g, g, g, np.ones_like(g)])
        path.append(np.array([120.0, 110.0]) + b)
    return frames, np.array(path)


def test_M9_tracker_stops_on_a_sudden_jump():
    from rexjaw.core.track import ArraySource, run_tracking
    from test_phase3_track import _scene

    frames, path = _slip_frames()
    s, cam, ids = _scene(frames, [path[0]], {"search_w": 81, "search_h": 81}, first=1)
    run = run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1, 1, len(frames))
    t = s.find(ids[0]).tracks[cam.id]
    assert t.frames.max() == 14            # frame 15 (the slip) is not written
    assert "jumped" in run.results[ids[0]].stopped
    assert np.hypot(*(t.xy - path[t.frames - 1]).T).max() < 0.1


def test_M9_smooth_fast_motion_does_not_trigger_the_jump_rule():
    from rexjaw.core.track import ArraySource, run_tracking
    from test_phase3_track import _scene

    frames, path = _slip_frames(slip=0.0)
    s, cam, ids = _scene(frames, [path[0]], {"search_w": 81, "search_h": 81}, first=1)
    run = run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1, 1, len(frames))
    assert len(s.find(ids[0]).tracks[cam.id].frames) == len(frames), run.results[ids[0]].stopped


# ------------------------------------------------------------------ m4
def test_m4_natural_sort_key():
    from rexjaw.ui.extensions.track_panels import natural_key

    names = ["Point 9", "Point 10", "Point 3", "point 29", "Point 36", "Point 1", "Ground"]
    assert sorted(names, key=natural_key) == ["Ground", "Point 1", "Point 3", "Point 9", "Point 10",
                                              "point 29", "Point 36"]


# ------------------------------------------------------------------ m14
@pytest.mark.parametrize("path", [("points", "p1"), ("sets", "Ground"), ("defaults",), ("a", "b", "c")])
def test_m14_undo_leaves_no_empty_track_containers(path):
    import copy

    from rexjaw.api import Session
    from rexjaw.core.track import SetTrackExtra

    s = Session()
    s.project.extra["other"] = {"keep": 1}
    before = copy.deepcopy(s.project.extra)
    s.run(SetTrackExtra(path, {"mode": "marker"}))
    assert s.project.extra != before
    s.undo()
    assert s.project.extra == before
    s.redo()
    s.undo()
    assert s.project.extra == before
    # existing containers are kept
    s.run(SetTrackExtra(("points", "p1"), {"mode": "marker"}))
    s.run(SetTrackExtra(("points", "p2"), {"mode": "corner"}))
    s.undo()
    assert s.project.extra["track"] == {"points": {"p1": {"mode": "marker"}}}
