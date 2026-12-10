"""Phase 3: 2D tracking engine (pattern, marker, corner), runs, blending, masks.

Gate 1: on a synthetic shot with known sub-pixel point paths, noise and blur,
tracks stay within 0.1 px of the ground truth.
"""
import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.scene import Track2D
from rexjaw.core.track import ArraySource, SetTrackExtra, TrackRun, kernels, run_tracking
from rexjaw.core.track.data import quality_channel
from rexjaw.core.track.masks import add_mask_cmd, new_mask
from rexjaw.core.track.synthetic import corner_frames, dot_frames, make_shot

GATE_PX = 0.1


@pytest.fixture(scope="module")
def shot():
    return make_shot(480, 360, 120, 16, first=1001, seed=7)


def _scene(shot_or_frames, truth_first, settings=None, first=1001, last=None):
    s = Session()
    frames = shot_or_frames
    n = len(frames)
    last = last or first + n - 1
    cam = s.add_camera(first_frame=first, last_frame=last)
    g = s.add_group("camera", camera_id=cam.id)
    s.run(SetTrackExtra(("defaults",), {"image": "raw", **(settings or {})}))
    ids = []
    for xy in truth_first:
        p = s.add_point(g.id)
        s.set_track(p.id, cam.id, Track2D([first], [xy], [True], [True]))
        ids.append(p.id)
    return s, cam, ids


def _errors(s, cam, ids, truth, first):
    out = []
    for i, pid in enumerate(ids):
        t = s.find(pid).tracks[cam.id]
        out.append(np.hypot(*(t.xy - truth[i, t.frames - first]).T))
    return out


# ------------------------------------------------------------------- kernels

def test_native_and_fallback_kernels_agree(monkeypatch):
    if not kernels.native_available():
        pytest.skip("rexjaw._track not built")
    rng = np.random.default_rng(0)
    import cv2

    img = cv2.GaussianBlur(rng.random((120, 120)).astype(np.float32), (0, 0), 2.0)
    co = kernels.prefilter(img)
    A = np.array([[0.98, -0.1], [0.1, 0.98]])
    a = kernels.sample_patch(co, (60.3, 55.7), A, 21, 19)
    T = kernels.sample_patch(co, (60.3, 55.7), np.eye(2), 21, 21)
    r = kernels.lk_refine(co, T, (61.0, 55.0), np.eye(2), "similarity")
    S = kernels.sample_patch(co, (60.0, 56.0), np.eye(2), 41, 41)
    m = kernels.ncc_map(S, T)
    monkeypatch.setattr(kernels, "_CPP", None)
    b = kernels.sample_patch(co, (60.3, 55.7), A, 21, 19)
    r2 = kernels.lk_refine(co, T, (61.0, 55.0), np.eye(2), "similarity")
    m2 = kernels.ncc_map(S, T)
    assert np.abs(a - b).max() < 1e-4
    assert np.abs(m - m2).max() < 1e-3
    assert np.hypot(r["c"][0] - 60.3, r["c"][1] - 55.7) < 1e-3
    assert np.hypot(r2["c"][0] - 60.3, r2["c"][1] - 55.7) < 1e-3
    assert r["ncc"] > 0.999 and r2["ncc"] > 0.999


def test_subpixel_peak():
    yy, xx = np.mgrid[0:9, 0:9]
    score = np.exp(-((xx - 4.3) ** 2 + (yy - 3.8) ** 2) / 4.0)
    x, y, v = kernels.subpixel_peak(score)
    assert abs(x - 4.3) < 0.05 and abs(y - 3.8) < 0.05 and v > 0.9


# -------------------------------------------------------------------- gate 1

def test_gate1_pattern_tracks_within_tenth_pixel(shot):
    s, cam, ids = _scene(shot.frames, shot.truth[:, 0])
    run = run_tracking(s, ArraySource(shot.frames), cam.id, ids, "forward", 1001, 1001, 1120)
    errs = _errors(s, cam, ids, shot.truth, 1001)
    worst = max(e.max() for e in errs)
    rms = float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    print(f"gate 1: {len(ids)} points x 120 frames, max {worst:.4f} px, rms {rms:.4f} px")
    assert all(len(e) == 120 for e in errs), run.summary()
    assert worst < GATE_PX
    q = s.find(ids[0]).curves[quality_channel(cam.id)]
    assert len(q) == 120 and q.values.min() > 0.9


def test_rotated_boxes_and_affine_also_within_gate(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1061)}
    s, cam, ids = _scene(sub, shot.truth[:6, 0], {"angle": 30.0, "deform": "affine"})
    run_tracking(s, ArraySource(sub), cam.id, ids, "forward", 1001, 1001, 1060)
    errs = _errors(s, cam, ids, shot.truth, 1001)
    assert all(len(e) == 60 for e in errs)
    assert max(e.max() for e in errs) < GATE_PX


def test_fallback_path_tracks_within_gate(shot, monkeypatch):
    monkeypatch.setattr(kernels, "_CPP", None)
    sub = {f: shot.frames[f] for f in range(1001, 1031)}
    s, cam, ids = _scene(sub, shot.truth[:3, 0])
    run_tracking(s, ArraySource(sub), cam.id, ids, "forward", 1001, 1001, 1030)
    errs = _errors(s, cam, ids, shot.truth, 1001)
    assert all(len(e) == 30 for e in errs)
    assert max(e.max() for e in errs) < GATE_PX


def test_backward_and_both_ways_blend(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1061)}
    truth = shot.truth[:4]
    # backward from a key on the last frame
    s, cam, ids = _scene(sub, truth[:, 59], first=1001, last=1060)
    for i, pid in enumerate(ids):  # move the key to frame 1060
        s.set_track(pid, cam.id, Track2D([1060], [truth[i, 59]], [True], [True]))
    run_tracking(s, ArraySource(sub), cam.id, ids, "backward", 1060, 1001, 1060)
    errs = _errors(s, cam, ids, shot.truth, 1001)
    assert all(len(e) == 60 for e in errs) and max(e.max() for e in errs) < GATE_PX

    # both ways between keys at both ends: blended, keys untouched
    for i, pid in enumerate(ids):
        s.set_track(pid, cam.id, Track2D([1001, 1060], [truth[i, 0], truth[i, 59]], [True, True], [True, True]))
    run = TrackRun.prepare(s.project, cam.id, ids, "both", 1030, 1001, 1060)
    assert len(run.jobs["forward"]) == 4 and len(run.jobs["backward"]) == 4
    run.execute(ArraySource(sub))
    s.batch(run.label, run.commands(s.project))
    errs = _errors(s, cam, ids, shot.truth, 1001)
    assert all(len(e) == 60 for e in errs) and max(e.max() for e in errs) < GATE_PX
    t = s.find(ids[0]).tracks[cam.id]
    assert t.keyed.sum() == 2 and t.keyed[0] and t.keyed[-1]


def test_blend_weights_move_from_forward_to_backward():
    from rexjaw.core.track.engine import _blend
    from rexjaw.core.track.matcher import Step

    sf = {f: Step(f, 10.0, 0.0, 1.0, "tracked") for f in range(0, 11)}
    sb = {f: Step(f, 20.0, 0.0, 1.0, "tracked") for f in range(0, 11)}
    out = _blend(sf, sb, [0, 10])
    assert out[5].x == pytest.approx(15.0)
    assert out[2].x == pytest.approx(12.0)
    sb[7] = Step(7, 0, 0, 0.0, "occluded")
    assert _blend(sf, sb, [0, 10])[7].x == 10.0


# -------------------------------------------------------- marker and corner

def test_marker_centroid_subpixel():
    n = 40
    t = np.arange(n)
    paths = np.stack([
        np.stack([60 + 0.37 * t, 50 + 0.21 * t + 0.8 * np.sin(t * 0.7)], 1),
        np.stack([130 - 0.29 * t, 90 + 0.33 * t], 1),
    ])
    for bright in (True, False):
        frames = dot_frames(200, 160, paths, first=1, bright=bright)
        s, cam, ids = _scene(frames, paths[:, 0] + 0.6, {"mode": "marker", "pattern_w": 15, "pattern_h": 15,
                                                         "search_w": 31, "search_h": 31}, first=1)
        run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1, 1, n)
        for i, pid in enumerate(ids):
            tr = s.find(pid).tracks[cam.id]
            assert len(tr.frames) == n
            err = np.hypot(*(tr.xy[1:] - paths[i, tr.frames[1:] - 1]).T)
            assert err.max() < GATE_PX, (bright, err.max())


def test_corner_snaps_to_edge_intersection():
    n = 25
    t = np.arange(n)
    path = np.stack([80.2 + 0.43 * t, 70.6 - 0.27 * t], 1)
    frames = corner_frames(160, 140, path, first=1)
    # key placed 0.7 px off the true corner: corner mode pulls it onto the corner
    s, cam, ids = _scene(frames, [path[0] + [0.5, -0.4]], {"mode": "corner", "pattern_w": 15, "pattern_h": 15},
                         first=1)
    run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1, 1, n)
    tr = s.find(ids[0]).tracks[cam.id]
    assert len(tr.frames) == n
    err = np.hypot(*(tr.xy[1:] - path[1:]).T)
    assert err.max() < GATE_PX


# ------------------------------------------------------ prediction and stops

def _fast_frames(n=30):
    from rexjaw.core.track.synthetic import render, texture

    tex, margin = texture(320, 240, seed=3)
    frames, path = {}, []
    for i in range(n):
        dx = 2.0 * i + 0.25 * i * i     # speeds up to 16 px per frame
        b = np.array([dx, 0.2 * dx])
        g = render(tex, margin, 320, 240, np.eye(2), b, 0.7, 0.005)
        frames[1 + i] = np.dstack([g, g, g, np.ones_like(g)])
        path.append(np.array([30.0, 80.0]) + b)
    return frames, np.array(path)


def test_prediction_keeps_fast_moves_in_the_search_box():
    frames, path = _fast_frames()
    small = {"search_w": 35, "search_h": 35}
    s, cam, ids = _scene(frames, [path[0]], {**small, "predict": "none"}, first=1)
    run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1, 1, 30)
    lost = s.find(ids[0]).tracks[cam.id]
    s2, cam2, ids2 = _scene(frames, [path[0]], {**small, "predict": "velocity"}, first=1)
    run_tracking(s2, ArraySource(frames), cam2.id, ids2, "forward", 1, 1, 30)
    kept = s2.find(ids2[0]).tracks[cam2.id]
    assert len(kept.frames) == 30
    assert np.hypot(*(kept.xy - path).T).max() < GATE_PX
    good_no_pred = np.hypot(*(lost.xy - path[lost.frames - 1]).T) < 0.5
    assert len(lost.frames) < 30 or not good_no_pred.all()


def test_quality_stop_and_leaving_the_frame(shot):
    frames = {f: shot.frames[f].copy() for f in range(1001, 1021)}
    frames[1011][...] = 0.4  # a blank frame: quality collapses
    x, y = shot.truth[0, 0]
    s, cam, ids = _scene(frames, [(x, y), (12.0, 180.0)], {"min_quality": 0.7, "predict": "none"})
    run = run_tracking(s, ArraySource(frames), cam.id, ids, "forward", 1001, 1001, 1020)
    t = s.find(ids[0]).tracks[cam.id]
    assert t.frames.max() == 1010
    assert "quality" in run.results[ids[0]].stopped
    assert "left the frame" in run.results[ids[1]].stopped


def test_cancel_keeps_what_was_tracked(shot):
    import threading

    sub = {f: shot.frames[f] for f in range(1001, 1041)}
    s, cam, ids = _scene(sub, shot.truth[:2, 0])
    cancel = threading.Event()

    def progress(info):
        if info["frame"] >= 1010:
            cancel.set()

    run = run_tracking(s, ArraySource(sub), cam.id, ids, "forward", 1001, 1001, 1040, progress, cancel)
    assert run.cancelled
    t = s.find(ids[0]).tracks[cam.id]
    assert 1008 <= t.frames.max() < 1040
    assert "stopped by the artist" in run.summary()


def test_template_update_modes(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1041)}
    counts = {}
    refresh = 0.999
    for mode in ("fixed", "every", "drift"):
        s, cam, ids = _scene(sub, shot.truth[:1, 0], {"template": mode, "refresh_quality": refresh})
        run = TrackRun.prepare(s.project, cam.id, ids, "forward", 1001, 1001, 1040)
        run.execute(ArraySource(sub))
        counts[mode] = run.jobs["forward"][0].tracker.template_updates
        s.batch(run.label, run.commands(s.project))
        assert len(s.find(ids[0]).tracks[cam.id].frames) == 40
        if mode == "fixed":   # refresh whenever a frame matches worse than the median
            refresh = float(np.median(s.find(ids[0]).curves[quality_channel(cam.id)].values[1:]))
    assert counts["fixed"] == 1
    assert counts["every"] == 40
    assert 1 < counts["drift"] < 40


def test_keys_restart_the_run_and_are_never_overwritten(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1031)}
    x, y = shot.truth[0, 0]
    s, cam, ids = _scene(sub, [(x, y)])
    off = shot.truth[0, 14] + [0.3, 0.0]  # a deliberately offset key on 1015
    s.set_track(ids[0], cam.id, Track2D([1001, 1015], [(x, y), off], [True, True], [True, True]))
    run_tracking(s, ArraySource(sub), cam.id, ids, "forward", 1001, 1001, 1030)
    t = s.find(ids[0]).tracks[cam.id]
    i = int(np.searchsorted(t.frames, 1015))
    assert t.keyed[i] and np.allclose(t.xy[i], off)
    # after the key the run follows the key's offset
    assert abs((t.xy[-1] - shot.truth[0, 29])[0] - 0.3) < 0.1


def test_masks_pause_tracking(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1041)}
    x, y = shot.truth[0, 0]
    s, cam, ids = _scene(sub, [(x, y)])
    box = [[x - 15, y - 15], [x + 15, y - 15], [x + 15, y + 15], [x - 15, y + 15]]
    _mid, cmd = add_mask_cmd(new_mask(cam.id, box, 1001, 1010, 1014))
    s.run(cmd)
    run_tracking(s, ArraySource(sub), cam.id, ids, "forward", 1001, 1001, 1040)
    t = s.find(ids[0]).tracks[cam.id]
    assert len(t.frames) == 40
    hidden = t.frames[~t.valid]
    assert hidden.tolist() == list(range(1010, 1015))
    good = t.valid
    err = np.hypot(*(t.xy[good] - shot.truth[0, t.frames[good] - 1001]).T)
    assert err.max() < GATE_PX


def test_locked_points_are_skipped(shot):
    sub = {f: shot.frames[f] for f in range(1001, 1006)}
    s, cam, ids = _scene(sub, shot.truth[:1, 0])
    s.set_locked(ids[0], ["track2d"])
    run = TrackRun.prepare(s.project, cam.id, ids, "forward", 1001, 1001, 1005)
    assert run.point_count == 0 and "locked" in run.skipped[0]


def test_image_controls_change_the_tracking_image_not_the_plate():
    from rexjaw.core.scene import Camera
    from rexjaw.core.track.image import FrameView, ImageRecipe

    rgba = np.zeros((4, 4, 4), np.float16)
    rgba[..., 0] = 0.5
    rgba[..., 1] = 0.25
    before = rgba.copy()
    cam = Camera(ic_channel="green", ic_exposure=1.0)
    r = ImageRecipe.for_camera(cam, "controls")
    img = FrameView(rgba).crop(0, 0, 4, 4, r)
    assert np.allclose(img, 0.5, atol=1e-3)
    raw = FrameView(rgba).crop(-2, -2, 2, 2, ImageRecipe.for_camera(cam, "raw", "red"))
    assert raw.shape == (4, 4) and np.allclose(raw, 0.5)
    inv = FrameView(rgba).crop(0, 0, 4, 4, ImageRecipe("controls", "red", invert=True))
    assert np.allclose(inv, 0.5, atol=1e-3)
    assert np.array_equal(rgba, before)


def test_extrapolate_using_neighboring_points(shot):
    """Extrapolate Tracking Position: Using Neighboring Points still tracks the
    shot to the gate, predicting each point from the motion of the others."""
    s, cam, ids = _scene(shot.frames, shot.truth[:, 0])
    run = TrackRun.prepare(s.project, cam.id, ids, "forward", 1001, 1001, 1001 + len(shot.frames) - 1)
    run.neighbors = True
    run.execute(ArraySource(shot.frames))
    s.batch(run.label, run.commands(s.project))
    errs = _errors(s, cam, ids, shot.truth, 1001)
    assert all(len(e) == len(shot.frames) for e in errs)
    assert max(float(np.max(e)) for e in errs) < GATE_PX
    assert any(j.tracker.neighbor_step is not None for js in run.jobs.values() for j in js)
