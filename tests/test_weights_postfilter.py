"""Per-camera point weights (static and animated), post filters on camera /
object paths, and locked frame ranges respected by Calc and the filters."""
import numpy as np
import pytest

from rexjaw.core.commands import SetCurve, SetLocked
from rexjaw.core.curves import channels as CH
from rexjaw.core.curves import frame_locks as FL
from rexjaw.core.project_io import load_project, save_project
from rexjaw.core.scene import Curve
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve import postfilter as PF
from rexjaw.core.solve.build import build_problem
from rexjaw.core.track import weights as W
from tests.test_phase5_solver import _cam, shot


@pytest.fixture(scope="module")
def solved():
    s, _truth, _pts = shot(noise=0.5)
    s.batch("calc", solve(s.project).commands())
    return s


# ------------------------------------------------------------------ weights


def test_weight_settings_per_camera_and_old_projects(solved):
    p = solved.project
    pt = next(iter(p.points()))
    cam = _cam(solved)
    # no settings: the point's own weight on every camera (old projects keep their solve)
    pt.weight = 2.5
    assert W.static_weight(pt, cam.id) == 2.5
    pt.weight = 1.0
    solved.batch("w", W.settings_cmds(pt, [cam.id], weight=150.0))       # clipped to 0..100
    assert W.static_weight(pt, cam.id) == 100.0
    assert W.static_weight(pt, "other") == 1.0
    solved.undo()
    assert W.static_weight(pt, cam.id) == 1.0
    with pytest.raises(KeyError):
        W.settings_cmds(pt, [cam.id], bogus=1)


def test_animated_weights_stack_and_curve_replaces_static(solved):
    p = solved.project
    cam = _cam(solved)
    pt = max((q for q in p.points() if cam.id in q.tracks), key=lambda q: int(q.tracks[cam.id].valid.sum()))
    t = pt.tracks[cam.id]
    fr = t.frames[t.valid]
    fade = W.fade_values(t, 3, 0)[t.valid]
    solved.batch("w", W.settings_cmds(pt, [cam.id], weight=4.0, timeline=True, fade_in=3, fade_out=0))
    w = W.frame_weights(pt, cam.id, fr[:5])
    assert w.tolist() == pytest.approx((4.0 * fade[:5]).tolist())
    assert fade[0] == pytest.approx(0.25)
    # keyed curve replaces the static weight (still times the fades)
    solved.batch("k", [SetCurve(pt.id, W.key_channel(cam.id), Curve([fr[0], fr[-1]], [10.0, 10.0]))]
                 + W.settings_cmds(pt, [cam.id], curve=True))
    assert W.frame_weight(pt, cam.id, int(fr[4])) == pytest.approx(10.0 * fade[4])
    # position blending: a point on the border gets 0
    size = (cam.width or 1920, cam.height or 1080)
    assert W.border_factor([[0.0, 500.0], [960, 540]], *size, 10.0).tolist() == [0.0, 1.0]
    # automatic: quality below the minimum -> 0
    assert W.quality_factor([0.5, 0.8, 1.0], 0.6).tolist() == pytest.approx([0.0, 0.5, 1.0])
    solved.undo()
    solved.undo()


def test_solve_uses_frame_weights_and_drops_zero(solved):
    p = solved.project
    cam = _cam(solved)
    pt = next(q for q in p.points() if cam.id in q.tracks)
    b0 = build_problem(p, SolveOptions(refine=True))
    n0 = b0.problem.n_obs
    solved.batch("w", W.settings_cmds(pt, [cam.id], weight=7.5))
    b = build_problem(p, SolveOptions(refine=True))
    i = b.problem.point_ids.index(pt.id)
    assert np.allclose(b.problem.o_w[b.problem.o_pt == i], 7.5)
    solved.batch("w0", W.settings_cmds(pt, [cam.id], weight=0.0))
    b = build_problem(p, SolveOptions(refine=True))
    assert pt.id not in b.problem.point_ids
    assert b.problem.n_obs < n0
    solved.undo()
    solved.undo()


def test_curve_editor_weight_channels(solved):
    p = solved.project
    cam = _cam(solved)
    pt = next(q for q in p.points() if cam.id in q.tracks)
    chans = CH.node_channels(p, pt)
    assert f"weight:{cam.id}" in chans and f"wkey:{cam.id}" in chans
    ref = CH.ChannelRef(pt.id, f"weight:{cam.id}")
    assert ref.readonly
    d = CH.read(p, ref)
    assert d is not None and np.allclose(d.values[pt.tracks[cam.id].valid], 1.0)
    assert not CH.ChannelRef(pt.id, f"wkey:{cam.id}").readonly
    assert CH.ChannelRef(cam.id, "raw:tx").readonly


# -------------------------------------------------------------- post filters


def test_filters_reduce_noise_and_keep_trends():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 120)
    clean = 3 * x + np.sin(x)
    noisy = clean + rng.normal(0, 0.3, len(x))
    spike = clean.copy()
    spike[50] += 20
    for kind in ("smooth", "fourier"):
        out = PF.filter_values(noisy, kind, 60)
        assert np.std(out - clean) < 0.6 * np.std(noisy - clean), kind
        assert np.allclose(PF.filter_values(noisy, kind, 0), noisy)
    assert abs(PF.filter_values(spike, "median", 30)[50] - clean[50]) < 1.0
    # angles across +-180 are unwrapped before filtering
    ang = np.r_[np.linspace(170, 179, 10), np.linspace(-179, -170, 10)]
    out = PF.filter_values(ang, "smooth", 50, angle=True)
    assert np.all(np.abs(np.diff(out)) < 5)


def test_postfilter_raw_refilter_hand_edit_and_locks():
    s, _truth, _pts = shot(noise=0.5)
    s.batch("calc", solve(s.project).commands())
    cam = _cam(s)
    raw_tx = cam.curves["tx"].copy()
    s.batch("pf", PF.apply_cmds(cam, {"tx": ("smooth", 60), "ry": ("median", 40)}))
    assert PF.raw_channel("tx") in cam.curves and cam.curves[PF.raw_channel("tx")] == raw_tx
    assert cam.curves["tx"] != raw_tx
    # a stronger value re-filters from the raw solve, not from the filtered keys
    s.batch("pf2", PF.apply_cmds(cam, {"tx": ("smooth", 30)}))
    assert np.allclose(cam.curves["tx"].values, PF.filter_values(raw_tx.values, "smooth", 30))
    assert PF.hand_edited(cam) == []
    c = cam.curves["tx"].copy()
    c.values[10] += 1.0
    s.batch("hand", [SetCurve(cam.id, "tx", c)])
    assert PF.hand_edited(cam) == ["tx"]
    # filter off: back to the raw solve, raw dropped
    s.batch("off", PF.apply_cmds(cam, {"tx": ("off", 0), "ry": ("off", 0)}))
    assert cam.curves["tx"] == raw_tx and PF.raw_channel("tx") not in cam.curves
    # Calc filters automatically and reports the cost
    s.batch("on", PF.apply_cmds(cam, {"tz": ("fourier", 50)}))
    r = solve(s.project, SolveOptions(refine=True))
    pf = r.report.extra["postfilter"]
    assert pf["channels"] == [f"{cam.name}: tz"] and pf["filtered_px"] >= pf["raw_px"] - 1e-6
    s.batch("calc", r.commands())
    assert PF.hand_edited(cam) == []
    # a locked channel is neither solved nor filtered
    s.run(SetLocked(cam.id, ["tz"], True))
    before = cam.curves["tz"].copy()
    r = solve(s.project, SolveOptions(refine=True))
    s.batch("calc", r.commands())
    assert cam.curves["tz"] == before
    assert PF.apply_cmds(cam, {}) == [] or all(getattr(c, "channel", "") != "tz" for c in PF.apply_cmds(cam, {}))


# ------------------------------------------------------------- frame locks


def test_frame_lock_ranges():
    s, _truth, _pts = shot(noise=0.5)
    cam = _cam(s)
    s.batch("a", FL.set_frames_cmds(cam, "ty", [5, 6, 7, 9, 10], True))
    assert FL.ranges(cam, "ty") == [(5, 7), (9, 10)]
    s.batch("b", FL.set_frames_cmds(cam, "ty", [8], True))
    assert FL.ranges(cam, "ty") == [(5, 10)]
    s.batch("c", FL.set_frames_cmds(cam, "ty", [7], False))
    assert FL.ranges(cam, "ty") == [(5, 6), (8, 10)]
    assert FL.mask(cam, "ty", [4, 5, 7, 10]).tolist() == [False, True, False, True]
    assert FL.set_frames_cmds(cam, "kx", [1], True) == []          # not a lockable channel
    idx, tv, tw = FL.join_targets(np.arange(10), np.arange(10.0) * 2, np.isin(np.arange(10), [4, 5]))
    assert set(idx.tolist()) == {1, 2, 3, 6, 7, 8}
    assert np.allclose(tv, 2.0 * idx)                               # the locked path carried on
    assert tw.max() < 1.0


def test_calc_keeps_locked_frames_and_joins_smoothly():
    s, _truth, _pts = shot(noise=0.5)
    s.batch("calc", solve(s.project).commands())
    cam = _cam(s)
    c = cam.curves["ty"].copy()
    m = (c.frames >= 20) & (c.frames <= 30)
    c.values[m] += 3.0                                              # a hand-made bump
    s.batch("bump", [SetCurve(cam.id, "ty", c)] + FL.set_frames_cmds(cam, "ty", range(20, 31), True))
    want = cam.curves["ty"].evaluate(np.arange(20, 31).astype(float)).copy()
    s.batch("calc", solve(s.project, SolveOptions(refine=True)).commands())
    got = cam.curves["ty"].evaluate(np.arange(15, 36).astype(float))
    assert np.allclose(got[5:16], want)
    assert np.max(np.abs(np.diff(got))) < 2.0                      # no pop at the edges
    # the post filter leaves locked frames alone too
    s.batch("pf", PF.apply_cmds(cam, {"ty": ("smooth", 80)}))
    assert np.allclose(cam.curves["ty"].evaluate(np.arange(20, 31).astype(float)), want)


def test_save_and_load_keep_weights_filters_and_locks(tmp_path):
    s, _truth, _pts = shot(noise=0.5)
    s.batch("calc", solve(s.project).commands())
    p = s.project
    cam = _cam(s)
    pt = next(q for q in p.points() if cam.id in q.tracks)
    s.batch("x", W.settings_cmds(pt, [cam.id], weight=3.0, position=True)
            + PF.apply_cmds(cam, {"rx": ("fourier", 40)}) + FL.set_frames_cmds(cam, "tx", range(3, 9), True))
    path = tmp_path / "w.rjt"
    save_project(p, path)
    q = load_project(path)
    qc, qp = q.find(cam.id), q.find(pt.id)
    assert W.settings(qp, cam.id).weight == 3.0 and W.settings(qp, cam.id).position
    assert PF.setting(qc, "rx") == ("fourier", 40.0) and PF.raw_channel("rx") in qc.curves
    assert FL.ranges(qc, "tx") == [(3, 8)]


# --------------------------------------------------------------------- UI


def test_attribute_editor_sections_and_smart_lock():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.extensions.solve_weights_ui import PostfilterBox, WeightBox
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    try:
        s0, _t, _p = shot(noise=0.5)
        s0.batch("calc", solve(s0.project).commands())
        w.session.adopt(s0.project, None, dirty=True)
        p = w.session.project
        cam = p.cameras[0]
        pts = [q for q in p.points() if cam.id in q.tracks][:2]
        w.attrs.set_selection([q.id for q in pts])
        box = next(x for x in w.attrs.extra_widgets if isinstance(x, WeightBox))
        box.weight.setValue(12.5)
        assert all(W.static_weight(q, cam.id) == 12.5 for q in pts)
        box.timeline.setChecked(True)
        assert all(W.settings(q, cam.id).timeline for q in pts)
        depth = w.session.undo_stack.depth
        box.key()
        assert W.settings(pts[0], cam.id).curve and W.key_channel(cam.id) in pts[0].curves
        assert w.session.undo_stack.depth == depth + 1
        # camera: postfilter section
        w.attrs.set_selection([cam.id])
        pf = next(x for x in w.attrs.extra_widgets if isinstance(x, PostfilterBox))
        combo, val, lock, _fr = pf.rows["tx"]
        before = cam.curves["tx"].copy()
        combo.setCurrentIndex(combo.findData("smooth"))
        val.setValue(50.0)
        # as in 3DE: the settings are stored, the curves wait for Calc / Filter Now
        assert PF.setting(cam, "tx") == ("smooth", 50.0) and PF.raw_channel("tx") not in cam.curves
        assert cam.curves["tx"] == before and PF.out_of_date(cam) == ["tx"] and PF.hand_edited(cam) == []
        pf = next(x for x in w.attrs.extra_widgets if isinstance(x, PostfilterBox))
        assert "not applied yet" in pf.status.text().lower()
        pf.b_refilter.click()                                            # Filter Now
        assert PF.raw_channel("tx") in cam.curves and cam.curves["tx"] != before and not PF.out_of_date(cam)
        # hand edit -> asked when filtering; "current" filters the edited keys
        c = cam.curves["tx"].copy()
        c.values[5] += 2.0
        w.session.batch("hand", [SetCurve(cam.id, "tx", c)])
        asked = []
        pf = next(x for x in w.attrs.extra_widgets if isinstance(x, PostfilterBox))
        pf.ask = lambda node, chans: asked.append(chans) or None        # cancel
        pf.rows["tx"][1].setValue(60.0)                                 # only stored: nothing asked
        assert asked == [] and PF.setting(cam, "tx") == ("smooth", 60.0) and cam.curves["tx"] == c
        pf = next(x for x in w.attrs.extra_widgets if isinstance(x, PostfilterBox))
        pf.ask = lambda node, chans: asked.append(chans) or None
        pf.apply({})
        assert asked == [["tx"]] and cam.curves["tx"] == c
        pf.ask = lambda node, chans: "current"
        pf.filter_and_lock()
        assert "tx" in cam.locked and PF.hand_edited(cam) == []
        # Curve Editor: Ctrl+L with keys selected locks those frames, not the channel
        ge = w.curves.graph
        ref = CH.ChannelRef(cam.id, "ty")
        ge.view.selected = {ref: {10, 11, 12}}
        assert ge.lock_targets(True) == 3
        assert FL.ranges(cam, "ty") == [(10, 12)] and "ty" not in cam.locked
        ge.view.selected = {}
        assert ge.lock_frames(False) == 0                     # nothing selected: channel lock path
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_postfilter_settings_wait_for_calc_like_3de():
    """Set the type and strength, then Alt+C: Calc filters the new solve. The
    settings alone change no curve; Filter All Curves applies them without a Calc."""
    s, _truth, _pts = shot(noise=0.5)
    s.batch("calc", solve(s.project).commands())
    cam = _cam(s)
    solved_tx = cam.curves["tx"].copy()
    s.batch("set", PF.settings_cmds(cam, {"tx": ("smooth", 60), "tz": ("fourier", 40)}))
    assert cam.curves["tx"] == solved_tx and PF.out_of_date(cam) == ["tx", "tz"]
    assert PF.hand_edited(cam) == []                       # not mistaken for edits by hand
    r = solve(s.project, SolveOptions(refine=True))        # Alt+C
    assert r.report.extra["postfilter"]["channels"] == [f"{cam.name}: tx tz"]
    s.batch("calc", r.commands())
    assert PF.raw_channel("tx") in cam.curves and not PF.out_of_date(cam) and PF.hand_edited(cam) == []
    assert np.allclose(cam.curves["tx"].values,
                       PF.filter_values(cam.curves[PF.raw_channel("tx")].values, "smooth", 60))
    # a new strength: stored, then Filter All Curves (no Calc) re-filters from the raw solve
    raw = cam.curves[PF.raw_channel("tx")].copy()
    s.batch("set", PF.settings_cmds(cam, {"tx": ("smooth", 20)}))
    assert PF.out_of_date(cam) == ["tx"]
    cmds, done = PF.filter_all_cmds(s.project)
    s.batch("all", cmds)
    assert done and np.allclose(cam.curves["tx"].values, PF.filter_values(raw.values, "smooth", 20))
    assert not PF.out_of_date(cam)
    # off: the next Calc leaves the solve unfiltered and drops the raw curve
    s.batch("off", PF.settings_cmds(cam, {"tx": ("off", 0), "tz": ("off", 0)}))
    s.batch("calc", solve(s.project, SolveOptions(refine=True)).commands())
    assert PF.raw_channel("tx") not in cam.curves and not PF.out_of_date(cam)
