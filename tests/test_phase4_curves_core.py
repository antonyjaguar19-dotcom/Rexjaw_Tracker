"""Phase 4 core: tangents, channels, key edits, filters, locks (no Qt)."""
import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.curves import edit, filters, keys
from rexjaw.core.curves import tangents as tg
from rexjaw.core.curves.channels import (
    ChannelData, ChannelRef, commit, error_channel, is_locked, node_channels, read, set_lock, track_channel,
)
from rexjaw.core.scene import Curve, Track2D


def _scene():
    s = Session()
    lens = s.add_lens(focal_mm=35)
    cam = s.add_camera(lens_id=lens.id, first_frame=1, last_frame=120)
    g = s.add_group("camera", camera_id=cam.id)
    p = s.add_point(g.id)
    return s, lens, cam, p


# ------------------------------------------------------------------ tangents


def test_auto_tangents_match_legacy_and_modes_evaluate():
    f, v = [0, 4, 10, 15], [0.0, 3.0, -1.0, 2.0]
    x = np.linspace(-2, 17, 200)
    for interp in Curve.INTERPS:
        legacy = Curve(f, v, interp).evaluate(x)
        # auto (code 0) everywhere goes through the old path
        assert np.array_equal(Curve(f, v, interp, np.zeros(4, np.int8)).evaluate(x), legacy)
        # one explicit auto-equivalent key forces the tangent path: same numbers
        t = np.array([tg.LINEAR if interp == "linear" else tg.STEP if interp == "step" else 0] * 4, np.int8)
        if interp != "spline":
            assert np.allclose(Curve(f, v, "spline", t).evaluate(x), legacy)
    flat = Curve(f, v, "linear", [tg.FLAT] * 4)
    assert flat.evaluate(4) == 3.0
    h = 1e-4
    assert abs(flat.evaluate(4 + h) - flat.evaluate(4 - h)) < 1e-6   # zero slope at the key
    step = Curve(f, v, "linear", [tg.STEP] * 4)
    assert step.evaluate(9.99) == 3.0 and step.evaluate(10) == -1.0
    br = Curve(f, v, "linear", [tg.BROKEN] * 4, [[np.nan, np.nan], [1.0, -2.0], [np.nan] * 2, [np.nan] * 2])
    assert (br.evaluate(4 + h) - 3.0) / h == pytest.approx(-2.0, abs=1e-2)
    assert (3.0 - br.evaluate(4 - h)) / h == pytest.approx(1.0, abs=1e-2)


def test_tangents_save_and_load(tmp_path):
    s, lens, cam, p = _scene()
    c = Curve([1, 5, 9], [0.0, 2.0, 1.0], "spline", [0, tg.BROKEN, tg.FLAT], [[np.nan] * 2, [0.5, -1.0], [np.nan] * 2])
    s.set_curve(cam.id, "rx", c)
    s.set_curve(cam.id, "ry", Curve([1, 2], [1.0, 2.0]))
    path = s.save(tmp_path / "t.rjt")
    s2 = Session()
    s2.open(path)
    assert s2.find(cam.id).curves["rx"] == c
    assert s2.find(cam.id).curves["ry"].tangents is None


# ------------------------------------------------------------------ channels


def test_channel_discovery_names_and_tracks():
    s, lens, cam, p = _scene()
    s.set_track(p.id, cam.id, Track2D([1, 2, 3], [[1, 2], [3, 4], [5, 6]], [True, True, False]))
    s.set_data(p.id, "errors", {cam.id: Curve([1, 2], [0.1, 0.2])})
    s.set_curve(p.id, f"quality:{cam.id}", Curve([1, 2, 3], [1.0, 0.9, 0.8]))
    s.set_data(lens.id, "dynamic", {"k2": {"by": "focal", "focal": [20, 50], "values": [0.1, 0.2]}})
    chs = node_channels(s.project, p)
    assert track_channel("x", cam.id) in chs and error_channel(cam.id) in chs and f"quality:{cam.id}" in chs
    assert node_channels(s.project, cam)[:7] == ["tx", "ty", "tz", "rx", "ry", "rz", "focal"]
    assert "dyn:k2" in node_channels(s.project, lens)
    dyn = read(s.project, ChannelRef(lens.id, "dyn:k2"))
    assert len(dyn) == 120 and dyn.values[0] == pytest.approx(0.1 + 0.1 * 15 / 30, abs=1e-6)
    ry = read(s.project, ChannelRef(p.id, track_channel("y", cam.id)))
    assert ry.is_track and ry.values.tolist() == [2, 4, 6] and ry.valid.tolist() == [True, True, False]
    assert np.isnan(ry.evaluate([3])[0])
    # read-only channels refuse edits
    for ch in (error_channel(cam.id), f"quality:{cam.id}"):
        res = edit.run(s, [ChannelRef(p.id, ch)], lambda r, d: keys.offset(d, None, 1), "x")
        assert res.skipped and not res.changed


def test_track_edit_writes_back_one_axis():
    s, lens, cam, p = _scene()
    s.set_track(p.id, cam.id, Track2D([1, 2, 3], [[1, 2], [3, 4], [5, 6]], [True] * 3, [True, False, False]))
    rx = ChannelRef(p.id, track_channel("x", cam.id))
    edit.run(s, [rx], lambda r, d: keys.offset(d, [2], 10.0), "Offset")
    t = p.tracks[cam.id]
    assert t.xy[:, 0].tolist() == [1, 13, 5] and t.xy[:, 1].tolist() == [2, 4, 6]
    # inserting a key on x at a new frame adds a sample; y is interpolated
    edit.run(s, [rx], lambda r, d: keys.insert_key(d, 5, 9.0), "Key")
    t = p.tracks[cam.id]
    assert t.frames.tolist() == [1, 2, 3, 5] and t.xy[3].tolist() == [9.0, 6.0] and t.keyed[3]
    s.undo()
    s.undo()
    assert p.tracks[cam.id].xy[:, 0].tolist() == [1, 3, 5]


def test_track2d_lock_covers_both_axes():
    s, lens, cam, p = _scene()
    s.set_track(p.id, cam.id, Track2D([1, 2], [[1, 2], [3, 4]], [True, True]))
    rx, ry = ChannelRef(p.id, track_channel("x", cam.id)), ChannelRef(p.id, track_channel("y", cam.id))
    assert set_lock(s, [rx], True) == 1
    assert "track2d" in p.locked and is_locked(s.project, ry)
    res = edit.run(s, [rx, ry], lambda r, d: keys.offset(d, None, 1.0), "x")
    assert not res.changed and len(res.skipped) == 2
    s.set_locked(p.id, ["track2d"], False)
    assert not is_locked(s.project, rx)


# ------------------------------------------------------------------ key edits


def test_insert_delete_move_scale_snap():
    d = ChannelData([1, 5, 9], [0.0, 4.0, 0.0])
    d2 = keys.insert_key(d, 3)
    assert d2.frames.tolist() == [1, 3, 5, 9] and d2.values[1] == pytest.approx(2.0)
    assert keys.delete_keys(d2, [3, 9]).frames.tolist() == [1, 5]
    m, sel = keys.move_keys(d, [5], 4, 1.0)   # onto the key at 9: replaces it
    assert m.frames.tolist() == [1, 9] and m.values.tolist() == [0.0, 5.0] and sel == {9}
    sc, sel = keys.scale_keys(d, None, 2.0, 0.5, 1, 0.0)
    assert sc.frames.tolist() == [1, 9, 17] and sc.values.tolist() == [0.0, 2.0, 0.0]
    sn, sel = keys.snap_to_frame(d, [5, 9], 20)
    assert sn.frames.tolist() == [1, 20, 24] and sel == {20, 24}
    t = keys.set_tangent(d, [5], "flat")
    assert t.tangents.tolist() == [0, tg.FLAT, 0]
    b = keys.set_slope(keys.set_tangent(d, [5], "broken"), 5, 3.0, 1)
    assert b.slopes[1, 1] == 3.0 and b.tangents[1] == tg.BROKEN
    u = keys.set_slope(d, 5, 2.0, 0)
    assert u.tangents[1] == tg.SMOOTH and u.slopes[1].tolist() == [2.0, 2.0]


def test_curve_maths_offset_scale_average_copy_paste():
    a = ChannelData([1, 2, 3], [1.0, 2.0, 3.0])
    b = ChannelData([1, 2, 3], [3.0, 4.0, 5.0])
    assert keys.offset(a, [2], 1.5).values.tolist() == [1.0, 3.5, 3.0]
    assert keys.scale_values(a, None, 2.0).values.tolist() == [0.0, 2.0, 4.0]
    assert keys.average(a, b).values.tolist() == [2.0, 3.0, 4.0]
    clip = keys.copy_keys(a, [2, 3])
    p = keys.paste(b, clip, 10)
    assert p.frames.tolist() == [1, 2, 3, 10, 11] and p.values[-2:].tolist() == [2.0, 3.0]
    assert keys.paste(b, clip).values.tolist() == [3.0, 2.0, 3.0]   # in place


# ------------------------------------------------------------------ filters


def _noisy(n=200, seed=1):
    rng = np.random.default_rng(seed)
    f = np.arange(1, n + 1)
    clean = 10 * np.sin(f / 25.0) + 0.05 * f
    return f, clean, clean + rng.normal(0, 0.5, n)


@pytest.mark.parametrize("name,params", [("gaussian", {"sigma": 3}), ("fourier", {"period": 12}),
                                         ("median", {"window": 7})])
def test_smoothing_filters_reduce_noise(name, params):
    f, clean, noisy = _noisy()
    out = filters.apply(ChannelData(f, noisy), name, params)
    assert np.sqrt(np.mean((out.values - clean) ** 2)) < 0.6 * np.sqrt(np.mean((noisy - clean) ** 2))
    # a straight line goes through unchanged (no end pull)
    line = ChannelData(f, 0.3 * f + 2)
    if name != "median":
        assert np.allclose(filters.apply(line, name, params).values, line.values, atol=1e-6)


def test_filter_range_and_track_runs():
    f, clean, noisy = _noisy(60)
    d = ChannelData(f, noisy)
    out = filters.apply(d, "gaussian", {"sigma": 2}, (20, 30))
    changed = out.values != d.values
    assert changed[19:30].all() and not changed[:19].any() and not changed[30:].any()
    valid = np.ones(60, bool)
    valid[30] = False
    t = ChannelData(f, noisy, valid, is_track=True)
    out = filters.apply(t, "gaussian", {"sigma": 4})
    assert out.values[30] == noisy[30]   # invalid sample untouched
    # each run is smoothed on its own: same as filtering the run alone
    run = filters.apply(ChannelData(f[:30], noisy[:30], is_track=True), "gaussian", {"sigma": 4})
    assert np.allclose(out.values[:30], run.values)


def test_reduce_and_bake():
    f = np.arange(0, 101)
    v = np.where(f < 50, f * 0.1, 5.0 + (f - 50) * -0.05)
    d = ChannelData(f, v, interp="linear")
    r = filters.apply(d, "reduce", {"tolerance": 1e-6})
    assert len(r) <= 4 and np.allclose(r.evaluate(f), v, atol=1e-6)
    sparse = ChannelData([1, 11], [0.0, 10.0], interp="linear", tangents=[tg.FLAT, tg.FLAT])
    b = filters.apply(sparse, "bake", {"step": 1})
    assert b.frames.tolist() == list(range(1, 12)) and b.tangents is None
    assert np.allclose(b.values, sparse.evaluate(np.arange(1, 12)))


# ------------------------------------------------------------------ gates


def _noisy_rotation(s, cam):
    f, clean, noisy = _noisy(150, seed=7)
    s.set_curve(cam.id, "rz", Curve(f, noisy * 3, "spline"))
    s.set_curve(cam.id, "ry", Curve(f, noisy, "linear"))
    s.undo_stack.set_clean()
    return f


def test_gate_preview_then_cancel_leaves_curve_unchanged():
    s, lens, cam, p = _scene()
    _noisy_rotation(s, cam)
    before = cam.curves["rz"].copy()
    depth = s.undo_stack.depth
    refs = [ChannelRef(cam.id, "rz")]
    for name in filters.FILTERS:
        preview, skipped = edit.compute(s.project, refs, lambda r, d, n=name: filters.apply(d, n))
        assert not skipped and ChannelRef(cam.id, "rz") in preview
    # cancel = drop the preview
    assert cam.curves["rz"] == before and s.undo_stack.depth == depth and not s.dirty


def test_gate_apply_then_undo_restores_bit_for_bit():
    s, lens, cam, p = _scene()
    _noisy_rotation(s, cam)
    before = {ch: (c.frames.tobytes(), c.values.tobytes(), c.interp) for ch, c in cam.curves.items()}
    refs = [ChannelRef(cam.id, "rz"), ChannelRef(cam.id, "ry")]
    depth = s.undo_stack.depth
    for name in ("gaussian", "fourier", "median"):
        res = edit.run(s, refs, lambda r, d, n=name: filters.apply(d, n), name)
        assert res.changed, name
        assert s.undo_stack.depth == depth + 1   # one filter = one undo step
        s.undo()
        after = {ch: (c.frames.tobytes(), c.values.tobytes(), c.interp) for ch, c in cam.curves.items()}
        assert after == before, name
        assert cam.curves["rz"].tangents is None
    # reduce and bake on sparse keys change the key structure; undo restores it
    s.set_curve(cam.id, "rx", Curve([1, 40, 90], [0.0, 5.0, 1.0], "spline", [0, 2, 5],
                                    [[np.nan] * 2, [np.nan] * 2, [0.1, -0.3]]))
    rx_before = cam.curves["rx"].copy()
    for name in ("bake", "reduce"):
        res = edit.run(s, [ChannelRef(cam.id, "rx")], lambda r, d, n=name: filters.apply(d, n), name)
        if name == "bake":
            assert res.changed and len(cam.curves["rx"]) == 90
            s.undo()
        assert cam.curves["rx"] == rx_before


def test_gate_locked_channel_survives_every_filter_and_tool():
    s, lens, cam, p = _scene()
    f = _noisy_rotation(s, cam)
    s.set_track(p.id, cam.id, Track2D(f, np.c_[f * 1.0, f * 2.0], np.ones(len(f), bool)))
    s.set_locked(cam.id, ["rz"])
    s.set_locked(p.id, ["track2d"])
    rz = ChannelRef(cam.id, "rz")
    ry = ChannelRef(cam.id, "ry")
    tx, ty = ChannelRef(p.id, track_channel("x", cam.id)), ChannelRef(p.id, track_channel("y", cam.id))
    locked = (rz, tx, ty)
    snap = (cam.curves["rz"].copy(), p.tracks[cam.id].copy())
    clip = keys.copy_keys(read(s.project, ry), None)
    other = read(s.project, ry)
    tools = {f"filter:{n}": (lambda r, d, n=n: filters.apply(d, n)) for n in filters.FILTERS}
    tools.update({
        "insert": lambda r, d: keys.insert_key(d, 200, 1.0),
        "delete": lambda r, d: keys.delete_keys(d, [5, 6]),
        "move": lambda r, d: keys.move_keys(d, [10], 3, 2.0)[0],
        "scale": lambda r, d: keys.scale_keys(d, None, 1.5, 2.0, 1, 0)[0],
        "snap": lambda r, d: keys.snap_to_frame(d, [10], 1)[0],
        "tangent": lambda r, d: keys.set_tangent(d, None, "flat"),
        "slope": lambda r, d: keys.set_slope(d, 10, 5.0, 1),
        "offset": lambda r, d: keys.offset(d, None, 1.0),
        "scale_values": lambda r, d: keys.scale_values(d, None, 3.0),
        "average": lambda r, d: keys.average(d, other),
        "paste": lambda r, d: keys.paste(d, clip, 50),
        "valid": lambda r, d: keys.set_valid(d, [3, 4], False),
    })
    for name, fn in tools.items():
        res = edit.run(s, [*locked, ry], fn, name)
        assert set(locked) <= set(res.skipped), name
        assert cam.curves["rz"] == snap[0] and p.tracks[cam.id] == snap[1], name
        # bypassing edit.compute: commit() itself refuses locked channels
        forced = {r: fn(r, read(s.project, r)) for r in locked}
        assert not commit(s, forced, name).changed
        assert cam.curves["rz"] == snap[0] and p.tracks[cam.id] == snap[1], name
    assert s.undo_stack.depth > 0   # the unlocked channel was edited all along
