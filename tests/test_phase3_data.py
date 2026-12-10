"""Phase 3: point state, weights, sets, settings and masks data (all undoable)."""
import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.project_io import load_project
from rexjaw.core.scene import Track2D
from rexjaw.core.track import data as D
from rexjaw.core.track import masks as Mk
from rexjaw.core.track import weights as W
from rexjaw.core.track.weights import fade_values, frame_weight


@pytest.fixture()
def scene():
    s = Session()
    cam = s.add_camera()
    g = s.add_group("camera", camera_id=cam.id)
    p = s.add_point(g.id)
    f = np.arange(1, 21)
    s.set_track(p.id, cam.id, Track2D(f, np.stack([f * 1.0, f * 2.0], 1), np.ones(20, bool),
                                      np.isin(f, [1, 20])))
    return s, cam, g, p


def test_valid_toggle_and_end_track(scene):
    s, cam, _g, p = scene
    s.batch("v", D.set_valid_cmds(s.project, p, cam.id, [5, 6, 7], False))
    t = p.tracks[cam.id]
    assert not t.valid[4:7].any() and t.valid[7]
    s.batch("t", D.set_valid_cmds(s.project, p, cam.id, [6, 99], None))  # 99 has no data: skipped
    assert p.tracks[cam.id].valid[5]
    s.batch("e", D.end_track_cmds(s.project, p, cam.id, 15))
    assert not p.tracks[cam.id].valid[15:].any() and p.tracks[cam.id].valid[14]
    for _ in range(3):
        s.undo()
    assert p.tracks[cam.id].valid.all()


def test_keys_toggle_place_and_interpolate(scene):
    s, cam, _g, p = scene
    s.batch("k", D.toggle_key_cmds(s.project, p, cam.id, 10))
    assert p.tracks[cam.id].keyed[9]
    s.batch("k", D.set_key_cmds(s.project, p, cam.id, 30, (100.0, 50.0)))
    t = p.tracks[cam.id]
    assert t.frames[-1] == 30 and t.keyed[-1] and t.at(30) == (100.0, 50.0)
    assert p.curves[D.quality_channel(cam.id)].evaluate(30) == 1.0
    filled = D.interpolate_keys(t, spline=False)
    assert set(range(21, 30)) <= set(filled.frames.tolist())
    i = int(np.searchsorted(filled.frames, 25))
    assert np.allclose(filled.xy[i], [20 + (100 - 20) * 0.5, 40 + (50 - 40) * 0.5])
    assert not filled.keyed[i]


def test_delete_range_keeps_keys_when_asked(scene):
    s, cam, _g, p = scene
    s.batch("d", D.delete_range_cmds(s.project, p, cam.id, 1, 20, keys_too=False))
    assert p.tracks[cam.id].frames.tolist() == [1, 20]
    s.batch("d", D.delete_range_cmds(s.project, p, cam.id, 1, 20))
    assert cam.id not in p.tracks
    s.undo()
    s.undo()
    assert len(p.tracks[cam.id].frames) == 20


def test_fade_values_and_weight_curve(scene):
    s, cam, _g, p = scene
    t = Track2D(np.r_[1:11, 13:17], np.zeros((14, 2)), np.r_[np.ones(10), np.ones(4)].astype(bool))
    w = fade_values(t, 3, 2)
    assert w[:4].tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert w[9] == pytest.approx(1 / 3) and w[8] == pytest.approx(2 / 3)
    assert w[10] == pytest.approx(0.25)    # the gap starts a new run
    # fade lengths switch timeline weight blending on for every camera of the point;
    # the weights follow track edits by themselves (nothing is baked)
    s.batch("fade", D.weight_cmds(p, 4, 4))
    s.batch("v", D.set_valid_cmds(s.project, p, cam.id, [10], False))
    assert D.weight_channel(cam.id) not in p.curves
    assert frame_weight(p, cam.id, 1) == pytest.approx(0.2) and frame_weight(p, cam.id, 10) == 0.0
    s.batch("w", W.settings_cmds(p, [cam.id], weight=2.0))
    assert frame_weight(p, cam.id, 5) == pytest.approx(2.0)
    assert frame_weight(p, cam.id, 9) == pytest.approx(2.0 * 0.2)   # end of the run 1..9
    assert frame_weight(p, cam.id, 10) == 0.0
    s.set_attr(p.id, "passive", True)
    assert frame_weight(p, cam.id, 5) == 0.0


def test_settings_overrides_defaults_and_undo(scene):
    s, _cam, _g, p = scene
    assert D.settings_for(s.project, p.id).pattern_w == 21.0
    s.run(D.set_default_settings_cmd(s.project, pattern_w=31, mode="marker"))
    assert D.settings_for(s.project, p.id).mode == "marker"
    s.batch("x", D.set_point_settings_cmds(s.project, [p.id], mode="corner", hidden=True))
    st = D.settings_for(s.project, p.id)
    assert (st.mode, st.pattern_w) == ("corner", 31.0) and D.is_hidden(s.project, p.id)
    with pytest.raises(ValueError):
        D.set_point_settings_cmds(s.project, [p.id], mode="neural")
    s.undo()
    assert D.settings_for(s.project, p.id).mode == "marker" and not D.is_hidden(s.project, p.id)
    s.undo()
    assert "track" not in s.project.extra or not s.project.extra["track"].get("defaults")


def test_point_sets_and_masks_round_trip(scene, tmp_path):
    s, cam, g, p = scene
    q = s.add_point(g.id)
    s.run(D.set_point_set_cmd("Ground", [p.id, q.id, p.id]))
    assert D.point_sets(s.project) == {"Ground": [p.id, q.id]}
    s.remove([q.id])
    assert D.point_sets(s.project)["Ground"] == [p.id]
    poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
    m = Mk.new_mask(cam.id, poly, 5, 1, 100, "Pole")
    m = Mk.keyed_mask(m, 15, [[10, 0], [20, 0], [20, 10], [10, 10]])
    mid, cmd = Mk.add_mask_cmd(m)
    s.run(cmd)
    ms = Mk.MaskSet(list(Mk.masks_for(s.project, cam.id).values()))
    assert ms.covered(5, 5, 5) and not ms.covered(15, 5, 5) and ms.covered(10, 12, 5)
    s.set_locked(p.id, [D.LOCK_CHANNEL])
    s.save(tmp_path / "t.rjt")
    proj = load_project(tmp_path / "t.rjt")
    assert D.point_sets(proj) == {"Ground": [p.id]}
    assert mid in Mk.masks_for(proj, cam.id)
    assert D.is_locked(proj.find(p.id))
    s.run(Mk.set_mask_cmd(mid, None))
    assert not Mk.masks_for(s.project, cam.id)
    s.undo()
    assert Mk.masks_for(s.project, cam.id)
