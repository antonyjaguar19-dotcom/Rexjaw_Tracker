"""Phase 0 gate: two cameras and three point groups, save, quit, reopen, undo 50 steps."""
import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.scene import Track2D


def build(s: Session):
    lens = s.add_lens(focal_mm=35)
    cam_a = s.add_camera(lens_id=lens.id, last_frame=200)
    cam_b = s.add_camera(lens_id=lens.id, frame_offset=2)
    g_cam = s.add_group("camera", camera_id=cam_a.id)
    g_obj = s.add_group("object", pivot_pos=(1, 2, 3))
    g_moc = s.add_group("mocap")
    for g in (g_cam, g_obj, g_moc):
        for _ in range(3):
            s.add_point(g.id)
    return cam_a, cam_b, g_cam, g_obj, g_moc


def test_gate_save_reopen_undo_50(tmp_path):
    s = Session()
    cam_a, cam_b, g_cam, *_ = build(s)
    pt = g_cam.points[0]
    pt.tracks[cam_a.id] = Track2D([1, 2, 3], [[10, 20], [11, 21], [12.5, 22.25]], [True, True, False])

    path = s.save(tmp_path / "shot.rjt")
    assert not s.dirty

    s2 = Session()
    s2.open(path)
    assert [c.name for c in s2.project.cameras] == ["seq#1", "seq#2"]   # 3DE names
    assert [g.kind for g in s2.project.groups] == ["camera", "object", "mocap"]
    assert s2.project.groups[1].pivot_pos == (1.0, 2.0, 3.0)
    assert s2.project.cameras[1].frame_offset == 2
    assert s2.project.groups[0].points[0].tracks[cam_a.id] == pt.tracks[cam_a.id]
    assert s2.project.to_dict() == s.project.to_dict()

    # 50 edits, then 50 undos back to the saved state.
    start = s2.project.to_dict()
    cam = s2.project.cameras[0]
    for i in range(50):
        s2.set_attr(cam.id, "fps", 24.0 + i)
    assert s2.dirty
    for _ in range(50):
        assert s2.undo()
    assert s2.project.to_dict() == start
    assert not s2.dirty
    for _ in range(50):
        assert s2.redo()
    assert s2.project.cameras[0].fps == 73.0


def test_remove_clears_references_and_undoes(tmp_path):
    s = Session()
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id)
    grp = s.add_group("camera", camera_id=cam.id)
    before = s.project.to_dict()
    s.remove([lens.id, cam.id])
    assert s.project.lenses == [] and s.project.cameras == []
    assert grp.camera_id == ""
    s.undo()
    assert s.project.to_dict() == before


def test_remove_group_with_points_one_step():
    s = Session()
    grp = s.add_group("object")
    p = s.add_point(grp.id)
    s.remove([grp.id, p.id])
    assert s.project.groups == []
    s.undo()
    assert s.project.groups[0].points[0].id == p.id


def test_bad_values_rejected_without_side_effects():
    s = Session()
    cam = s.add_camera()
    depth = s.undo_stack.depth
    with pytest.raises(ValueError):
        s.set_attr(cam.id, "fps", -5)
    with pytest.raises(ValueError):
        s.add_lens(model="not-a-model")
    grp = s.add_group("object")
    with pytest.raises(ValueError):
        s.set_attr(grp.id, "kind", "camera")  # read-only
    assert s.undo_stack.depth == depth + 1
    assert len(s.project.lenses) == 0


def test_macro_rolls_back_on_failure():
    s = Session()
    cam = s.add_camera()
    with pytest.raises(ValueError):
        s.set_attrs([(cam.id, "fps", 30), (cam.id, "pixel_aspect", 99)])
    assert cam.fps == 24.0


def test_undo_limit_keeps_clean_marker_sane():
    s = Session(undo_limit=5)
    cam = s.add_camera()
    for i in range(10):
        s.set_attr(cam.id, "first_frame", i)
    assert s.undo_stack.depth == 5
    assert s.dirty


def test_newer_schema_refused(tmp_path):
    import json

    s = Session()
    path = s.save(tmp_path / "a.rjt")
    doc = json.loads(path.read_text())
    doc["project"]["schema"] = 999
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="newer"):
        Session().open(path)


def test_missing_sidecar_reported(tmp_path):
    s = Session()
    cam = s.add_camera()
    g = s.add_group("camera", camera_id=cam.id)
    p = s.add_point(g.id)
    p.tracks[cam.id] = Track2D([1], [[0, 0]], [True])
    path = s.save(tmp_path / "b.rjt")
    (tmp_path / "b.rjt.npz").unlink()
    with pytest.raises(FileNotFoundError):
        Session().open(path)


def test_track_arrays_validated():
    with pytest.raises(ValueError):
        Track2D([1, 2], [[0, 0]], [True, True])
    t = Track2D(np.arange(3), np.zeros((3, 2)), np.ones(3, bool))
    assert t.frames.dtype == np.int32
