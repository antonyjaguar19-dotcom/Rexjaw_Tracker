"""Shared contracts every team builds on: curves, locks, tracks, results, constraints, meshes."""
import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core import lens as lensmod
from rexjaw.core.scene import Curve, Track2D


def test_curve_interpolation():
    c = Curve([1, 5, 9], [0.0, 4.0, 0.0])
    assert c.evaluate(3) == pytest.approx(2.0)
    assert c.evaluate(0) == 0.0 and c.evaluate(20) == 0.0
    s = Curve([1, 5, 9], [0.0, 4.0, 0.0], "step")
    assert s.evaluate(4.9) == 0.0 and s.evaluate(5) == 4.0
    sp = Curve([0, 1, 2, 3], [0.0, 1.0, 2.0, 3.0], "spline")
    assert sp.evaluate(1.5) == pytest.approx(1.5)
    assert np.allclose(sp.evaluate([0, 3]), [0, 3])
    with pytest.raises(ValueError):
        Curve([1, 1], [0, 1])


def test_curves_locks_tracks_results_roundtrip_and_undo(tmp_path):
    s = Session()
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id)
    g = s.add_group("camera", camera_id=cam.id)
    p = s.add_point(g.id)
    s.set_curve(cam.id, "ty", Curve([1, 10], [100.0, 120.0], "spline"))
    s.set_curve(lens.id, "dist:k2", Curve([1, 10], [0.01, 0.02]))
    s.set_locked(cam.id, ["ty", "rz"])
    s.set_track(p.id, cam.id, Track2D([1, 2], [[5, 6], [7, 8]], [True, True], [True, False]))
    from rexjaw.api import SetResult
    s.batch("Solve", [SetResult(p.id, "pos", (1, 2, 3)), SetResult(p.id, "solved", True)])
    s.set_data(p.id, "errors", {cam.id: Curve([1, 2], [0.3, 0.4])})
    c = s.add_constraint("distance", [p.id], value=250.0)
    m = s.add_mesh("primitive:plane", display="shaded")
    s.set_data(m.id, "lineup", [{"vertex": 3, "frame": 1, "xy": [10.0, 20.0]}])

    path = s.save(tmp_path / "c.rjt")
    s2 = Session()
    s2.open(path)
    cam2 = s2.find(cam.id)
    assert cam2.curves["ty"] == s.find(cam.id).curves["ty"]
    assert cam2.locked == {"ty", "rz"}
    assert s2.find(lens.id).curves["dist:k2"].evaluate(10) == pytest.approx(0.02)
    p2 = s2.find(p.id)
    assert p2.pos == (1.0, 2.0, 3.0) and p2.solved
    assert p2.tracks[cam.id].keyed.tolist() == [True, False]
    assert p2.errors[cam.id].evaluate(2) == pytest.approx(0.4)
    assert s2.find(c.id).point_ids == [p.id] and s2.find(c.id).value == 250.0
    assert s2.find(m.id).lineup[0]["vertex"] == 3
    assert s2.project.to_dict() == s.project.to_dict()

    before = s.project.to_dict()
    s.set_curve(cam.id, "ty", None)
    s.undo()
    assert s.project.to_dict() == before
    for _ in range(5):  # set_data, add_mesh, add_constraint, set_data, solve batch
        s.undo()
    assert not s.find(p.id).solved and s.find(p.id).pos == (0.0, 0.0, 0.0)


def test_value_falls_back_to_static_attribute():
    s = Session()
    lens = s.add_lens(focal_mm=50)
    assert lens.value("focal_mm", 7) == 50
    s.set_curve(lens.id, "focal_mm", Curve([1, 11], [24, 48]))
    assert lens.value("focal_mm", 6) == pytest.approx(36)


def test_lens_interface_identity():
    s = Session()
    lens = s.add_lens()
    cam = s.add_camera(lens_id=lens.id)
    xy = np.array([[10.0, 20.0], [1919.5, 1079.5]])
    assert np.allclose(lensmod.distort(cam, lens, 1, xy, 1920, 1080), xy)
    assert np.allclose(lensmod.undistort(cam, lens, 1, xy, 1920, 1080), xy)


def test_old_schema_1_project_still_opens(tmp_path):
    import json

    doc = {"format": "rexjaw-project", "project": {"id": "p1", "name": "Old", "units": "cm", "notes": "",
           "schema": 1, "lenses": [], "cameras": [{"id": "c1", "name": "Cam", "fps": 25.0}], "groups": []}}
    path = tmp_path / "old.rjt"
    path.write_text(json.dumps(doc))
    s = Session()
    s.open(path)
    assert s.project.cameras[0].fps == 25.0 and s.project.cameras[0].kind == "sequence"
