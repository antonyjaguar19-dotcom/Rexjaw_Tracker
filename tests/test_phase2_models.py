"""Phase 2: lens models, backends, animated and dynamic parameters.

Gate 1: every model round-trips distort -> undistort within 0.001 px over the
frame for realistic parameters.
"""
import numpy as np
import pytest

from lens_fixtures import REALISTIC, ctx_for
from rexjaw.api import Session
from rexjaw.core import lens as lensmod
from rexjaw.core.lens import backend, get_model
from rexjaw.core.lens.dynamic import evaluate_table, new_table, pchip, validate_table
from rexjaw.core.scene import LENS_MODELS, Curve

MODELS = [m for m in LENS_MODELS if m != "none"]
BACKENDS = ["numpy"] + (["native"] if backend.cpp_module() is not None else [])


def _frame_grid(ctx, nx=97, ny=61):
    gx, gy = np.meshgrid(np.linspace(0.5, ctx.width_px - 0.5, nx), np.linspace(0.5, ctx.height_px - 0.5, ny))
    return np.stack([gx, gy], -1).reshape(-1, 2)


def test_every_scene_model_is_registered_with_specs():
    for name in MODELS:
        m = get_model(name)
        assert m.name == name and m.params, name
        names = [s.name for s in m.params]
        assert len(set(names)) == len(names)
        for s in m.params:
            assert s.minimum <= s.default <= s.maximum


@pytest.mark.parametrize("be", BACKENDS)
@pytest.mark.parametrize("name", MODELS)
def test_gate1_round_trip_over_frame(name, be, monkeypatch):
    monkeypatch.setenv("REXJAW_LENS_BACKEND", be)
    p, _ = REALISTIC[name]
    m, ctx = get_model(name), ctx_for(name)
    xy = _frame_grid(ctx)
    # plate -> ideal -> plate
    ideal = m.undistort(xy, p, ctx)
    back = m.distort(ideal, p, ctx)
    e1 = np.linalg.norm(back - xy, axis=1)
    # ideal -> plate -> ideal over the same pixel range
    plate = m.distort(xy, p, ctx)
    again = m.undistort(plate, p, ctx)
    e2 = np.linalg.norm(again - xy, axis=1)
    assert np.isfinite(e1).all() and np.isfinite(e2).all()
    assert e1.max() < 1e-3 and e2.max() < 1e-3, (e1.max(), e2.max())
    # and the lens really distorts (the test is not trivially passing)
    assert np.linalg.norm(ideal - xy, axis=1).max() > 10


@pytest.mark.skipif("native" not in BACKENDS, reason="rexjaw._lens not built")
@pytest.mark.parametrize("name", MODELS)
def test_cpp_matches_numpy(name, monkeypatch):
    p, _ = REALISTIC[name]
    m, ctx = get_model(name), ctx_for(name)
    xy = _frame_grid(ctx, 31, 17)
    out = {}
    for be in ("numpy", "native"):
        monkeypatch.setenv("REXJAW_LENS_BACKEND", be)
        out[be] = (m.undistort(xy, p, ctx), m.distort(xy, p, ctx),
                   m.grid(p, ctx, "undistort", 0.5, 0.5, 64, 64, 9, 5))
    for a, b in zip(out["numpy"], out["native"]):
        assert np.allclose(a, b, atol=1e-6, equal_nan=True)


def test_ldpk_backend_request_falls_back_to_native(monkeypatch):
    monkeypatch.setenv("REXJAW_LENS_BACKEND", "ldpk")
    assert backend.active() in ("ldpk", "cpp", "numpy")
    if not backend.ldpk_available():
        assert backend.active() != "ldpk"


def test_zero_parameters_are_identity():
    for name in MODELS:
        m = get_model(name)
        ctx = ctx_for(name)
        xy = _frame_grid(ctx, 9, 7)
        d = m.defaults()
        if name == "radial_fisheye_deg8":
            continue  # a fisheye with zero coefficients is still a fisheye
        assert np.allclose(m.undistort(xy, d, ctx), xy, atol=1e-9)
        assert np.allclose(m.distort(xy, d, ctx), xy, atol=1e-9)


def test_lens_centre_offset_moves_the_distortion_centre():
    m = get_model("radial_standard_deg4")
    ctx = ctx_for("radial_standard_deg4")
    p = {"Distortion - Degree 2": -0.1}
    from rexjaw.core.lens.models import frame_geometry

    cx, cy = frame_geometry(ctx)[:2]
    assert np.allclose(m.undistort(np.array([[cx, cy]]), p, ctx), [[cx, cy]])
    assert cx > ctx.width_px / 2 and cy < ctx.height_px / 2  # +x right, +y up in mm


def test_session_interface_with_animated_and_dynamic_params():
    s = Session()
    lens = s.add_lens(model="radial_standard_deg4", focal_mm=30)
    cam = s.add_camera(lens_id=lens.id, filmback=(36.0, 24.0))
    k = "Distortion - Degree 2"
    s.set_data(lens.id, "distortion", {k: -0.05})
    assert lensmod.lens_params(lens, 1)[k] == -0.05
    # dynamic by focal: zoom from 20 to 40 mm
    s.set_data(lens.id, "dynamic", {k: {"by": "focal", "focal": [20, 30, 40], "values": [-0.1, -0.05, 0.0]}})
    s.set_curve(lens.id, "focal_mm", Curve([1, 11], [20, 40]))
    assert lensmod.lens_params(lens, 1)[k] == pytest.approx(-0.1)
    assert lensmod.lens_params(lens, 6)[k] == pytest.approx(-0.05)
    # the camera's focal curve overrides the lens focal (CONVENTIONS.md)
    s.set_curve(cam.id, "focal", Curve([1], [40]))
    assert lensmod.lens_params(lens, 1, cam)[k] == pytest.approx(0.0)
    assert lensmod.lens_context(cam, lens, 1, 1920, 1080).focal_mm == 40
    # an animated curve wins over the table
    s.set_curve(lens.id, f"dist:{k}", Curve([1, 3], [0.01, 0.03]))
    assert lensmod.lens_params(lens, 2, cam)[k] == pytest.approx(0.02)
    xy = np.array([[100.0, 100.0]])
    u = lensmod.undistort(cam, lens, 2, xy, 1920, 1080)
    assert np.allclose(lensmod.distort(cam, lens, 2, u, 1920, 1080), xy, atol=1e-6)
    s.undo()
    assert f"dist:{k}" not in lens.curves


def test_dynamic_tables_are_smooth_and_round_trip(tmp_path):
    xs, ys = [10, 20, 40, 80], [0.0, 1.0, 1.5, 1.6]
    assert pchip(xs, ys, 20) == pytest.approx(1.0)
    v = [pchip(xs, ys, x) for x in np.linspace(10, 80, 200)]
    assert np.all(np.diff(v) >= -1e-12)          # monotone data stays monotone
    assert pchip(xs, ys, 5) == 0.0 and pchip(xs, ys, 100) == 1.6
    t = {"by": "focal_focus", "focal": [20, 40], "focus": [1, 10],
         "values": [[0.0, 1.0], [2.0, 3.0]]}
    validate_table(t)
    assert evaluate_table(t, 20, 10) == pytest.approx(1.0)
    assert evaluate_table(t, 30, 5.5) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        validate_table({"by": "focal", "focal": [1, 1], "values": [0, 1]})
    assert new_table("focus", 0.5, 35, 2)["focus"] == [2.0]

    s = Session()
    lens = s.add_lens(model="classic")
    s.set_data(lens.id, "dynamic", {"Distortion": t})
    path = s.save(tmp_path / "dyn.rjt")
    s2 = Session()
    s2.open(path)
    assert s2.find(lens.id).dynamic == {"Distortion": t}
