"""Phase 2: grid-chart and straight-line calibration, metadata import, lens library.

Gate 2: a synthetic grid chart rendered through a known lens calibrates to
under 0.2 px.
"""
import dataclasses
import json

import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.lens import LensContext, get_model, lens_params
from rexjaw.core.lens.calib_grid import calibrate_grid, chart_homography, detect_grid, render_chart
from rexjaw.core.lens.calib_lines import line_residuals, solve_lines
from rexjaw.core.lens.library import apply_commands, library_dir, list_library, read_lens_file, save_lens_file
from rexjaw.core.lens.metadata import metadata_curves, parse_metadata
from rexjaw.core.scene import Curve

CTX = LensContext(1920, 1080, (24.89, 14.0), 1.0, focal_mm=20.0, center_offset_mm=(0.04, -0.02))
TRUTH = {"Distortion - Degree 2": -0.09, "U - Degree 2": 0.003, "V - Degree 2": -0.002,
         "Quartic Distortion - Degree 4": 0.025}
MODEL = "radial_standard_deg4"
SQUARES = (14, 9)


def _frame_points(nx=40, ny=24):
    gx, gy = np.meshgrid(np.linspace(0.5, CTX.width_px - 0.5, nx), np.linspace(0.5, CTX.height_px - 0.5, ny))
    return np.stack([gx, gy], -1).reshape(-1, 2)


@pytest.fixture(scope="module")
def chart_detections():
    dets = []
    for k, tilt in enumerate([(20, -15, 5), (-18, 20, -4)]):
        H = chart_homography(CTX, SQUARES, fill=0.8, tilt_deg=tilt)
        img = render_chart(MODEL, TRUTH, CTX, H, SQUARES, supersample=4)
        det = detect_grid(img, (SQUARES[0] - 1, SQUARES[1] - 1), frame=k + 1)
        assert det is not None, f"chart {k} not detected"
        dets.append(det)
    return dets


def test_gate2_grid_chart_calibrates_under_0_2px(chart_detections):
    # start from no distortion and a wrong focal; solve the focal too
    start_ctx = dataclasses.replace(CTX, focal_mm=28.0)
    r = calibrate_grid(MODEL, chart_detections, start_ctx, solve_focal=True)
    assert r.success
    assert r.rms_px < 0.2, r.rms_px
    assert abs(r.focal_mm - 20.0) / 20.0 < 0.005, r.focal_mm
    # the calibrated lens matches the true lens over the whole frame
    m = get_model(MODEL)
    p = m.defaults()
    p.update(r.params)
    xy = _frame_points()
    diff = np.linalg.norm(m.undistort(xy, p, dataclasses.replace(CTX, focal_mm=r.focal_mm))
                          - m.undistort(xy, TRUTH, CTX), axis=1)
    assert diff.max() < 0.2, diff.max()
    assert set(r.per_frame_rms) == {1, 2}


def test_grid_without_focal_solve(chart_detections):
    r = calibrate_grid(MODEL, chart_detections, CTX, solve_focal=False)
    assert r.rms_px < 0.2 and r.focal_mm == CTX.focal_mm
    assert r.params["Distortion - Degree 2"] == pytest.approx(TRUTH["Distortion - Degree 2"], abs=0.003)


def test_detect_grid_returns_none_without_chart():
    assert detect_grid(np.full((200, 300), 0.5, np.float32), (9, 6)) is None


def test_straight_lines_recover_distortion():
    model = "classic"
    truth = {"Distortion": -0.06, "Quartic Distortion": 0.015}
    m = get_model(model)
    rng = np.random.default_rng(3)
    lines = []
    # straight lines in ideal space at several angles and offsets
    for k in range(8):
        a = np.pi * k / 8
        d = np.array([np.cos(a), np.sin(a)])
        n = np.array([-d[1], d[0]])
        c = np.array([960.0, 540.0]) + n * rng.uniform(-420, 420)
        ideal = c + np.outer(np.linspace(-500, 500, 15), d)
        plate = m.distort(ideal, truth, CTX)
        ok = np.isfinite(plate).all(1) & (plate[:, 0] > 0) & (plate[:, 0] < 1920) & (plate[:, 1] > 0) \
            & (plate[:, 1] < 1080)
        if ok.sum() >= 5:
            lines.append(plate[ok] + rng.normal(0, 0.05, (ok.sum(), 2)))
    before = line_residuals(model, lines, {}, CTX)
    assert max(np.abs(r).max() for r in before) > 2
    res = solve_lines(model, lines, CTX, solve=["Distortion", "Quartic Distortion"])
    assert res.success and res.rms_px < 0.1
    assert len(res.per_line_rms) == len(lines)
    assert res.params["Distortion"] == pytest.approx(-0.06, abs=0.004)


def test_metadata_csv_and_json_to_curves():
    csv_text = "Frame,Focal Length,Focus (ft),T-Stop\n1,24,10,2.8\n2,25,9.5,2.8\n3,26,9,4\n"
    meta = parse_metadata(csv_text, "csv")
    assert meta.frames.tolist() == [1, 2, 3]
    assert meta.focal_mm.tolist() == [24, 25, 26]
    assert meta.focus_m[0] == pytest.approx(3.048)
    assert meta.iris[-1] == 4
    j = json.dumps([{"frame": 10, "focal": 35, "focus_m": 2}, {"frame": 11, "focal": 36, "focus_m": "inf"}])
    m2 = parse_metadata(j, "json")
    assert m2.focus_m.tolist() == [2.0, 1e6] and m2.iris is None
    m3 = parse_metadata("frame;focus_mm\n5;1500\n", "csv")
    assert m3.focus_m.tolist() == [1.5]
    with pytest.raises(ValueError):
        parse_metadata("a,b\n1,2\n", "csv")

    s = Session()
    lens = s.add_lens()
    curves = metadata_curves(meta, frame_offset=100)
    s.batch("Import lens metadata", [__import__("rexjaw.api", fromlist=["SetCurve"]).SetCurve(lens.id, ch, c)
                                     for ch, c in curves.items()])
    assert lens.value("focal_mm", 102) == 25 and lens.curves["iris"].evaluate(103) == 4
    s.undo()
    assert not lens.curves


def test_lens_library_round_trip(tmp_path):
    s = Session()
    lens = s.add_lens("Prime 32", model="anamorphic_standard_deg4", focal_mm=32, squeeze=2.0)
    cam = s.add_camera(lens_id=lens.id, pixel_aspect=2.0)
    s.set_data(lens.id, "distortion", {"Cx02 - Degree 2": -0.05, "Squeeze-Y": 0.99})
    s.set_data(lens.id, "dynamic", {"Cy02 - Degree 2": {"by": "focus", "focus": [1, 5], "values": [-0.02, -0.03]}})
    s.set_curve(lens.id, "dist:Lens Rotation", Curve([1, 5], [0.1, 0.3]))
    path = save_lens_file(lens, library_dir() / "Prime 32", cam)
    assert ("Prime 32", path) in list_library()
    data = read_lens_file(path)
    assert data["pixel_aspect"] == 2.0

    other = s.add_lens("Other")
    s.set_curve(other.id, "dist:Cx22 - Degree 2", Curve([1], [0.5]))
    s.batch("Load lens", apply_commands(other, data))
    assert other.model == "anamorphic_standard_deg4" and other.squeeze == 2.0
    assert other.distortion == lens.distortion and other.dynamic == lens.dynamic
    assert set(other.curves) == {"dist:Lens Rotation"}
    assert lens_params(other, 3) == lens_params(lens, 3)
    s.undo()
    assert other.model == "none" and "dist:Cx22 - Degree 2" in other.curves
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError):
        read_lens_file(bad)
