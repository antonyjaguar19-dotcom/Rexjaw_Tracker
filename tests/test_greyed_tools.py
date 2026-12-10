"""Core tools behind the 3DE menu entries that were greyed out: LSF, stereo,
mocap, lens conversion, the distortion matrix, long-lat conversion, chroma
key, UV tools and the camera exports."""
from __future__ import annotations

import numpy as np
import pytest

from rexjaw.core.export.demo import solved_shot
from rexjaw.core.solve import transforms as T


@pytest.fixture()
def shot():
    return solved_shot()


def test_lsf_recovers_a_moved_camera(shot):
    from rexjaw.core.geometry import lineup_pose as LP
    from rexjaw.core.solve.lsf import lsf_cmds

    p = shot.project
    cam = p.cameras[0]
    g = next(g for g in p.groups if g.kind == "camera")
    f = int(cam.first_frame) + 3
    truth = T.camera_to_world(cam, float(f))
    moved = truth.copy()
    moved[:3, 3] += [4.0, -3.0, 6.0]
    shot.batch("move", LP.camera_commands(cam, f, moved, whole_shot=False))
    assert np.linalg.norm(T.camera_to_world(cam, float(f))[:3, 3] - truth[:3, 3]) > 5
    cmds, rep = lsf_cmds(p, cam, g, [f])
    assert cmds and rep[f] < 0.5
    shot.batch("lsf", cmds)
    assert np.linalg.norm(T.camera_to_world(cam, float(f))[:3, 3] - truth[:3, 3]) < 0.5


def test_convert_to_stereo_and_scale_interocular(shot):
    from rexjaw.core.solve.stereo_tools import convert_to_stereo_cmds, measured_interocular, scale_interocular_cmds

    p = shot.project
    cam = p.cameras[0]
    cmds, new = convert_to_stereo_cmds(p, cam)
    shot.batch("stereo", cmds)
    right = p.find(new.id)
    assert cam.stereo_partner_id == right.id and right.stereo_partner_id == cam.id
    assert measured_interocular(p, cam) == pytest.approx(cam.interocular, rel=1e-6)
    shot.batch("io", [__import__("rexjaw.core.commands", fromlist=["SetAttr"]).SetAttr(cam.id, "interocular", 13.0)])
    cmds, s = scale_interocular_cmds(p, cam)
    shot.batch("scale", cmds)
    assert s == pytest.approx(2.0, rel=1e-6)
    assert measured_interocular(p, cam) == pytest.approx(13.0, rel=1e-5)


def test_mocap_overall_motion_and_copy(shot):
    from rexjaw.core.commands import AddNode, SetCurve
    from rexjaw.core.geometry import mocap as MC
    from rexjaw.core.scene import Curve, Point, PointGroup

    p = shot.project
    g = PointGroup(name="Mocap", kind="mocap")
    shot.batch("g", [AddNode(g)])
    base = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10.0]])
    fr = np.arange(1, 11)
    pts = []
    for k, b in enumerate(base):
        q = Point(name=f"m{k}")
        shot.batch("p", [AddNode(q, g.id)])
        pts.append(q)
    cmds = []
    for i, f in enumerate(fr):
        pass
    X = {q.id: [] for q in pts}
    for f in fr:
        M = T.transform_from_channels([f * 2.0, 0, 0, 0, f * 3.0, 0], "XYZ")
        for q, b in zip(pts, base):
            X[q.id].append(M[:3, :3] @ b + M[:3, 3])
    for q in pts:
        A = np.array(X[q.id])
        cmds += [SetCurve(q.id, c, Curve(fr, A[:, k])) for k, c in enumerate(MC.POS)]
    shot.batch("anim", cmds)
    g = p.find(g.id)
    before = MC.trajectory(p, pts[1], fr)
    cmds, info = MC.overall_motion_cmds(p, g, ref_frame=1)
    shot.batch("extract", cmds)
    after = MC.trajectory(p, pts[1], fr)
    assert np.allclose(before, after, atol=1e-6)
    local = np.array([MC.local_pos(p.find(pts[1].id), f) for f in fr])
    assert np.ptp(local, axis=0).max() < 1e-6            # rigid: nothing left to move locally
    cmds = MC.copy_cmds(p.find(pts[1].id), [p.find(pts[2].id)], keep_offset=True)
    assert len(cmds) == 3


def test_lens_conversion_and_squeeze():
    from rexjaw.core.lens import LensContext, get_model
    from rexjaw.core.lens import tools as LT

    names = [m for m in ("3de_classic", "3de4_classic", "classic") if get_model(m).name == m]
    if not names:
        from rexjaw.core.lens import MODELS

        get_model("none")
        names = [n for n, m in MODELS.items() if any(p.name.lower().startswith("distortion") for p in m.params)]
    src = get_model(names[0])
    ctx = LensContext(1920, 1080, (36.0, 24.0), 1.0, 35.0, 10.0, (0.0, 0.0), 1.0)
    params = {p.name: p.default for p in src.params}
    first = next(p for p in src.params if "istortion" in p.name)
    params[first.name] = 0.05
    new, rms = LT.convert(src, params, src, ctx)
    assert rms < 1e-3
    table = LT.lookup_table(src, params, ctx, 5, 3)
    assert table.shape == (15, 4)
    with pytest.raises(ValueError):
        LT.normalize_squeeze({"a": 1})
    out = LT.normalize_squeeze({LT.SQX: 2.0, LT.SQY: 0.5})
    assert out[LT.SQY] == 1.0 and out[LT.SQX] == 4.0


def test_matrix_edit():
    from rexjaw.core.lens import matrix as MX

    m = MX.regular(5, 4, 1000, 800)
    assert len(m["pts"]) == 20
    m2 = MX.add_side(m, "left")
    assert m2["cols"] == 6 and len(m2["pts"]) == 24
    m3 = MX.delete_side(m2, "top")
    assert m3["rows"] == 3
    m4 = MX.set_status(m3, [0, 1], "manual")
    assert m4["status"][:2] == ["manual", "manual"]
    m5 = MX.move(m4, 2, (11.0, 12.0))
    assert tuple(m5["pts"][2]) == (11.0, 12.0)
    assert MX.nearest(m5, (11.5, 12.5), 3.0) == 2


def test_longlat_round_trip():
    from rexjaw.core.geometry import longlat as LL

    W, H, rw, rh, ha = 4000, 2000, 1920, 1080, 90.0
    pts = np.array([[960.0, 540.0], [100.0, 200.0], [1800.0, 1000.0]])
    ll = LL.regular_to_longlat(pts, W, H, rw, rh, ha)
    back = LL.longlat_to_regular(ll, W, H, rw, rh, ha)
    assert np.allclose(back, pts, atol=1e-6)
    assert np.allclose(ll[0], [W / 2, H / 2])


def test_chroma_key():
    from rexjaw.core import image_controls as IC

    rgb = np.array([[[0.1, 0.8, 0.1], [0.9, 0.1, 0.1]]], np.float32)
    text = IC.chroma_text([(1, (0.1, 0.8, 0.1))])
    k = IC.chroma_key(rgb, text, 0.2)
    assert k[0, 0, 0] == pytest.approx(1.0) and k[0, 1, 0] == 0.0


def test_uv_tools_and_blocks():
    from rexjaw.core.geometry import uvtools as UV
    from rexjaw.core.geometry.mesh import make_primitive

    md = make_primitive("cube", {"size_x": 2, "size_y": 2, "size_z": 2})
    for m in ("planar_x", "planar_y", "planar_z", "cylindrical", "spherical"):
        u = UV.setup_uv(md, m)
        assert u.uv.shape == (8, 2) and np.all((u.uv >= 0) & (u.uv <= 1))
    pts = np.random.default_rng(1).normal(size=(30, 3)) * [5, 1, 2]
    sk = UV.skin(pts, "hull")
    assert len(sk.tris) > 0
    box, M = UV.block(pts, "box")
    assert len(box.vertices) == 8 and np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3))


@pytest.mark.parametrize("fmt,ext", [("max", ".ms"), ("aftereffects", ".jsx"), ("cinema4d", ".py"),
                                     ("fusion", ".setting"), ("lightwave", ".lws"), ("xsi", ".py")])
def test_camera_exports(shot, tmp_path, fmt, ext):
    from rexjaw.core.export import export_scene

    r = export_scene(shot.project, fmt, tmp_path / f"cam{ext}")
    text = (tmp_path / f"cam{ext}").read_text(encoding="utf-8")
    assert r.files and len(text) > 200


def test_kuper_round_trip(shot, tmp_path):
    from rexjaw.core import file_tools as FT

    p = shot.project
    cam = p.cameras[0]
    f = int(cam.first_frame) + 4
    before = T.camera_to_world(cam, float(f))
    FT.write_kuper(p, cam, tmp_path / "k.txt")
    cmds, n = FT.kuper_commands(p, cam, tmp_path / "k.txt")
    shot.batch("kuper", cmds)
    after = T.camera_to_world(cam, float(f))
    assert n > 1 and np.allclose(before, after, atol=1e-4)


def test_usda_round_trip(shot, tmp_path):
    from rexjaw.core import file_tools as FT
    from rexjaw.core.export import export_scene

    p = shot.project
    export_scene(p, "usd", tmp_path / "s.usda")
    cmds, made = FT.usd_import_commands(p, tmp_path / "s.usda")
    shot.batch("usd", cmds)
    cam, new = p.cameras[0], p.find(made[0].id)
    f = float(cam.first_frame) + 2
    assert np.allclose(T.camera_to_world(cam, f)[:3, 3], T.camera_to_world(new, f)[:3, 3], atol=1e-3)


def test_network_calculation_round_trip(shot):
    """A solve sent to a calculation node on this machine gives the same result
    as the local solve, and its commands apply to the local project."""
    from rexjaw.core import netcalc
    from rexjaw.core.solve.api import SolveOptions, solve

    p = shot.project
    node = netcalc.CalcNode(0, (), host="127.0.0.1")
    try:
        assert netcalc.ping("127.0.0.1", node.port)
        remote = netcalc.solve_remote(p, SolveOptions(), "127.0.0.1", node.port)
    finally:
        node.stop()
    local = solve(p, SolveOptions())
    assert remote.report.average_px == pytest.approx(local.report.average_px, rel=1e-3, abs=1e-4)
    shot.batch("network solve", remote.commands())
    cam = p.cameras[0]
    assert cam.curves.get("tx") is not None and len(cam.curves["tx"]) > 0


def test_network_calculation_ranges():
    from rexjaw.core import netcalc

    nets = netcalc.parse_ranges([("192.168.1.0", "255.255.255.0"), ("", ""), ("bad", "x")])
    assert netcalc.allowed("192.168.1.77", nets)
    assert not netcalc.allowed("10.0.0.5", nets)
    assert netcalc.allowed("127.0.0.1", [])          # this machine always


def test_legacy_display_pipeline():
    from rexjaw.core import image_controls as IC

    img = np.random.default_rng(1).random((8, 8, 4)).astype(np.float32)
    out = IC.display(img, dict(IC.NEUTRAL))
    assert out.shape == (8, 8, 3) and np.allclose(out, np.clip(img[..., :3], 0, 1), atol=1e-5)
    inv = IC.display(img, {**IC.NEUTRAL, "ic_invert": True, "ic_channel": "red"})
    assert np.allclose(inv[..., 1], 1.0 - np.clip(img[..., 0], 0, 1), atol=1e-5)


# ---------------------------------------------------------------- attributes that now do their work

def test_footage_levels_and_layer_options():
    from rexjaw.core import image_io
    from rexjaw.core.scene import Camera

    img = np.full((2, 2, 4), 0.5, np.float16)
    img[..., 3] = 1.0
    cam = Camera(bw_points=(0.25, 0.75), gamma_8bit=2.0)
    layer = image_io.footage_layer(cam)
    base, opts = image_io.split_options(layer)
    assert base == "" and opts["bw"] == "0.25,0.75" and opts["g"] == "2"
    out = image_io.levels(img, opts)
    assert np.allclose(out[..., :3].astype(float), 0.5 ** 0.5, atol=2e-3) and float(out[0, 0, 3]) == 1.0
    assert image_io.footage_layer(Camera()) == ""


def test_lens_dynamic_mode_and_camera_focus_mode():
    from rexjaw.core import lens as L
    from rexjaw.core.scene import Camera, Curve, Lens

    k = "Distortion - Degree 2"
    lens = Lens(model="radial_standard_deg4", focal_mm=30)
    lens.dynamic = {k: {"by": "focal", "focal": [20, 40], "values": [-0.1, 0.1]}}
    lens.distortion = {k: 0.5}
    cam = Camera(lens_id=lens.id)
    cam.curves["focal"] = Curve([1], [40])
    assert L.lens_params(lens, 1, cam)[k] == pytest.approx(0.1)
    lens.dynamic_mode = "focus"                        # follows focus only: focal held at the lens value (30)
    assert L.lens_params(lens, 1, cam)[k] == pytest.approx(0.0, abs=1e-6)
    lens.dynamic_mode = "off"
    assert L.lens_params(lens, 1, cam)[k] == pytest.approx(0.5)
    lens.curves["focus_m"] = Curve([1, 11], [2, 4])
    cam.focus_mode = "fixed"
    assert L.focus_at(cam, lens, 6) == pytest.approx(lens.focus_m)
    cam.focus_mode = "from_lens"
    assert L.focus_at(cam, lens, 6) == pytest.approx(3.0)


def test_mirror_points_round_trip(shot):
    from rexjaw.core.geometry import xform

    p = shot.project
    cam = p.cameras[0]
    f = float(cam.first_frame) + 2
    X = np.array([[1.0, 2.0, -50.0]])
    a, _ = xform.camera_view(p, cam, f).project(X)
    cam.mirror_points = True
    v = xform.camera_view(p, cam, f)
    b, _ = v.project(X)
    assert b[0, 0] == pytest.approx(v.width - a[0, 0]) and b[0, 1] == pytest.approx(a[0, 1])
    cam.mirror_points = False


def test_mocap_zfilter_smooths_depth():
    from rexjaw.core.solve.pipeline import _zfilter

    rng = np.random.default_rng(0)
    n = 40
    C = np.zeros((n, 3))
    depth = 100.0 + rng.normal(0, 5, n)
    u = np.tile([0.0, 0.0, -1.0], (n, 1))
    out = _zfilter(C + u * depth[:, None], C, 5)
    assert np.std(np.linalg.norm(out, axis=1)) < np.std(depth) * 0.7


def test_inherit_positions_follow_points(shot):
    from rexjaw.ui.view3d.scene_draw import inherit_positions

    p = shot.project
    g = next(g for g in p.groups if g.kind == "camera")
    pt = next(q for q in g.points if q.solved)
    pt.survey, pt.survey_pos = "exact", tuple(np.asarray(pt.pos) + [5.0, 0.0, 0.0])
    verts = np.array([pt.survey_pos, [1e4, 1e4, 1e4]], float)
    out = inherit_positions(p, verts, float(p.cameras[0].first_frame))
    from rexjaw.core.geometry import xform

    assert np.allclose(out[0], xform.point_world(p, pt, float(p.cameras[0].first_frame)))
    assert np.allclose(out[1], verts[1])


def test_sync_secondary_follows_primary():
    from rexjaw.core.solve import SolveOptions, solve
    from rexjaw.core.solve import synthetic as sy

    rng = np.random.default_rng(3)
    static = sy.box_points(rng, 80)
    pose = sy.free_move(40)
    cams = [sy.SynthCamera("A", np.arange(1, 41), pose, focal=lambda s: 35.0),
            sy.SynthCamera("B", np.arange(1, 41), pose, focal=lambda s: 50.0)]
    s, truth = sy.build(cams, [sy.SynthGroup("camera", static)], noise=0.2, seed=3)
    g = next(x for x in s.project.groups if x.kind == "camera")
    for pt in g.points[:8]:
        s.set_attr(pt.id, "survey", "exact")
        s.set_attr(pt.id, "survey_pos", tuple(truth["points"][pt.id]))
    a, b = s.project.cameras
    s.set_attr(a.id, "sync_mode", "primary")
    s.set_attr(b.id, "sync_mode", "secondary")
    s.set_attr(b.id, "sync_constraints", "position_rotation")
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    for f in (5.0, 20.0, 35.0):
        assert np.allclose(T.camera_to_world(a, f)[:3, 3], T.camera_to_world(b, f)[:3, 3], atol=0.5)


def test_timeshift_found(shot):
    from rexjaw.core.solve.after_calc import timeshift_cmds
    from rexjaw.core.solve.stereo_tools import convert_to_stereo_cmds

    p = shot.project
    cam = p.cameras[0]
    cmds, new = convert_to_stereo_cmds(p, cam)
    shot.batch("stereo", cmds)
    other = p.find(new.id)
    # the copy runs 3 frames late: its channel keys shifted
    for ch in ("tx", "ty", "tz", "rx", "ry", "rz"):
        c = other.curves.get(ch)
        if c is not None and len(c):
            c.frames = c.frames + 3
    other.first_frame, other.last_frame = cam.first_frame + 3, cam.last_frame + 3
    cam.sync_mode, other.sync_mode, other.adjust_timeshift = "primary", "secondary", True
    out, notes = timeshift_cmds(p)
    assert out and out[0].value == -3, notes


def test_alembic_export(shot, tmp_path):
    from rexjaw.core.export import export_scene
    from rexjaw.core.export.apps import find_blender

    if not find_blender():
        pytest.skip("Blender is not installed (it writes the Alembic file)")
    r = export_scene(shot.project, "alembic", tmp_path / "s.abc")
    data = open(r.files[0], "rb").read()
    assert data[:5] == b"Ogawa" and len(data) > 1000
