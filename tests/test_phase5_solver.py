"""Phase 5 solver features beyond the gate: constraints, survey, distortion
through the lens interface, ranges, selected frames, refine, robust loss,
outliers, transforms and the API contract."""
import numpy as np
import pytest

from rexjaw.core import lens as lensmod
from rexjaw.core.scene import Curve
from rexjaw.core.solve import SolveOptions, evaluate_error, solve, survey, transforms
from rexjaw.core.solve import synthetic as sy

N = 40


def flat_path(n=N, height=0.0):
    def pose(s):
        t = (s - 1) / max(1, n - 1)
        return np.array([-90 + 180 * t, height, 40 * t - 20]), np.array([-4.0, 12 - 24 * t, 0.0])
    return pose


def shot(seed=1, n_pts=70, pose=None, noise=0.2, extra_groups=(), focal=35.0):
    rng = np.random.default_rng(seed)
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), pose or sy.free_move(N), focal=lambda s: focal)
    pts = sy.box_points(rng, n_pts)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", pts, name="Set"), *extra_groups], noise=noise, seed=seed)
    return s, truth, pts


def _grp(s, name="Set"):
    return next(g for g in s.project.groups if g.name == name)


def _cam(s):
    return s.project.cameras[0]


# ------------------------------------------------------------- transforms

def test_transforms_orders_unwrap_and_pivots():
    rng = np.random.default_rng(0)
    for order in transforms.ROTATION_ORDERS:
        a = rng.uniform(-170, 170, (50, 3))
        a[:, 1] = rng.uniform(-85, 85, 50)  # middle angle in its principal range
        R = transforms.euler_to_matrix(a, order)
        back = transforms.matrix_to_euler(R, order)
        assert np.allclose(transforms.euler_to_matrix(back, order), R, atol=1e-12)
    # ZXY means Z first, then X, then Y
    R = transforms.euler_to_matrix([10, 20, 30], "ZXY")
    ax = transforms.axis_matrix
    assert np.allclose(R, ax(1, np.radians(20)) @ ax(0, np.radians(10)) @ ax(2, np.radians(30)))
    # unwrapping removes 360 jumps
    seq = np.array([[0, 170, 0], [0, -175, 0], [0, -160, 0]], float)
    assert np.allclose(transforms.unwrap_euler(seq)[:, 1], [170, 185, 200])
    # camera looks down -Z: identity camera sees a point at (0, 0, -10) in the centre
    from rexjaw.core.solve.synthetic import SynthCamera, project_point
    c = SynthCamera("c", np.array([1]), lambda s: (np.zeros(3), np.zeros(3)))
    uv, z = project_point(c, 1, np.array([0, 0, -10.0]))
    assert np.allclose(uv, [960, 540]) and z > 0
    uv, _ = project_point(c, 1, np.array([1, 1, -10.0]))
    assert uv[0] > 960 and uv[1] < 540   # +X right, +Y up (pixel y down)


# ------------------------------------------------------------ constraints

def test_distance_constraint_sets_scale():
    s, truth, pts = shot(seed=2)
    g = _grp(s)
    a, b = g.points[0], g.points[1]
    d = float(np.linalg.norm(pts[0] - pts[1]))
    s.add_constraint("distance", [a.id, b.id], value=d)
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    got = np.linalg.norm(np.subtract(a.pos, b.pos))
    assert got == pytest.approx(d, rel=1e-3)
    # the whole scene has the right scale
    p = np.array([q.pos for q in g.points if q.solved])
    t = np.array([pts[i] for i, q in enumerate(g.points) if q.solved])
    ratio = np.linalg.norm(p - p.mean(0), axis=1).mean() / np.linalg.norm(t - t.mean(0), axis=1).mean()
    assert ratio == pytest.approx(1.0, rel=5e-3)


def test_camera_height_and_axis_constraints():
    s, truth, _ = shot(seed=3, pose=flat_path(height=0.0))
    cam = _cam(s)
    s.add_constraint("camera_height", value=120.0, weight=10.0, camera_id=cam.id)
    ax = s.add_constraint("camera_axis", value=0.0, weight=10.0)
    s.set_data(ax.id, "extra", {"channel": "rz"})
    res = solve(s.project, SolveOptions())
    assert res.report.average_px < 0.3
    s.batch("Solve", res.commands())
    assert np.abs(cam.curves["ty"].values - 120.0).max() < 0.5
    assert np.abs(cam.curves["rz"].values).max() < 0.05


def test_camera_plane_constraint():
    s, truth, _ = shot(seed=4, pose=flat_path(height=0.0))
    n = np.array([0.0, 1.0, 0.0])
    c = s.add_constraint("camera_plane", value=0.0, weight=10.0)
    s.set_data(c.id, "extra", {"normal": list(n), "offset": 80.0})
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    cam = _cam(s)
    assert np.abs(cam.curves["ty"].values - 80.0).max() < 0.5


def test_plane_and_line_constraints():
    rng = np.random.default_rng(5)
    floor = np.c_[rng.uniform(-150, 150, 6), np.full(6, -60.0), rng.uniform(-650, -450, 6)]
    line = np.c_[np.linspace(-150, 150, 4), np.full(4, 100.0), np.full(4, -500.0)]
    s, truth, _ = shot(seed=5, noise=0.4,
                       extra_groups=(sy.SynthGroup("camera", np.r_[floor, line], name="Marks"),))
    g = _grp(s, "Marks")
    fl, ln = g.points[:6], g.points[6:]
    assert all(p.tracks for p in g.points)
    s.add_constraint("plane", [p.id for p in fl], weight=50.0)
    s.add_constraint("line", [p.id for p in ln], weight=50.0)
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    P = np.array([p.pos for p in fl])
    c = P.mean(0)
    _, sv, _ = np.linalg.svd(P - c)
    assert sv[-1] / sv[0] < 1e-3            # flat
    L = np.array([p.pos for p in ln])
    _, sv, _ = np.linalg.svd(L - L.mean(0))
    assert sv[1] / sv[0] < 1e-3             # straight


def test_smooth_constraint_reduces_jitter():
    s, truth, _ = shot(seed=6, noise=0.6)
    rough = solve(s.project, SolveOptions())
    s.add_constraint("smooth", weight=200.0)
    smooth = solve(s.project, SolveOptions())

    def jitter(res):
        from rexjaw.core.commands import SetCurve
        tx = next(c.curve for c in res.commands() if isinstance(c, SetCurve) and c.channel == "tx")
        return np.abs(np.diff(tx.values, 2)).mean()

    assert jitter(smooth) < 0.5 * jitter(rough)


# ------------------------------------------------------------------ survey

def test_survey_exact_and_approximate():
    s, truth, pts = shot(seed=7)
    g = _grp(s)
    idx = [i for i, p in enumerate(g.points) if p.tracks][:6]
    for i in idx[:5]:
        s.set_attr(g.points[i].id, "survey", "exact")
        s.set_attr(g.points[i].id, "survey_pos", tuple(pts[i]))
    k = idx[5]
    s.set_attr(g.points[k].id, "survey", "approximate")
    s.set_attr(g.points[k].id, "survey_pos", tuple(pts[k] + [3.0, 0, 0]))
    s.set_attr(g.points[k].id, "survey_weight", 0.01)
    untracked = next(p for p in g.points if not p.tracks)
    s.set_attr(untracked.id, "survey", "exact")
    s.set_attr(untracked.id, "survey_pos", (1.0, 2.0, 3.0))
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    for i in idx[:5]:
        assert g.points[i].pos == pytest.approx(tuple(pts[i]))       # exact: held
    assert untracked.solved and untracked.pos == (1.0, 2.0, 3.0)
    # the weakly weighted approximate point is pulled back to the data
    assert np.linalg.norm(np.subtract(g.points[k].pos, pts[k])) < 1.0
    # the world matches the survey: absolute camera positions are right
    tr = truth["cameras"]["Cam"]
    C = np.stack([_cam(s).curves[c].evaluate(tr["frames"].astype(float)) for c in ("tx", "ty", "tz")], 1)
    assert np.abs(C - tr["C"]).max() < 1.0


def test_survey_import_csv_obj_units(tmp_path):
    from rexjaw.api import Session
    s = Session()
    g = s.add_group("camera")
    s.add_point(g.id, name="A")
    csv_file = tmp_path / "survey.csv"
    csv_file.write_text("name,x,y,z\nA,1,2,3\nB;x\nB,0.5,0,-1\n")
    s.batch("Import", survey.import_survey(s.project, csv_file, "m", g.id))
    a = next(p for p in g.points if p.name == "A")
    b = next(p for p in g.points if p.name == "B")
    assert a.survey == "exact" and a.survey_pos == (100.0, 200.0, 300.0)   # m -> cm
    assert b.survey_pos == (50.0, 0.0, -100.0)
    obj = tmp_path / "s.obj"
    obj.write_text("# name Corner\nv 1 0 0\nv 0 1 0\nf 1 2 1\n")
    s.batch("Import", survey.import_survey(s.project, obj, "in", g.id, kind="approximate", weight=2.0))
    c = next(p for p in g.points if p.name == "Corner")
    assert c.survey == "approximate" and c.survey_pos[0] == pytest.approx(2.54) and c.survey_weight == 2.0
    assert any(p.name == "v2" for p in g.points)
    assert survey.unit_factor("ft", "mm") == pytest.approx(304.8)


# ------------------------------------------------------ outliers and robust

def _corrupt(s, point, frames, shift):
    tr = point.tracks[_cam(s).id].copy()
    m = np.isin(tr.frames, frames)
    tr.xy[m] += shift
    s.set_track(point.id, _cam(s).id, tr)


def test_robust_loss_and_outlier_finder():
    s, truth, _ = shot(seed=8)
    g = _grp(s)
    bad = [p for p in g.points if _cam(s).id in p.tracks and len(p.tracks[_cam(s).id].frames) == N][:3]
    for p in bad:
        _corrupt(s, p, np.arange(5, 25), np.array([25.0, -15.0]))
    plain = solve(s.project, SolveOptions(robust_loss="none"))
    rob = solve(s.project, SolveOptions(robust_loss="cauchy"))
    good_ids = [p.id for p in g.points if p not in bad and p.id in rob.report.per_point]
    e_plain = np.mean([plain.report.per_point[i] for i in good_ids])
    e_rob = np.mean([rob.report.per_point[i] for i in good_ids])
    assert e_rob < 0.3 < e_plain
    s.batch("Solve", rob.commands())
    found = survey.find_outliers(s.project, 2.0)
    assert {pid for pid, _, _ in found} == {p.id for p in bad}
    frames = survey.find_frame_outliers(s.project, 5.0)
    assert {f for _, _, f, _ in frames} <= set(range(5, 25))
    s.batch("Disable", survey.disable_commands([pid for pid, _, _ in found]))
    res = solve(s.project, SolveOptions())
    assert res.report.average_px < 0.3   # passive points: reported, not used
    assert all(p.passive for p in bad)


# -------------------------------------------------- distortion via the interface

class _K1(lensmod.LensModel):
    name = "classic"
    params = (lensmod.ParamSpec("k1", "k1", 0.0),)

    def _r2(self, xy, ctx):
        c = np.array([ctx.width_px / 2, ctx.height_px / 2])
        d = (xy - c) / (0.5 * np.hypot(ctx.width_px, ctx.height_px))
        return c, d

    def distort(self, xy, p, ctx):
        c, d = self._r2(np.asarray(xy, float), ctx)
        r2 = (d * d).sum(-1, keepdims=True)
        return c + (d * (1 + p.get("k1", 0) * r2)) * (0.5 * np.hypot(ctx.width_px, ctx.height_px))

    def undistort(self, xy, p, ctx):
        xy = np.asarray(xy, float)
        u = xy.copy()
        for _ in range(30):
            u = u - (self.distort(u, p, ctx) - xy)
        return u


@pytest.fixture
def k1_model(monkeypatch):
    model = _K1()
    real = lensmod.get_model
    monkeypatch.setattr(lensmod, "get_model", lambda name: model if name == "classic" else real(name))
    return model


def test_distortion_solved_through_lens_interface(k1_model):
    s, truth, pts = shot(seed=9, n_pts=90)
    cam, lens = _cam(s), s.project.lenses[0]
    W, H = s.project.extra["plate_size"][cam.id]
    k1 = -0.08
    for p in s.project.points():
        if cam.id not in p.tracks:
            continue
        tr = p.tracks[cam.id].copy()
        tr.xy = k1_model.distort(tr.xy, {"k1": k1}, lensmod.lens_context(cam, lens, 1, W, H))
        s.set_track(p.id, cam.id, tr)
    lens.model = "classic"
    lens.distortion = {"k1": 0.0}
    no = solve(s.project, SolveOptions())
    res = solve(s.project, SolveOptions(solve_distortion=["k1"]))
    assert res.report.average_px < 0.3 < no.report.average_px
    s.batch("Solve", res.commands())
    assert lens.distortion["k1"] == pytest.approx(k1, abs=2e-3)
    assert evaluate_error(s.project, SolveOptions()) == pytest.approx(res.report.average_px, rel=1e-3)


# ------------------------------------------------- ranges, frames, refine

def test_frame_range_and_selected_frames():
    s, truth, _ = shot(seed=10)
    res = solve(s.project, SolveOptions(frame_range=(10, 30)))
    s.batch("Solve", res.commands())
    cam = _cam(s)
    assert list(cam.curves["tx"].frames) == list(range(10, 31))
    # solve all, then re-solve only frames 5..8 with the rest held
    s.undo()
    s.batch("Solve", solve(s.project, SolveOptions()).commands())
    before = {c: cam.curves[c].copy() for c in ("tx", "rx")}
    res = solve(s.project, SolveOptions(frames=[5, 6, 7, 8], refine=True))
    assert res.report.frames_solved == 4
    s.batch("Solve frames", res.commands())
    keep = ~np.isin(cam.curves["tx"].frames, [5, 6, 7, 8])
    assert np.array_equal(cam.curves["tx"].values[keep], before["tx"].values[keep])


def test_refine_from_current_values_and_cancel():
    s, truth, _ = shot(seed=11)
    s.batch("Solve", solve(s.project, SolveOptions()).commands())
    cam = _cam(s)
    e0 = evaluate_error(s.project, SolveOptions())
    tx = cam.curves["tx"].copy()
    tx.values = tx.values + np.random.default_rng(0).normal(0, 0.5, len(tx.values))
    s.set_curve(cam.id, "tx", tx)
    assert evaluate_error(s.project, SolveOptions()) > e0 + 0.5
    res = solve(s.project, SolveOptions(refine=True, max_iterations=20))
    assert res.report.average_px == pytest.approx(e0, abs=0.01)
    from rexjaw.core.solve import SolveCancelled
    with pytest.raises(SolveCancelled):
        solve(s.project, SolveOptions(), cancel=lambda: True)


def test_solver_is_pure_and_reports():
    s, truth, _ = shot(seed=12)
    before = s.project.to_dict()
    depth = s.undo_stack.depth
    seen = []
    res = solve(s.project, SolveOptions(solve_focal=True), progress=lambda f, t: seen.append(f))
    assert s.project.to_dict() == before and s.undo_stack.depth == depth
    rep = res.report
    assert seen and seen[-1] == 1.0 and all(0 <= f <= 1 for f in seen)
    assert rep.frames_solved == N and rep.seconds > 0
    assert rep.worst_px >= rep.average_px
    assert set(rep.per_frame) == {_cam(s).id}
    assert any("focal_mm" in p for p in rep.params_solved)
    s.batch("Solve", res.commands())
    pt = next(p for p in s.project.points() if p.solved)
    assert pt.errors[_cam(s).id].evaluate(pt.errors[_cam(s).id].frames[0]) >= 0
    assert pt.error_px == pytest.approx(rep.per_point[pt.id])
