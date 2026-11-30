"""Phase 9 gate: an object lined up on a known 3D corner projects within 1 px of its
true plate position across the whole shot; lineup through lens distortion."""
import numpy as np
import pytest

from rexjaw.core import lens as lensmod
from rexjaw.core.geometry import lineup, plate_proj, xform
from rexjaw.core.geometry.loader import mesh_data
from rexjaw.core.scene import Curve

from tests.phase9_util import solved_shot

N = 30


class _K1(lensmod.LensModel):
    """Test-only radial model (k1 on the normalised plate radius)."""
    name = "phase9_test_k1"
    params = (lensmod.ParamSpec("k1", "k1"),)

    def distort(self, xy, p, ctx):
        c = np.array([ctx.width_px / 2, ctx.height_px / 2])
        d = (np.asarray(xy, np.float64) - c) / (ctx.width_px / 2)
        r2 = np.sum(d * d, axis=-1, keepdims=True)
        return c + d * (1 + p.get("k1", 0.0) * r2) * (ctx.width_px / 2)

    def undistort(self, xy, p, ctx):
        c = np.array([ctx.width_px / 2, ctx.height_px / 2])
        y = (np.asarray(xy, np.float64) - c) / (ctx.width_px / 2)
        x = y.copy()
        for _ in range(60):
            r2 = np.sum(x * x, axis=-1, keepdims=True)
            x = y / (1 + p.get("k1", 0.0) * r2)
        return c + x * (ctx.width_px / 2)


def _shot(distort: bool):
    s, truth, cam, pts = solved_shot(N, 20)
    if distort:
        lensmod.register(_K1())
        lens = s.project.find(cam.lens_id)
        lens.model = _K1.name          # test model, bypassing the enum on purpose
        lens.distortion = {"k1": -0.08}
    return s, cam


TRUE_T, TRUE_R = (40.0, -20.0, -420.0), (12.0, -35.0, 7.0)
SIZE = {"size_x": 80.0, "size_y": 50.0, "size_z": 60.0}


def _lineup_case(s, cam, frames, noise, group=None, seed=0):
    p = s.project
    m = s.add_mesh("primitive:cube", translate=TRUE_T, rotate=TRUE_R, group_id=group.id if group else "")
    s.set_data(m.id, "params", dict(SIZE))
    md = mesh_data(p, m)
    truth = {f: xform.camera_view(p, cam, f).project(
        xform.apply(xform.mesh_to_world(p, m, f), md.vertices))[0] for f in range(1, N + 1)}
    rng = np.random.default_rng(seed)
    entries = []
    for f in frames:
        for v in (0, 1, 2, 3, 4, 6):
            xy = truth[f][v] + rng.normal(0, noise, 2)
            entries.append(lineup.make_entry(md.vertices[v], xy, cam.id, f, vertex=v))
    s.set_data(m.id, "lineup", entries)
    # start well off
    s.set_attr(m.id, "translate", (TRUE_T[0] + 35, TRUE_T[1] - 25, TRUE_T[2] + 60))
    s.set_attr(m.id, "rotate", (TRUE_R[0] - 15, TRUE_R[1] + 20, TRUE_R[2] + 10))
    cmds, rms, mx = lineup.solve_commands(p, m)
    s.batch("Align to lineup", cmds)
    corner = 6
    worst = max(np.linalg.norm(xform.camera_view(p, cam, f).project(
        xform.apply(xform.mesh_to_world(p, m, f), md.vertices[corner:corner + 1]))[0][0] - truth[f][corner])
        for f in range(1, N + 1))
    return m, rms, worst


@pytest.mark.parametrize("distort", [False, True])
def test_lineup_gate_known_corner_within_1px(distort):
    s, cam = _shot(distort)
    _m, rms, worst = _lineup_case(s, cam, frames=(1, 15, 30), noise=0.3)
    print(f"distort={distort}: lineup rms {rms:.3f} px, known corner worst over {N} frames {worst:.3f} px")
    assert worst < 1.0


def test_lineup_on_moving_object():
    s, cam = _shot(False)
    g = s.add_group("object", pivot_pos=(40.0, -20.0, -420.0), camera_id=cam.id)
    t = np.linspace(0, 1, N)
    g.curves["ry"] = Curve(list(range(1, N + 1)), 40 * t)
    g.curves["tx"] = Curve(list(range(1, N + 1)), 30 * t)
    _m, rms, worst = _lineup_case(s, cam, frames=(1, 30), noise=0.3, group=g)
    print(f"moving object: rms {rms:.3f} px, worst {worst:.3f} px")
    assert worst < 1.0


def test_wire_on_plate_follows_distortion():
    s, cam = _shot(True)
    p = s.project
    m = s.add_mesh("primitive:cube", translate=TRUE_T, rotate=TRUE_R)
    md = mesh_data(p, m)
    view = xform.camera_view(p, cam, 10)
    V = xform.apply(xform.mesh_to_world(p, m, 10), md.vertices)
    seg = plate_proj.wire_on_plate(view, V, md.edges)
    assert len(seg) == 8 * len(md.edges)
    ends = plate_proj.wire_on_plate(view, V, md.edges, k=1)
    ideal, _ = view.project_ideal(V)
    assert np.abs(ends.reshape(-1, 2) - view.distort(ideal[md.edges.reshape(-1)])).max() < 1e-9
    tuv = plate_proj.texture_coords(view, V)
    assert np.allclose(tuv[:, :2] * (view.width, view.height), view.project(V)[0])
    assert lineup.residuals(p, m).shape == (0, 2)
