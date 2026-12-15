r"""Print the measured numbers behind the Phase 5, 6 and 8 gate tests.

Usage:  .venv\Scripts\python.exe tools\solve_gates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rexjaw.core.solve import SolveOptions, solve  # noqa: E402
from rexjaw.core.solve import synthetic as sy  # noqa: E402

N = 60


def phase5():
    rng = np.random.default_rng(1)
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: 40.0)
    s, _ = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 80))], noise=0.2, seed=1)
    s.set_attr(s.project.lenses[0].id, "focal_mm", 34.0)
    r = solve(s.project, SolveOptions(solve_focal=True)).report
    print(f"free move : {r.average_px:.3f} px, focal {r.focal_mm['Lens 1']:.3f} mm (truth 40, start 34), "
          f"err {abs(r.focal_mm['Lens 1'] / 40 - 1) * 100:.3f} %, {r.seconds:.1f} s")
    rng = np.random.default_rng(2)
    centre = np.array([10.0, 150.0, -30.0])
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.nodal_pan(N, centre), focal=lambda s: 30.0)
    d = rng.normal(size=(150, 3))
    pts = d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(300, 2000, (150, 1)) + centre
    s, _ = sy.build([cam], [sy.SynthGroup("camera", pts)], noise=0.2, seed=2)
    s.set_attr(s.project.lenses[0].id, "focal_mm", 26.0)
    r = solve(s.project, SolveOptions(mode="nodal", solve_focal=True)).report
    print(f"nodal     : {r.average_px:.3f} px, focal {r.focal_mm['Lens 1']:.3f} mm (truth 30), "
          f"err {abs(r.focal_mm['Lens 1'] / 30 - 1) * 100:.3f} %, {r.seconds:.1f} s")
    rng = np.random.default_rng(3)
    zoom = lambda t: 35.0 + 20 * max(0.0, (t - 1) / (N - 1)) ** 1.5  # noqa: E731
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.free_move(N), focal=zoom)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 100))], noise=0.2, seed=3)
    res = solve(s.project, SolveOptions(solve_focal=True, animated_focal=True))
    s.batch("Solve", res.commands())
    f = s.project.cameras[0].curves["focal"].evaluate(np.arange(1, N + 1.0))
    rel = np.abs(f / truth["cameras"]["Cam"]["focal"] - 1) * 100
    print(f"zoom      : {res.report.average_px:.3f} px, focal err mean {rel.mean():.3f} % max {rel.max():.3f} %, "
          f"{res.report.seconds:.1f} s")
    rng = np.random.default_rng(4)

    def pose(t):
        u = (t - 1) / (N - 1)
        return (np.array([-150 + 300 * u, 10 * np.sin(6 * u), -20 + 30 * u]),
                np.array([-3 + 2 * np.sin(2 * u), 15 - 30 * u, 3 * np.sin(5 * u)]))
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), pose, focal=lambda t: 35.0, rs=0.6)
    s, _ = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 100))], noise=0.2, seed=4)
    s.set_attr(s.project.lenses[0].id, "focal_mm", 33.0)
    plain = solve(s.project, SolveOptions(solve_focal=True)).report
    r = solve(s.project, SolveOptions(solve_focal=True, solve_rolling_shutter=True)).report
    print(f"rolling   : {r.average_px:.3f} px (without RS model {plain.average_px:.3f}), readout "
          f"{r.extra['Cam.rs_readout']:.4f} (truth 0.6), focal err {abs(r.focal_mm['Lens 1'] / 35 - 1) * 100:.3f} %, "
          f"{r.seconds:.1f} s")


def phase6():
    for noise in (0.1, 0.2):
        s, truth, theta = sy.door_shot(N, noise=noise)
        door = next(g for g in s.project.groups if g.kind == "object")
        s.set_attr(door.id, "pivot_pos", tuple(truth["hinge"]))
        s.set_attr(door.id, "solve_channels", "ry")
        res = solve(s.project, SolveOptions())
        s.batch("Solve", res.commands())
        f = np.arange(1, N + 1.0)
        e = door.curves["ry"].evaluate(f) - np.array([theta(x) for x in f])
        print(f"hinge (noise {noise}): {res.report.average_px:.3f} px, angle err max {np.abs(e).max():.4f} deg, "
              f"rms {np.sqrt((e * e).mean()):.4f} deg")


def phase8():
    sys.path.insert(0, str(ROOT / "tests"))
    import test_phase8_gate as t8
    s, _ = t8.three_camera_shot()
    r = solve(s.project, SolveOptions()).report
    per = {c.name: np.mean(list(r.per_frame[c.id].values())) for c in s.project.cameras}
    print("3 cameras : " + ", ".join(f"{k} {v:.3f} px" for k, v in per.items()) + f", {r.seconds:.1f} s")
    for noise in (0.1, 0.2):
        rng = np.random.default_rng(9)
        static = sy.box_points(rng, 80)
        base = rng.uniform([-60, -40, -480], [60, 80, -380], (20, 3))
        phase = rng.uniform(0, 2 * np.pi, (20, 3))
        amp = rng.uniform(5, 25, (20, 3))
        mocap = lambda t: base + amp * np.sin(0.15 * t + phase)  # noqa: E731
        cams = [sy.SynthCamera("Main", np.arange(1, N + 1), sy.free_move(N), focal=lambda t: 35.0),
                sy.SynthCamera("W1", np.arange(1, N + 1), t8.wit1, focal=lambda t: 24.0),
                sy.SynthCamera("W2", np.arange(-1, N - 1), t8.wit2, focal=lambda t: 30.0, offset=2)]
        s, truth = sy.build(cams, [sy.SynthGroup("camera", static), sy.SynthGroup("mocap", mocap, name="Mocap")],
                            noise=noise, seed=9)
        t8._survey(s, truth)
        res = solve(s.project, SolveOptions())
        s.batch("Solve", res.commands())
        g = next(x for x in s.project.groups if x.kind == "mocap")
        errs = []
        for i, pt in enumerate(g.points):
            f = pt.curves["pos_x"].frames
            X = np.stack([pt.curves[c].values for c in ("pos_x", "pos_y", "pos_z")], 1)
            errs += list(np.linalg.norm(X - np.array([mocap(float(x))[i] for x in f]), axis=1))
        errs = np.array(errs)
        print(f"mocap (noise {noise}): {len(errs)} point-frames, error mean {errs.mean():.4f} cm, "
              f"max {errs.max():.4f} cm")


if __name__ == "__main__":
    phase5()
    phase6()
    phase8()
