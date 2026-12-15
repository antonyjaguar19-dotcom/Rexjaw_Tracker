r"""Solver timing on a long synthetic shot.

Usage:  .venv\Scripts\python.exe tools\solve_bench.py [frames] [points]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rexjaw.core.solve import SolveOptions, native, solve  # noqa: E402
from rexjaw.core.solve import synthetic as sy  # noqa: E402


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rng = np.random.default_rng(0)
    cam = sy.SynthCamera("Cam", np.arange(1, n + 1), sy.free_move(n), focal=lambda s: 35.0)
    t = time.perf_counter()
    s, _ = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, m))], noise=0.2)
    print(f"built {n} frames x {m} points in {time.perf_counter() - t:.1f} s; C++ module: {native.available()}")
    obs = sum(len(tr.frames) for p in s.project.points() for tr in p.tracks.values())
    t = time.perf_counter()
    res = solve(s.project, SolveOptions(solve_focal=True))
    dt = time.perf_counter() - t
    print(f"{obs} observations: {res.report.summary()}  ({dt:.2f} s)")
    t = time.perf_counter()
    s.batch("Solve", res.commands())
    res = solve(s.project, SolveOptions(refine=True))
    print(f"refine: {res.report.summary()}  ({time.perf_counter() - t:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
