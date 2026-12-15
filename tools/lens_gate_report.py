r"""Print the Phase 2 lens gate numbers.

    .venv\Scripts\python.exe tools\lens_gate_report.py
"""
from __future__ import annotations

import dataclasses
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    from lens_fixtures import REALISTIC, ctx_for

    from rexjaw.core.lens import LensContext, backend, get_model
    from rexjaw.core.lens.calib_grid import calibrate_grid, chart_homography, detect_grid, render_chart
    from rexjaw.core.lens.stmap import (overscan_box, read_stmap, redistort_stmap, st_to_pixels,
                                        undistort_stmap, write_stmap)

    print("Gate 1: distort/undistort round trip over the frame (max px)")
    for be in ["numpy"] + (["native"] if backend.cpp_module() is not None else []):
        os.environ["REXJAW_LENS_BACKEND"] = be
        for name, (p, _) in REALISTIC.items():
            m, ctx = get_model(name), ctx_for(name)
            gx, gy = np.meshgrid(np.linspace(0.5, ctx.width_px - 0.5, 193), np.linspace(0.5, ctx.height_px - 0.5, 121))
            xy = np.stack([gx, gy], -1).reshape(-1, 2)
            e1 = np.linalg.norm(m.distort(m.undistort(xy, p, ctx), p, ctx) - xy, axis=1).max()
            e2 = np.linalg.norm(m.undistort(m.distort(xy, p, ctx), p, ctx) - xy, axis=1).max()
            print(f"  {be:6s} {name:26s} {max(e1, e2):.2e}")
    os.environ.pop("REXJAW_LENS_BACKEND", None)

    print("Gate 2: synthetic grid chart calibration (radial_standard_deg4, 2 frames, focal solved from 28 mm)")
    ctx = LensContext(1920, 1080, (24.89, 14.0), 1.0, focal_mm=20.0, center_offset_mm=(0.04, -0.02))
    truth = {"Distortion - Degree 2": -0.09, "U - Degree 2": 0.003, "V - Degree 2": -0.002,
             "Quartic Distortion - Degree 4": 0.025}
    m = get_model("radial_standard_deg4")
    dets = []
    for k, tilt in enumerate([(20, -15, 5), (-18, 20, -4)]):
        H = chart_homography(ctx, (14, 9), 0.8, tilt)
        dets.append(detect_grid(render_chart(m.name, truth, ctx, H, (14, 9), 4), (13, 8), k + 1))
    r = calibrate_grid(m.name, dets, dataclasses.replace(ctx, focal_mm=28.0), solve_focal=True)
    gx, gy = np.meshgrid(np.linspace(0.5, 1919.5, 80), np.linspace(0.5, 1079.5, 45))
    xy = np.stack([gx, gy], -1).reshape(-1, 2)
    p = m.defaults()
    p.update(r.params)
    diff = np.linalg.norm(m.undistort(xy, p, dataclasses.replace(ctx, focal_mm=r.focal_mm))
                          - m.undistort(xy, truth, ctx), axis=1)
    print(f"  residual {r.rms_px:.3f} px RMS, {r.max_px:.3f} px max; focal {r.focal_mm:.4f} mm (true 20); "
          f"lens vs truth over the frame {diff.mean():.3f} px mean, {diff.max():.3f} px max")

    print("Gate 3: STMap (32-bit EXR) vs model at pixel centres (max px)")
    tmp = Path(tempfile.mkdtemp(prefix="rexjaw_stmap_"))
    for name, (p, _) in REALISTIC.items():
        m, ctx = get_model(name), ctx_for(name)
        box = overscan_box(m, p, ctx)
        x0, y0, x1, y1 = box
        und = read_stmap(write_stmap(tmp / "u.exr", undistort_stmap(m, p, ctx, box)))
        red = read_stmap(write_stmap(tmp / "r.exr", redistort_stmap(m, p, ctx, box)))
        gx, gy = np.meshgrid(np.arange(x1 - x0) + x0 + 0.5, np.arange(y1 - y0) + y0 + 0.5)
        want = m.distort(np.stack([gx, gy], -1).reshape(-1, 2), p, ctx).reshape(gx.shape + (2,))
        ok = np.isfinite(want).all(-1)
        e_u = np.linalg.norm(st_to_pixels(und, ctx.width_px, ctx.height_px)[ok] - want[ok], axis=-1).max()
        gx, gy = np.meshgrid(np.arange(ctx.width_px) + 0.5, np.arange(ctx.height_px) + 0.5)
        want = m.undistort(np.stack([gx, gy], -1).reshape(-1, 2), p, ctx).reshape(gx.shape + (2,))
        e_r = np.linalg.norm(st_to_pixels(red, x1 - x0, y1 - y0, (x0, y0)) - want, axis=-1).max()
        print(f"  {name:26s} plate {ctx.width_px}x{ctx.height_px} overscan {x1 - x0}x{y1 - y0}: "
              f"undistort {e_u:.4f}, redistort {e_r:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
