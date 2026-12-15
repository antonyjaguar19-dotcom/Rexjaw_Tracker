r"""Phase 3 gate numbers and tracking speed, from synthetic shots with known paths.

Usage:  .venv\Scripts\python.exe tools\track_gate_report.py [--4k]

Gate 1: pattern tracking accuracy (max and rms error against ground truth).
Gate 2 core: 40 points x 200 frames. --4k adds a speed check on 3840x2160
frames (per point and frame, through the display-LUT image controls).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rexjaw.api import Session  # noqa: E402
from rexjaw.core.scene import Track2D  # noqa: E402
from rexjaw.core.track import ArraySource, SetTrackExtra, kernels, run_tracking  # noqa: E402
from rexjaw.core.track.synthetic import make_shot  # noqa: E402


def track_shot(shot, settings=None, lut=None):
    s = Session()
    n = len(shot.frames)
    cam = s.add_camera(first_frame=shot.first, last_frame=shot.first + n - 1)
    g = s.add_group("camera", camera_id=cam.id)
    if settings:
        s.run(SetTrackExtra(("defaults",), settings))
    ids = []
    for xy in shot.truth[:, 0]:
        p = s.add_point(g.id)
        s.set_track(p.id, cam.id, Track2D([shot.first], [xy], [True], [True]))
        ids.append(p.id)
    t0 = time.perf_counter()
    run_tracking(s, ArraySource(shot.frames, lut), cam.id, ids, "forward", shot.first, shot.first,
                 shot.first + n - 1)
    dt = time.perf_counter() - t0
    errs, tracked = [], 0
    for i, pid in enumerate(ids):
        t = s.find(pid).tracks[cam.id]
        tracked += len(t.frames)
        errs.append(np.hypot(*(t.xy - shot.truth[i, t.frames - shot.first]).T))
    e = np.concatenate(errs)
    return e.max(), float(np.sqrt((e ** 2).mean())), tracked, len(ids) * n, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--4k", dest="uhd", action="store_true")
    args = ap.parse_args()
    print(f"C++ kernels: {'yes' if kernels.native_available() else 'no (fallback)'}")
    shot = make_shot(480, 360, 120, 16, first=1001, seed=7)
    for label, st in (("similarity (default)", None), ("affine, boxes at 30 deg", {"deform": "affine", "angle": 30}),
                      ("translation only", {"deform": "translation"})):
        mx, rms, n, want, dt = track_shot(shot, {"image": "raw", **(st or {})})
        print(f"gate 1  {label:26s} max {mx:.4f} px  rms {rms:.4f} px  frames {n}/{want}  {dt:.2f} s")
    shot = make_shot(560, 400, 200, 40, first=1001, seed=11, border=100)
    mx, rms, n, want, dt = track_shot(shot, {"image": "raw"})
    print(f"gate 2  40 points x 200 frames     max {mx:.4f} px  rms {rms:.4f} px  frames {n}/{want}  {dt:.2f} s"
          f"  ({1000 * dt / want:.2f} ms per point-frame)")
    if args.uhd:
        from rexjaw.core.color import ColorManager

        cm = ColorManager()
        d = cm.default_display()
        lut = cm.display_lut("Linear Rec.709 (sRGB)", d, cm.default_view(d))
        shot = make_shot(3840, 2160, 20, 40, first=1, seed=2, border=300)
        mx, rms, n, want, dt = track_shot(shot, None, lut)
        print(f"4K      40 points x 20 frames      max {mx:.4f} px  rms {rms:.4f} px  {dt:.2f} s"
              f"  ({1000 * dt / want:.2f} ms per point-frame)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
