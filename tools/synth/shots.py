"""The QA shot catalogue: seven synthetic shots with known answers.

    python -m tools.synth.shots [names...] --out build/qa/shots [--frames N] [--scale S] [--ss 2]

Shot names (see SHOTS): nodal_pan, handheld_blur, zoom, distortion,
rolling_shutter, moving_object, two_camera.  Every shot writes
<out>/<name>/<camera>/{exr,jpg}/<name>_<camera>.####.(exr|jpg) and
<out>/<name>/truth.json (camera poses, focal, lens, tracks, 3D points).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.synth.synth import (CameraRig, Face, Lens, Pose, Scene, SceneObject, Shot, box_faces, euler_zxy,  # noqa: E402
                               generate, look_at, smooth)

FIRST = 1001
FILMBACK = (36.0, 20.25)
BASE_W, BASE_H = 960, 540
X, Y, Z = np.eye(3)


def _size(scale):
    return int(round(BASE_W * scale / 2) * 2), int(round(BASE_H * scale / 2) * 2)


def _last(frames):
    return FIRST + (frames or 48) - 1


def _u(t, frames):
    """Normalised shot time 0..1 over the shot."""
    return (t - FIRST) / max(1.0, (frames or 48) - 1)


def static(c=(0, 0, 0), r=(0, 0, 0)):
    p = Pose.of(c, euler_zxy(r))
    return lambda t: p


def environment(seed: int = 1) -> list[SceneObject]:
    """Ground, back wall, side wall and three static boxes (all world space)."""
    ground = Face("ground", np.array([0.0, 0.0, -200.0]), X, -Z, 1400.0, 1000.0, seed * 100 + 1,
                  (0.95, 0.9, 0.82), 90.0, 6.0, 0.55)
    back = Face("back", np.array([0.0, 260.0, -650.0]), X, Y, 1400.0, 260.0, seed * 100 + 2,
                (0.85, 0.9, 1.0), 90.0, 6.0, 0.6)
    side = Face("side", np.array([-750.0, 200.0, -150.0]), -Z, Y, 500.0, 200.0, seed * 100 + 3,
                (1.0, 0.88, 0.85), 90.0, 6.0, 0.6)
    objs = [SceneObject("ground", [ground]), SceneObject("back", [back]), SceneObject("side", [side])]
    for k, (name, size, c, r) in enumerate([
        ("boxA", (140, 140, 140), (-220, 70, -180), (0, 20, 0)),
        ("boxB", (100, 60, 160), (180, 30, -60), (0, -35, 0)),
        ("boxC", (80, 200, 80), (40, 100, -380), (0, 10, 0)),
    ]):
        objs.append(SceneObject(name, box_faces(name, size, seed * 10 + k, cell=45.0, r=4.5, density=0.7),
                                static(c, r)))
    return objs


def _cam(name, scale, frames, pose, focal, **kw) -> CameraRig:
    w, h = _size(scale)
    return CameraRig(name, w, h, FILMBACK, pose, focal, first_frame=kw.pop("first_frame", FIRST),
                     last_frame=kw.pop("last_frame", _last(frames)), **kw)


def _handheld(t, amp_deg=0.4, seed=0):
    """Smooth pseudo-random shake (sum of sines), degrees."""
    k = np.array([0.37, 0.61, 0.23]) + 0.05 * seed
    return amp_deg * np.array([math.sin(k[0] * t + 1.3 * seed) + 0.5 * math.sin(2.3 * k[1] * t),
                               math.sin(k[1] * t + 0.7) + 0.4 * math.sin(1.9 * k[2] * t + seed),
                               0.5 * math.sin(k[2] * t + 2.1)])


# ===================================================================== shots


def nodal_pan(scale=1.0, frames=None):
    C = np.array([0.0, 150.0, 480.0])

    def pose(t):
        u = _u(t, frames)
        return Pose.of(C, euler_zxy((-9.0, 12.0 - 24.0 * smooth(u), 0.0)))

    cam = _cam("main", scale, frames, pose, lambda t: 35.0)
    return Shot("nodal_pan", "Nodal pan on a tripod: fixed centre, 24 deg yaw, 35 mm", Scene(environment()), [cam])


def handheld_blur(scale=1.0, frames=None):
    tgt = np.array([0.0, 70.0, -200.0])

    def pose(t):
        u = _u(t, frames)
        C = np.array([-160.0 + 300.0 * u, 145.0 + 6.0 * math.sin(0.5 * t), 470.0 - 80.0 * u])
        C = C + 1.5 * np.array([math.sin(0.9 * t), math.sin(1.3 * t + 1), math.sin(0.7 * t + 2)])
        return Pose.of(C, look_at(C, tgt) @ euler_zxy(_handheld(t, 0.5)))

    cam = _cam("main", scale, frames, pose, lambda t: 32.0, shutter=0.5)
    return Shot("handheld_blur", "Handheld free move, 3 m walk with shake, 32 mm, 180 deg shutter motion blur",
                Scene(environment(2)), [cam])


def zoom(scale=1.0, frames=None):
    tgt = np.array([-20.0, 80.0, -250.0])

    def pose(t):
        u = _u(t, frames)
        C = np.array([-60.0 + 120.0 * u, 160.0, 520.0 - 40.0 * u])
        return Pose.of(C, look_at(C, tgt))

    def focal(t):
        return 30.0 + 30.0 * float(smooth(_u(t, frames)))

    cam = _cam("main", scale, frames, pose, focal)
    return Shot("zoom", "Zoom 30 -> 60 mm with a 1.2 m truck", Scene(environment(3)), [cam])


def distortion(scale=1.0, frames=None):
    tgt = np.array([0.0, 60.0, -200.0])

    def pose(t):
        a = math.radians(-25.0 + 40.0 * _u(t, frames))
        C = np.array([520.0 * math.sin(a), 170.0, -200.0 + 620.0 * math.cos(a)])
        return Pose.of(C, look_at(C, tgt, 1.5))

    cam = _cam("main", scale, frames, pose, lambda t: 24.0, lens=Lens(k1=-0.06, k2=0.008))
    return Shot("distortion", "Orbit, 24 mm, mild barrel distortion (k1 -0.06, k2 0.008 on the half diagonal)",
                Scene(environment(4)), [cam])


def rolling_shutter(scale=1.0, frames=None):
    tgt0 = np.array([-250.0, 80.0, -250.0])

    def pose(t):
        u = _u(t, frames)
        C = np.array([-80.0 + 160.0 * u, 150.0, 480.0])
        # whip pan with changing speed (0 -> ~1.3 deg/frame -> 0) and a tilt bob, so the
        # readout is observable (a constant angular rate is mostly absorbed by a sheared scene)
        yaw = 40.0 * float(smooth(u))
        tilt = 3.0 * math.sin(2 * math.pi * 1.5 * u)
        return Pose.of(C, look_at(C, tgt0) @ euler_zxy((tilt, -yaw, 0.0)))

    cam = _cam("main", scale, frames, pose, lambda t: 28.0, readout=0.6)
    return Shot("rolling_shutter", "Whip pan (varying speed) + tilt bob + truck, 0.6 frame rolling-shutter readout, 28 mm",
                Scene(environment(5)), [cam])


def moving_object(scale=1.0, frames=None):
    tgt = np.array([0.0, 60.0, -150.0])

    def cpose(t):
        u = _u(t, frames)
        C = np.array([-60.0 + 120.0 * u, 165.0, 500.0 - 30.0 * u])
        return Pose.of(C, look_at(C, tgt))

    def opose(t):
        u = _u(t, frames)
        return Pose.of((-160.0 + 260.0 * u, 50.0, -40.0 + 40.0 * u), euler_zxy((0.0, -20.0 + 70.0 * u, 0.0)))

    objs = environment(6)
    objs.append(SceneObject("mover", box_faces("mover", (110, 100, 110), 66, cell=35.0, r=4.0, density=0.85,
                                               tint=(1.0, 0.8, 0.6)), opose, moving=True))
    cam = _cam("main", scale, frames, cpose, lambda t: 35.0)
    return Shot("moving_object", "Slow truck; a box slides 2.6 m and turns 70 deg (object track)",
                Scene(objs), [cam])


def two_camera(scale=1.0, frames=None):
    tgt = np.array([0.0, 70.0, -200.0])

    def mpose(t):
        u = _u(t, frames)
        C = np.array([-200.0 + 260.0 * u, 155.0, 460.0 - 60.0 * u])
        return Pose.of(C, look_at(C, tgt))

    def wpose(t):
        u = _u(t, frames)
        C = np.array([480.0 - 20.0 * u, 210.0, 230.0 + 15.0 * u])
        return Pose.of(C, look_at(C, tgt + np.array([-60.0, 0.0, 0.0])))

    main = _cam("main", scale, frames, mpose, lambda t: 30.0)
    # Witness plate frame f shows shot frame f - 2 (frame_offset -2): it started 2 frames late.
    wit = _cam("witness", scale * 0.75, frames, wpose, lambda t: 26.0, frame_offset=-2,
               first_frame=FIRST + 2, last_frame=_last(frames) + 2)
    return Shot("two_camera", "Main camera + witness camera; witness frame = shot frame + 2 (offset -2)",
                Scene(environment(7)), [main, wit])


SHOTS = ["nodal_pan", "handheld_blur", "zoom", "distortion", "rolling_shutter", "moving_object", "two_camera"]



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=SHOTS)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "build" / "qa" / "shots"))
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ss", type=int, default=2, help="supersamples per axis (time samples for blur = ss^2)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--truth-only", action="store_true", help="rewrite truth.json, keep the images")
    a = ap.parse_args(argv)
    for n in a.names:
        if n not in SHOTS:
            ap.error(f"unknown shot {n}; choose from {SHOTS}")
        t0 = time.perf_counter()
        folder = generate(n, Path(a.out), ss=a.ss, workers=a.workers, frames=a.frames, scale=a.scale,
                          render=not a.truth_only)
        print(f"  -> {folder} in {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
