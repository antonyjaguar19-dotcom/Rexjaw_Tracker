"""The QC shots: what each one tests and its ground-truth lens and camera.

Shared by the Blender generator (tools/qc/blender_shots.py), the plate
post-process (tools/qc/make_plates.py) and the comparison (tools/qc/compare.py).
Frames 1001..1072, 24 fps, 1920 x 1080 plates on a 36 x 20.25 mm filmback.

Lens distortion uses the "3DE4 Radial - Standard, Degree 4" model with only the
radial terms (Distortion - Degree 2 = c2, Quartic Distortion - Degree 4 = c4),
which maps distorted to undistorted diagonally normalised coordinates:
    p_u = p_d * (1 + c2 r^2 + c4 r^4),  r = |p_d|
"""
from __future__ import annotations

FIRST, LAST = 1001, 1072
W, H = 1920, 1080
FB_W, FB_H = 36.0, 20.25
OVERSCAN = 1.25          # undistorted renders are this much larger, same pixel size


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def tnorm(f):
    return (f - FIRST) / (LAST - FIRST)


SHOTS = {
    "s1_easy": dict(
        title="Easy: dolly arc, 35 mm, mild static distortion",
        path="arc", focal=lambda f: 35.0, focus=lambda f: 6.0,
        c2=lambda f: 0.03, c4=lambda f: -0.004, mblur=False, rs=0.0),
    "s2_motion_blur": dict(
        title="Motion blur: fast handheld move, 180 degree shutter, 28 mm",
        path="shaky", focal=lambda f: 28.0, focus=lambda f: 6.0,
        c2=lambda f: 0.02, c4=lambda f: 0.0, mblur=True, rs=0.0),
    "s3_rolling_shutter": dict(
        title="Rolling shutter: fast pans, top-to-bottom readout 0.45 frame, 35 mm",
        path="whip", focal=lambda f: 35.0, focus=lambda f: 6.0,
        c2=lambda f: 0.0, c4=lambda f: 0.0, mblur=False, rs=0.45),
    "s4_anim_distortion": dict(
        title="Animated distortion: focus pull 1.5 m to 8 m changes distortion, 30 mm",
        path="arc", focal=lambda f: 30.0, focus=lambda f: lerp(1.5, 8.0, smooth(tnorm(f))),
        c2=lambda f: lerp(0.07, 0.02, smooth(tnorm(f))), c4=lambda f: 0.0, mblur=False, rs=0.0),
    "s5_anim_focal": dict(
        title="Animated focal length: zoom 30 to 65 mm while dollying, static distortion",
        path="zoomdolly", focal=lambda f: lerp(30.0, 65.0, smooth(tnorm(f))), focus=lambda f: 6.0,
        c2=lambda f: 0.02, c4=lambda f: 0.0, mblur=False, rs=0.0),
    "s6_anim_focal_distortion": dict(
        title="Animated focal length and distortion: zoom 24 to 60 mm, distortion follows the zoom",
        path="zoomdolly", focal=lambda f: lerp(24.0, 60.0, smooth(tnorm(f))), focus=lambda f: 6.0,
        c2=None, c4=lambda f: 0.0, mblur=False, rs=0.0),
}


def c2_of_focal(focal):
    """s6: distortion as a function of the zoom (wide end barrel, long end nearly none)."""
    return lerp(0.08, 0.008, (focal - 24.0) / 36.0)


SHOTS["s6_anim_focal_distortion"]["c2"] = lambda f: c2_of_focal(SHOTS["s6_anim_focal_distortion"]["focal"](f))


def lens_at(name, f):
    s = SHOTS[name]
    return dict(focal=float(s["focal"](f)), focus=float(s["focus"](f)),
                c2=float(s["c2"](f)), c4=float(s["c4"](f)))
