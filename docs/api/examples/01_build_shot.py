"""Build a small project by hand with the Session API, then save it.

Run: python -m rexjaw.cli run docs/api/examples/01_build_shot.py -- out.rjt
(`session` is predefined by `rexjaw.cli run` and in the Script Editor.)
"""
import sys

from rexjaw.api import Curve, Session, SetResult

s = globals().get("session") or Session()
lens = s.add_lens(focal_mm=35.0)
cam = s.add_camera("Main", lens_id=lens.id, first_frame=1001, last_frame=1010, width=1920, height=1080)
s.set_curve(cam.id, "tz", Curve([1001, 1010], [500.0, 400.0]))     # dolly in 100 cm
grp = s.add_group("camera", camera_id=cam.id)
for i, pos in enumerate([(0, 0, 0), (50, 0, 0), (0, 50, 0)]):
    p = s.add_point(grp.id, name=f"corner {i}")
    s.batch("Solved position", [SetResult(p.id, "pos", pos), SetResult(p.id, "solved", True)])
out = (globals().get("args") or sys.argv[1:] or ["example_shot.rjt"])[0]
print("saved", s.save(out))
