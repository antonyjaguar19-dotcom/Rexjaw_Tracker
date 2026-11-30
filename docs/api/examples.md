# Examples

Each script runs with `python -m rexjaw.cli run <script> [project] -- [args]`, in the Script Editor (F9), or as a custom tool. They are executed by tests/test_phase11_gate.py.

## 01_build_shot.py

```python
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
```

## 02_export_all.py

```python
"""Export the open project to every format and verify the Maya file.

Run: python -m rexjaw.cli run docs/api/examples/02_export_all.py shot.rjt -- out_folder
"""
import sys
from pathlib import Path

from rexjaw.core.export import ExportOptions, export_scene, formats
from rexjaw.core.export.readback import verify

folder = Path((globals().get("args") or sys.argv[1:] or ["exports"])[0])
for f in formats():
    res = export_scene(session.project, f.name, folder / f"shot_{f.name}{f.extension}", ExportOptions())  # noqa: F821
    print(f.name, "->", ", ".join(res.files))
print("maya check:", verify(session.project, "maya", folder / "shot_maya.ma"))  # noqa: F821
```

## 03_render_ud.py

```python
"""Render the undistorted plate of the first camera, with progress.

Run: python -m rexjaw.cli run docs/api/examples/03_render_ud.py shot.rjt -- render/ud.####.exr
"""
import sys

from rexjaw.core.render.jobs import RenderSettings, make_job

out = (globals().get("args") or sys.argv[1:] or ["render/ud.####.exr"])[0]
job = make_job("ud", session.project, RenderSettings(output=out, filter="bilinear"))  # noqa: F821
res = job.run(progress=lambda frac, text: print(f"{frac:4.0%} {text}"))
print(res.notes)
```

## 04_custom_tool.py

```python
"""Select points with a large solve error (a custom tool template).

Copy into <config folder>/tools/ or <project folder>/tools/ and it appears in
Tools > Custom Tools.  In the app `window` is defined as well as `session`.
"""
TOOL_NAME = "Report Bad Points"
LIMIT_PX = 1.0

bad = [p for p in session.project.points() if p.solved and p.error_px > LIMIT_PX]  # noqa: F821
for p in bad:
    print(f"{p.name}: {p.error_px:.2f} px")
print(f"{len(bad)} point(s) above {LIMIT_PX} px")
if "window" in globals() and bad:
    window.browser.select([p.id for p in bad])  # noqa: F821
```
