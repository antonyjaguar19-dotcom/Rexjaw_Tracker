"""Render the undistorted plate of the first camera, with progress.

Run: python -m rexjaw.cli run docs/api/examples/03_render_ud.py shot.rjt -- render/ud.####.exr
"""
import sys

from rexjaw.core.render.jobs import RenderSettings, make_job

out = (globals().get("args") or sys.argv[1:] or ["render/ud.####.exr"])[0]
job = make_job("ud", session.project, RenderSettings(output=out, filter="bilinear"))  # noqa: F821
res = job.run(progress=lambda frac, text: print(f"{frac:4.0%} {text}"))
print(res.notes)
