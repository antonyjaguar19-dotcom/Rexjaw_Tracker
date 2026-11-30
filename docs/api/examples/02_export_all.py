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
