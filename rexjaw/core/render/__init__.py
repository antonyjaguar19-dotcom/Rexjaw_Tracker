"""Plate renders: undistort/redistort, STMaps, wireframe+cone overlays, playblasts.

No Qt.  Every render is a `RenderJob` (rexjaw.core.render.jobs) that reports
progress through a callback and stops when its cancel flag is set, so the UI
runs it on a worker thread and the command line runs it directly.
"""
