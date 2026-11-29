"""Feature extensions for the main window.

Every module in this package that defines ``install(window)`` is loaded at
start-up, in alphabetical order. An extension adds its panels with
``window.add_dock(...)``, its actions with ``window.reg.add(...)`` (into
``window.track_menu``, ``lens_menu``, ``solve_menu``, ``scene_menu``,
``tools_menu``, ``import_menu``, ``export_menu`` or ``view_menu``), viewport
drawing with ``window.viewport.overlays.append(fn)`` and viewport mouse tools
with ``window.viewport.set_tool(tool)``. It must not edit main_window.py.
Modules whose name starts with "_" are skipped.
"""
