# RexJaw Tracker conventions

Every team builds against these. Changing one needs the tech lead.

## Coordinates and units

| Thing | Convention |
| --- | --- |
| Plate pixels | Full-resolution display window. Origin at the top-left corner of the image, x right, y down. The centre of the first pixel is (0.5, 0.5). Proxy images are always mapped back to full resolution. |
| World | Right-handed, **Y up**, scene units from `Project.units` (default cm). |
| Camera | Looks down its local **-Z**, local +Y up, +X right (the Maya and OpenGL convention). |
| Camera channels | Curves on the Camera node: `tx ty tz` = camera centre in world, `rx ry rz` = rotation in degrees, applied in `Camera.rotation_order` (default ZXY). Together they form the camera-to-world transform. `focal` overrides `Lens.focal_mm` per frame when present. |
| Object groups | Curves on the PointGroup: `tx ty tz rx ry rz` = pivot transform relative to its parent pivot (or world). Static pivot offset and orientation come from `pivot_pos` and `pivot_rot`. Point `pos` is in the group's local space. Camera groups have no motion curves, and their point `pos` is in world space. |
| Frames | Integer frame numbers as on the plate files. Witness cameras: shot frame = camera frame + `Camera.frame_offset`. |
| Filmback | Millimetres, width x height of the area the plate covers. |
| Focal | Millimetres. Pixel focal: fx = focal_mm / filmback_w_mm * width_px, and fy = fx * pixel_aspect for anamorphic plates (pixel_aspect > 1 means pixels are wider than tall). |
| Angles | Degrees in the scene and UI, radians only inside maths code. |

## Animated channels (`Node.curves`)

- Camera: `tx ty tz rx ry rz focal`.
- Lens: `focal_mm`, `focus_m`, and one `dist:<param>` per animated distortion parameter.
- PointGroup: `tx ty tz rx ry rz` (pivot motion).
- `Node.locked` holds channel names that the solver and the curve filters must not change.
- Per-frame solve error: `Point.errors[camera_id]`, a Curve in pixels.

## Lens interface

`rexjaw.core.lens`: `distort(camera, lens, frame, xy_px, w, h)` maps ideal to distorted plate pixels, and `undistort(...)` is the inverse. Models register with `register()`. Distortion parameters live in `Lens.distortion` (static) and in `dist:` curves (animated).

## Undo

Every change to the project goes through `rexjaw.api.Session`, using `set_attr`, `set_curve`, `set_track`, `set_locked`, `set_data`, `add_*`, `remove`, or `batch(label, [commands])` for many commands. Solvers write all their results in one `batch` so a single undo reverts the whole solve. `SetResult` writes read-only result attributes.

## Code layout and ownership

| Area | Owner | Where |
| --- | --- | --- |
| Lens and distortion (Phase 2) | Lens engineer | `rexjaw/core/lens/`, `rexjaw/ui/extensions/lens_*.py`, `cpp/modules/lens/` |
| 2D tracking (Phase 3) | Tracking engineer | `rexjaw/core/track/`, `rexjaw/ui/extensions/track_*.py`, `cpp/modules/track/` |
| Timeline and graph editor (Phase 4) | Curves UI engineer | `rexjaw/ui/extensions/curves_*.py`, `rexjaw/ui/curves/` |
| Solver, constraints, multi-camera (Phases 5 and 8) | Solver engineer | `rexjaw/core/solve/`, `rexjaw/ui/extensions/solve_*.py`, `cpp/modules/solve/` |
| Pivot solver and parameter adjustment (Phases 6 and 7) | Rigging and solve engineer | `rexjaw/core/solve/pivot*.py`, `rexjaw/core/solve/adjust*.py`, `rexjaw/ui/extensions/pivot_*.py`, `rexjaw/ui/extensions/adjust_*.py` |
| 3D viewport, lineup, geometry (Phase 9) | Graphics engineer | `rexjaw/ui/view3d/`, `rexjaw/core/geometry/`, `rexjaw/ui/extensions/view3d_*.py` |
| Export, render, scripting, batch (Phases 10 and 11) | Pipeline TD | `rexjaw/core/export/`, `rexjaw/core/render/`, `rexjaw/cli.py`, `rexjaw/ui/extensions/pipeline_*.py`, `integrations/` |
| Tests of the whole app (Phase 12) | QA | `tests/qa/`, `docs/QA_REPORT.md` |
| Shared core (scene, commands, api, main window, viewport) | Tech lead | everything else |

Shared files are changed only by the tech lead. If you need a change there, keep it minimal and additive, and list it under "Shared-file changes" in your hand-off.

## Extensions

A module in `rexjaw/ui/extensions/` with `install(window)` adds panels (`window.add_dock`), actions (`window.reg.add(id, text, slot, default=shortcut)`), menu entries (`window.track_menu`, `lens_menu`, `solve_menu`, `scene_menu`, `tools_menu`, `import_menu`, `export_menu`, `view_menu`), viewport overlays (`window.viewport.overlays.append(fn(painter, xf, frame))`) and viewport tools (`window.viewport.set_tool(obj)`). Useful signals: `window.playback.frame_changed`, `window.active_camera_changed`, `window.browser.selection_changed`, and `window.session.subscribe(fn)`.

## C++

Each team builds its own module from `cpp/modules/<team>/*.cpp`, compiled to `rexjaw._<team>`. Release the GIL in long loops, and always keep a NumPy fallback so the app still runs if a module fails to build.

## Testing

`.venv\Scripts\python.exe -m pytest -q` must stay green. Each phase adds `tests/test_phase<N>_*.py`, including the phase's gate test from the build plan, using synthetic data with known answers.
