# Hand-off: pipeline (Phases 10 and 11)

Export, re-read verification, plate renders, scripting and batch mode. No
hand-off existed for this area; this one is written from the code
(`rexjaw/core/export/`, `rexjaw/core/render/`, `rexjaw/cli.py`,
`rexjaw/ui/extensions/pipeline_*.py`, `integrations/`), the tests
(`tests/test_phase10_*`, `tests/test_phase11_*`) and `docs/QA_REPORT.md`
sections 4-7. Fix round 1 changes are marked **(fix1)**.

## Code map

| Where | What |
| --- | --- |
| `rexjaw/core/export/__init__.py` | `ExportOptions`, format registry (`register_format`, `get_format`, `formats`), `export_scene(project, fmt, path, options)` |
| `rexjaw/core/export/scene_eval.py` | `build_snapshot(project, options)`: one evaluated `Snapshot` (cameras with per-frame channels, focal, film back, plate size; groups with baked matrices; points; meshes) that every writer reads. `project_world()` is the reference projection used by verify. |
| `rexjaw/core/export/transforms.py` | units, Euler helpers, Y-up / Z-up, compose / decompose (on top of `rexjaw.core.solve.transforms`) |
| `maya.py nuke.py blender.py houdini.py fbx.py flame.py tde.py tracks2d.py` | one writer per format |
| `rexjaw/core/export/readback.py` | readers for maya / nuke / fbx / blender and `verify()` |
| `rexjaw/core/tde/` | 3DEqualizer round trip: `tde4_export_scene.py` (runs inside 3DE), `scene_import.py` (opens its JSON), `compare.py` (import checks against 3DE's own backprojections, solve vs 3DE solve). UI: `rexjaw/ui/extensions/tde_scene.py`. Tests: `tests/test_tde_scene.py` with the stand-in `tests/tde_fake.py`. User guide: `docs/3DE_COMPARE.md` |
| `rexjaw/core/export/demo.py` | `solved_shot()`: a solved synthetic shot with an EXR plate (tests, `cli demo`) |
| `rexjaw/core/render/` | `make_job(kind, project, RenderSettings)`: ud, redistort, stmap, overlay, playblast |
| `rexjaw/cli.py` | batch mode (no Qt import) |
| `rexjaw/ui/extensions/pipeline_export.py` | Export dialog and File > Export menu |
| `rexjaw/ui/extensions/pipeline_render.py` | Render dialog and Render menu |
| `rexjaw/ui/extensions/pipeline_script.py` | Script Editor dock, Run Script File |
| `rexjaw/ui/extensions/pipeline_tools.py` | Tools > Custom Tools (user tools folder) |
| `integrations/checks/` | scripts run inside mayapy / nuke -t / blender -b by `tests/test_phase10_dcc.py` (skipped when the host is not installed) |
| `tools/gen_api_docs.py` | generates `docs/api/*.md`; `--check` is a test (`test_api_docs_are_current`). Re-run it after changing a public docstring or a CLI option. |

## Export formats

All writers read the same `Snapshot`, so every format writes the same numbers. Output is byte-deterministic.

| Name | File | Contents |
| --- | --- | --- |
| `maya` | `.ma` | camera transform + shape (focal, `cap` film back in inches, horizontal film fit, film offsets), image plane with the plate (coverage = plate size, frame offset for witness cameras), locators per point, object groups as keyed transforms, meshes; `defaultResolution` = the primary camera's plate |
| `nuke` | `.nk` | Root (format of the primary camera), per camera: Read (own format), lens-distortion node mapped through a JSON `ld_profile`, STMap undistort / redistort route, Camera2, Axis2 per point (label = point name), Scene, ScanlineRender (bg = the camera's undistorted plate) |
| `blender` | `.py` | script that builds the scene in Blender (Z-up) |
| `houdini` | `.py` | script that builds the scene in Houdini |
| `fbx` | `.fbx` | FBX 7.4 ASCII; camera with PostRotation (0, -90, 0) so FBX's +X view becomes our -Z; keys are 32-bit floats (format limit); AspectWidth / AspectHeight per camera |
| `flame` | ASCII channels + FBX | |
| `3de` | `.rjx.json` + import script | open JSON plus a script using 3DE's public Python API |
| `tracks` | one text file per point | 2D tracks, bottom-left origin |
| `tracks3de` | one text file | 3DE matchmove 2D track layout |

No Alembic writer (no SDK; convert from FBX or a host scene).

`ExportOptions`: cameras, frame range, frame shift, units (default: the format's), scale, plate path (default the
footage) and overscan, resolution override, solved points only, points / object groups / meshes, Nuke STMap
paths and lens-node profile, shot name.

Conventions: shot frames throughout (witness keys are written at shot frame = camera frame + frame offset);
plate pixels top-left origin except the 2D track formats (bottom-left, as their hosts expect).

## Re-read verification (`readback.verify(project, fmt, path, options)`)

Reads a maya / nuke / fbx / blender file the way the host would and compares it with the scene. Returns
`channel_error` (max of the translation differences in scene units and the camera rotation difference in
degrees), `focal_error` (mm), `projection_error_px` (max over points and frames), `frames`, `points`.
Pass limits (dialog and CLI): channels 1e-4 (1e-3 for FBX), projection 0.5 px.

**(fix1)** changes:
* Rotations are compared as matrices (angle between the file's and the scene's camera rotation). Equivalent Euler
  triples, e.g. ZXY (rx, ry, rz) and (180 - rx, ry + 180, rz + 180), used to report 180 deg (M6).
* Each camera is projected at its own plate size: Nuke uses the format reaching that camera's ScanlineRender
  background (its Read), Maya the coverage of the camera's image plane. When the file records no per-camera size
  (Maya without a plate: one `defaultResolution` for the scene), the projection is scaled to the camera's plate
  width about the image centre (horizontal film fit), which is how the host maps the same view (M7).
* Only points that show on the plate (inside the plate plus a half-plate margin, in front of the camera) are
  compared. A point beside the camera plane projects to 1e4-1e5 px, where the 32-bit FBX keys alone moved it by
  0.5 px; on-plate the FBX error is ~1e-3 px (m3).

## Renders (`rexjaw.core.render.jobs.make_job(kind, project, RenderSettings)`)

| Kind | Output |
| --- | --- |
| `ud` | undistorted plate, automatic overscan box (EXR attributes `rexjaw/overscan_box`, `rexjaw/plate_size`, `rexjaw/lens_model`) |
| `redistort` | CG rendered at the overscan size, distorted back to the plate |
| `stmap` | undistort / redistort STMap EXR pairs (one pair for a static lens) |
| `overlay` | wireframes, cones, points over the plate |
| `playblast` | plate + overlays + burn-in (shot, frame, focal, solve error), optional .mov |

Filters bilinear / nearest / bicubic / lanczos; half or float EXR; 8-bit JPEG / PNG through the display transform.

## UI

| Menu entry | Hotkey | Notes |
| --- | --- | --- |
| File > Export > Scene Export... | Ctrl+E | dialog: target, file, cameras, frame range / shift, units, scale, plate + overscan, Nuke STMaps and lens profile, include points / groups / meshes / solved only, "Re-read and verify after export" |
| File > Export > Repeat Last Export | Ctrl+Shift+E | same format, file and options |
| File > Export > 2D Tracks... | Ctrl+Alt+E | |
| File > Export > one entry per format | | |
| Render > Undistorted Plate... | Ctrl+R | render dialog: kind, camera, frames, output (####), CG input, filter, overscan, half float, STMaps, draw options, cone size, burn-in, shot name, .mov |
| Render > Playblast... | Ctrl+Shift+R | |
| Render > Redistort CG..., STMaps..., Wireframe and Cones... | | |
| Tools > Script Editor | F9 | dock; `session, window, project, api, export, render, np` in scope; Run / Open / Save / Clear Output |
| Tools > Run Script File... | Shift+F9 | |
| Tools > Custom Tools | | every .py in the user tools folder, plus "Open <folder>" |

Dialog settings are remembered per kind.

## Batch mode (`python -m rexjaw.cli`)

No Qt import. Commands:

| Command | Options |
| --- | --- |
| `formats` | list export formats |
| `demo OUT.rjt` | `--frames`, `--size WxH`, `--lens-model`, `--distortion PARAM=VALUE` |
| `info PROJECT` | `--json` |
| `solve PROJECT` | `--out`, `--mode free/nodal/fixed_position/nodal_offset`, `--solve-focal`, `--refine`, `--frames FIRST-LAST`, `--max-error PX` (exit 5 above it); **(fix1, m1)** `--animated-focal`, `--zoom-smoothness W`, `--rolling-shutter`, `--lens-center`, `--stereo`, `--distortion "NAME, NAME"` (repeatable; names separated by commas because they contain spaces), `--loss huber/cauchy/none`, `--max-iterations N`, `--no-points` |
| `render-ud PROJECT --out PAT` | `--camera`, `--frames`, `--filter`, `--no-overscan`, `--float` |
| `render KIND PROJECT --out PAT` | kinds redistort / overlay / playblast / ud; plus `--input`, `--movie`, `--shot` |
| `stmap PROJECT --out FOLDER` | `--base`, `--no-undistort`, `--no-redistort`, `--no-overscan` |
| `export PROJECT --format F --out PATH` | `--camera` (repeatable), `--frames`, `--shift`, `--units`, `--scale`, `--plate`, `--resolution WxH`, `--stmap`, `--ld-profile`, `--solved-only`, `--no-meshes`, `--verify` (maya / nuke / fbx / blender) |
| `run SCRIPT [PROJECT]` | `--save [PATH]`, script arguments after `--` |

Exit codes: 0 ok, 1 failure, 2 bad arguments, 3 feature unavailable, 4 project cannot be opened, 5 verification
failed (or `--max-error` exceeded), 130 cancelled.

## Tests

`tests/test_phase10_export.py`, `test_phase10_render.py`, `test_phase10_dcc.py` (host checks, skipped without
hosts), `test_phase11_gate.py`, `test_phase11_ui.py`; fix round 1: `tests/test_fix1.py` (M6, M7, m1, m3).

## Known limits

* Exports to Maya 2022, Blender 4.2 and Nuke 15.0 are opened in the real application by `tests/test_phase10_dcc.py`
  (`REXJAW_DCC_TESTS=1`). Houdini, Flame, FBX, USD, Alembic and After Effects files are not: the readers in
  `readback.py` cover only what our writers produce.
* FBX keys are 32-bit floats (the format); unoriented scenes far from the origin lose precision off the plate.

## Point weights, post filters and locked frames

- **Point weights** are per point per camera: `Point.weighting[camera_id]` (core/track/weights.py, `WeightSettings`). Static weight 0..100 (default 1; a camera without settings uses `Point.weight`, so old projects solve as before). Animated weighting stacks: base (keyed curve `wkey:<camera>` when "curve" is on, it replaces the static weight) x timeline blending (fade in/out per tracked run) x position blending (border % of the plate) x automatic (track quality ramp from `min_quality`). The solver weight per observation comes from `weights.frame_weights` in `solve/build.py`; frames weighted 0 are dropped. The tracking settings' fade lengths now switch timeline blending on (`track.data.weight_cmds`); `weight:<camera>` curves are no longer baked: the Curve Editor shows the resulting weight under that name (read-only) and the keys under `wkey:`.
- **Post filters** (core/solve/postfilter.py): `Camera.postfilter` / `PointGroup.postfilter` = `{channel: {"type": off|smooth|fourier|median, "value": 0..100}}`, cameras tx..rz + focal, objects tx..rz. `solve()` appends the filter commands to the result (`api._postfilter`), keeping the unfiltered solve as `raw:<channel>` curves, and reports raw vs filtered deviation in `report.extra["postfilter"]` (shown in the Calc report). Changing a filter re-filters from the raw curve (`apply_cmds`); `hand_edited()` finds channels edited after filtering, and the UI asks (re-filter from raw / filter current keys).
- **Locked frames** (core/curves/frame_locks.py): `Node.locked_frames = {channel: [[a, b], ...]}` on cameras (tx..rz, focal) and object groups. `build.py` clears the free mask on locked cells (`b.lock_CH`, `b.lock_OCH`), `pipeline._restore_locked` puts the project values back, `pipeline._lock_join_terms` adds soft pulls on the 3 free frames on each side (locked path carried on with its edge slope) so the path joins without a pop, and `api._merge_curve` writes the old values on locked frames. Post filters skip locked channels and keep locked frames. Locked keys can still be moved by hand.
- **UI**: Attribute Editor sections from `ui/extensions/solve_weights_ui.py` (`AttributeEditor.section_hooks`): "Weight" on points, "Postfilter" (type, strength, lock per channel, Set all, Re-filter, Filter and Lock, Unlock frames) on cameras / object groups. Point Browser Weight column = weight on the active camera (double-click edits; blue = animated). Track markers fade where the frame weight is below 1. Curve Editor: Ctrl+L / Ctrl+Shift+L lock or unlock the frames of the selected keys (whole channels when no keys are selected); locked ranges are drawn hatched.
