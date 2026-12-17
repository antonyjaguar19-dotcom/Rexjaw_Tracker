# RexJaw Tracker QA plan

Every user-facing control of the app, how to exercise it and what must happen.
Inventory source: `tools/qa_inventory.py` (130 registered actions, 48 further
menu entries, 20 panels, 3 built-in layouts). Results are in `docs/QA_REPORT.md`.

## How the plan is executed

| Layer | Tool | What it proves |
| --- | --- | --- |
| UI sweep (automatic) | `tests/qa/test_ui_sweep.py` (offscreen real `MainWindow`, fixture project with every node kind) | Every action, menu entry, hotkey and panel control runs without an exception or Log-panel error; a change to the project leaves undo steps that undo and redo restore exactly; dialogs are scripted (`QFileDialog`, `QMessageBox`, `QInputDialog`, app dialogs) and their controls are poked too |
| End to end (automatic) | `tools/qa_e2e.py` on the seven shots of `tools/synth/shots.py` | Load, track, lens, solve, orient, lineup, export (+ re-read), render, CLI, compared with independent ground truth |
| Phase gates | `pytest -q`, `tools/solve_gates.py`, `tools/track_gate_report.py`, `tools/lens_gate_report.py`, `tools/bench_phase1.py` | Each team's gate numbers on main |
| Visual (desktop) | `tools/qa_gui_check.py` -> `docs/qa_screens/` | Layouts and panels at 1920x1080 on the real platform |
| Manual | this list, items marked (M) | Mouse gestures that need eyes (drag feel, drawing) |

Common expectations for every control: no traceback, no ERROR line in the Log
panel, nothing modal left open, a project edit is exactly one undo step
(unless stated), Undo restores the previous state bit for bit and Redo the edit.

## 1. File menu

| Control | Exercise | Expected |
| --- | --- | --- |
| File > New Project (Ctrl+N) | with unsaved edits: Cancel, then Discard | Cancel keeps the project; Discard gives an empty project, not dirty |
| File > Open... (Ctrl+O) | open a saved `.rjt`; open malformed files (JSON list, null project, wrong types, binary, `{}`) | project loads with footage; malformed files give "Could not open project", the current project stays |
| File > Open Recent > entry / (none) | open a recent entry; open one whose file was deleted | loads; deleted file reports and is dropped, no crash |
| File > Save (Ctrl+S) / Save As... (Ctrl+Shift+S) | save, edit, save again | `.rjt` + `.rjt.npz` written; title loses `*`; reopened values equal |
| File > Import Footage... | pick a frame of an EXR/JPEG sequence | camera created (if none) with frame range and size from the files |
| File > Import > Lens Metadata (CSV/JSON)... | import a CSV with frame/focal/focus | focal/focus curves on the active camera's lens, one undo step |
| File > Import > Survey... | CSV / OBJ survey | survey positions on the group's points |
| File > Import > Geometry (OBJ, Alembic, FBX)... | import an OBJ | mesh node, units asked, shown in 3D and over the plate |
| File > Export > Scene Export... (Ctrl+E) | dialog: each format, cameras, range, shift, units, scale, plate, overscan, STMap paths, profile, points / groups / meshes / solved only, verify | files written; with verify the report shows channel and projection errors ~0 |
| File > Export > Repeat Last Export (Ctrl+Shift+E) | after an export | same files rewritten without a dialog |
| File > Export > 2D Tracks... (Ctrl+Alt+E) and per-format entries (3DE, Blender, FBX, Flame, Houdini, Maya, Nuke, 2D tracks x2) | each entry | dialog opens on that format |
| File > Export > Lens STMaps (EXR)... | static and animated lens | undistort/redistort STMaps |
| File > Quit (Ctrl+Q) | with unsaved edits: Cancel; clean project | Cancel keeps the window; clean quits |

## 2. Edit, Create, Window menus and main toolbar

| Control | Exercise | Expected |
| --- | --- | --- |
| Edit > Undo (Ctrl+Z) / Redo (Ctrl+Shift+Z) | after any edit | state restored / re-applied; disabled when nothing to undo/redo |
| Edit > Delete Selected (Del) | points, groups, meshes; Del key in the Object Browser | nodes removed, one undo step |
| Edit > Preferences... (Ctrl+,) | units, cache size, autosave, decode processes; OK / Cancel | applied at once (cache limit, autosave timer) / unchanged |
| Create > Camera, Lens, Camera / Object / Mocap Point Group, Point (Ctrl+Shift+P) | each | node added and selected, one undo step |
| Toolbar: Camera, Lens, Object Point Group, Point buttons; camera combo; layout combo | click / pick | same as the Create entries; combo switches the active camera / layout |
| Window > Hotkeys... | filter, edit a key, Import (good / broken file), Export, OK with a clash | key applies; broken file reported; a clash is refused or both keys keep working |
| Window > Save Layout As... / Delete or Reset Layout | save a custom layout, switch, delete | layout listed and restored; built-ins reset |
| Window > Layouts > Tracking / Solving / Lineup | each | docks rearranged as documented (Lineup hides the browser, Solving shows the Log) |
| Window > Panels > (19 entries) | toggle each | panel shown / hidden; checked state follows |

## 3. Playback and viewport

| Control | Exercise | Expected |
| --- | --- | --- |
| Playback > Play / Stop (Space), Play Backwards (Shift+Space), First (Home), Last (End), Next (Right), Previous (Left) | each, also from the bar buttons `|< < << >> > >|` | frame moves inside In/Out; play loops when Loop is on |
| Playback bar: frame box, In, Out, Loop, speed / fps combos, slider | type past the range; set In/Out; edit the project after | frame box shows the frame displayed; In/Out survive edits |
| View > Fit Plate (F), Actual Pixels (1) | each | plate fits / 100 % |
| Viewport: wheel, middle drag, Alt+left, Alt+right, middle double-click, Shift-drag region, hover | each | zoom x1.2 per notch about the cursor; pan exact; fit; region box; pixel read-out in status bar |
| View > Safe-Area Guides | toggle | guides drawn |
| View > Show Undistorted Plate (Shift+F7) / Show Distortion Grid (Ctrl+F7) | with a distorting lens | plate warps with overscan; grid drawn; overlays stay aligned |
| A failing extension tool or overlay | inject one | logged, viewport keeps working |

## 4. Object Browser, Attributes, Footage, Image Controls, Log

| Control | Exercise | Expected |
| --- | --- | --- |
| Object Browser tree | select, multi-select, rename (double-click), context menu, Del | selection shared with all panels; rename one undo step |
| Attributes panel | select each node kind (project, lens, camera, groups, point, mesh); edit every field kind (float, int, bool, enum, vec2/3, string); multi-selection edit | value written, one undo step; multi-selection edits all |
| Footage: path field, Browse..., Colour space, Layer, Display, View, Cache range, Clear cache | load a sequence, switch colour space / view, cache | plate shown; cache bar fills / clears |
| Image Controls: channel, exposure, gamma, enable, slider, Reset all | each | display changes, plate files untouched |
| Log: text, Clear | clear | log emptied |

## 5. Tracking (Phase 3)

| Control | Exercise | Expected |
| --- | --- | --- |
| Track > Track Forwards (T), Backwards (Shift+T), Both Ways (Ctrl+T), Stop (Alt+T) | on selected points | run in the background, one undo step, stop keeps what was tracked |
| Track > Point Tool (Ctrl+Shift+T), Occlusion Mask Tool (M), Manual Keyframe Mode (Shift+K) | toggle | tool / mode switches; mask polygon (click, double-click / Enter, Esc), rectangle drag (M) |
| Track > Toggle Key (K), Toggle Valid (E), End Track Here (Shift+E), Delete Position (Ctrl+D), Interpolate Between Keys | on a tracked point | sample edited on the frame, one undo step |
| Track > Previous / Next Point ([ / ]), Pattern Zoom Window (Ctrl+M) | each | selection steps; zoom window shows the tracking image |
| Point tool in the viewport (M): click, Ctrl+click, drag centre, drag box corners, rotate knob, manual-mode clicks | each | as in HANDOFF_track.md "Point tool" |
| Tracking panel: Track mode, pattern/search sizes, box rotation, pattern change, reference, update below, stop below, prediction, track on, channel, markers, max hidden, fades; Use as defaults; Backwards / Both / Forwards / Stop; follow run, names, trails, boxes on every point, manual mode; masks list, Delete | each | setting stored per point (or defaults), one undo step |
| Points panel: filters (name, set, error >=, frames >= / <=), table cells (weight, mode, lock, hide ticks), sets (Save, Add, Remove, Select, Delete), batch Track buttons, Interpolate keys, Delete frames (keys too), Set weight, Set fades, Move to group, Colour..., Passive on/off | each | filtered rows; edits one undo step each |
| Pattern Zoom panel (M): wheel, double-click | each | zooms / fits |
| Track Frames strip (M): left-drag paint, right/middle drag scrub | each | valid/invalid painted, one undo step |

## 6. Lens (Phase 2)

| Control | Exercise | Expected |
| --- | --- | --- |
| Lens > Lens Editor (F7) panel: lens combo, model combo, focal, focus, per-parameter value / mode / Table..., Reset All, Save to / Load from Library, Export / Import Lens File, Open Library Folder | each | values written (animated = key at frame; dynamic = table), one undo step; files round-trip |
| Lens > Save / Load Lens Library, Export / Import Lens File | each | as the panel buttons |
| Lens Calibration guide (right side of F3): Model; Grid Chart: Find Chart, Place by Hand, Grow to Fill, frame list, Remove Grid, Calculate Lens, also focal; Straight Lines: Draw Lines, Follow the edge, Delete / Clear Lines, Calculate Lens; Show Undistorted Plate | chart and line calibration on the plates of `tools/make_lens_test_plates.py` | distortion solved; < 0.2 px chart residual (gate); a bent line is marked; a grid that fits no lens changes nothing |
| Lens > Draw Straight Lines (Alt+F7) | toggle; draw (M) | line tool on/off; point tool returns after |

## 7. Timeline and graph editor (Phase 4)

| Control | Exercise | Expected |
| --- | --- | --- |
| View > Curves > Graph Editor (Ctrl+G), Frame (Alt+G), Lock (Ctrl+L), Unlock (Ctrl+Shift+L), Isolate (Alt+L), Insert Key (Alt+B), Bake (Ctrl+B), Smooth (Ctrl+Shift+F), Reduce (Alt+R); View > Curves > Timeline | each with channels selected | per HANDOFF_curves.md; filters preview then Apply = one undo step, Cancel = no change |
| Graph editor buttons: Move, Scale, Key, Delete, To frame, Linear / Smooth / Flat / Step / Broken, Average, Offset, Copy, Paste, Paste in place, Lock, Unlock, Isolate, Show all, Frame, Preview, Apply, Cancel; filter / view combos, parameter spins, Follow selection, Selected keys only, channel search, tree | each | key edits are one undo step; locked channels refused |
| Graph view mouse (M): wheel (+Ctrl / Shift), middle / Alt drags, click / Shift-click / box select, drag keys, tangent handles, Ctrl+click insert, ruler scrub, right-click menu | each | per hand-off table |
| Timeline (M): ruler scrub, In/Out drag and Shift-draw, Solve row (drag ends / middle, Ctrl+drag, double-click clear), witness rows (drag offset), point rows (paint valid / invalid, click names) | each | each drag one undo step (In/Out is not an undo step) |

## 8. Solve, constraints, survey, outliers (Phases 5, 8)

| Control | Exercise | Expected |
| --- | --- | --- |
| Solve > Solve (F5), Refine (Shift+F5), Solve current frame (Ctrl+F5), Cancel (Alt+F5) | on a tracked shot | one undo step for the whole solve; report in the panel |
| Solve > Find outliers (F8), Disable outliers (Shift+F8), Add constraint from selection | each | outliers listed / set passive; constraint added |
| Solver panel: camera motion, cameras, groups, Whole shot + range (= timeline solve range), Solve only, Focal, Zoom, Lens centre, Rolling shutter, Stereo, Points, distortion parameter names, robust loss, iterations, zoom smoothness, Solve / Refine / Cancel, Show solved points | each, and each shot of the e2e set | solve within gate numbers; the distortion field accepts the lens model's parameter names |
| Outliers panel: threshold, Find, list click, Disable selected / all | each | as documented |
| Constraints panel: type, Add from selection, table edits (on, value, weight, extra), Remove | each | one undo step each |
| Survey panel: group, unit/kind, Import CSV / OBJ, table | each | positions and weights stored |

## 9. Pivot editor and parameter adjustment (Phases 6, 7)

| Control | Exercise | Expected |
| --- | --- | --- |
| Solve > Pivot editor (F6), Solve selected group (Ctrl+F6) | object group selected | per HANDOFF_rig.md |
| Pivot editor: group combo, channel ticks tx..rz, position / rotation spins, Fill from selection, Position at pick 1, Aim axis 1 -> 2, Axis = normal of plane, Set pivot, Change pivot keeping motion, Default, Revert, Cancel, Solve this group | each | motion kept to 1e-6 when changing pivot; one undo step |
| Solve > Parameter adjustment... (Shift+F6) window: parameter table, ranges / steps, mode brute / adaptive / straight, refine, Run, Cancel, results, Apply best | brute-force focal x distortion | gate: focal within 0.2 mm, distortion within 5 % |

## 10. 3D views, lineup, geometry, orientation (Phase 9)

| Control | Exercise | Expected |
| --- | --- | --- |
| View > Views: Toggle 2D/3D (2), Next split (3), Maximise (4), Through camera (5), Frame selection (O), Frame all (Shift+O); Split and display > Split (4 entries), This view shows (6 entries), Show (7 toggles), Trail range (4) | each | panes switch; primary viewport handed over / parked |
| View > Geometry over plate: Next overlay mode (Shift+W), Next compare mode (Ctrl+Shift+V), Flicker (Alt+F), Project plate (Alt+P), reference frame, wipe left / right | each | overlay modes cycle; compare modes work |
| 3D pane mouse (M): Alt+left orbit, middle pan, wheel / Alt+right dolly, click select (Shift add), right-click menu | each | per HANDOFF_view3d.md |
| Scene > Set origin, Set axis (6), Ground plane, Set scale from distance..., Transform scene..., Scene manipulator (W) | with solved points selected | reprojection unchanged (< 1e-6 px); one undo step |
| Scene > Geometry > Plane / Cube / Cylinder / Sphere, Mesh from selected points, Snap points (closest / ray) | each | mesh added in front of the camera; snaps write point positions |
| Scene > Lineup > Lineup mode (Alt+M), Align (with / without scale), Remove last point, Clear | lineup a cube on a box | < 1 px across the shot (gate) |
| Geometry panel: list, Add (menu), Remove, per-mesh fields | each | one undo step each |

## 11. Pipeline: export, render, scripting, batch (Phases 10, 11)

| Control | Exercise | Expected |
| --- | --- | --- |
| Render > Undistorted Plate... (Ctrl+R), Playblast... (Ctrl+Shift+R), Redistort CG..., STMaps..., Wireframe and Cones... dialog: kind, camera, output, input, frames, current frame, filter, overscan, half, STMap undistort / redistort, wireframe, cones, points, cone size, burn-in, shot, movie; Render / Cancel | each kind | frames written; UD plate matches a truth undistortion; STMaps match the lens |
| Tools > Script Editor (F9) panel: editor, Run, Open..., Save..., Clear Output; Run Script File... (Shift+F9) | run a script using `session` | output shown; edits undoable |
| Tools > Custom Tools > entries, Open tools folder | drop a .py in the tools folder | listed and runnable |
| CLI `python -m rexjaw.cli formats / demo / info / solve / render-ud / render KIND / stmap / export --verify / run` | on a saved e2e project; bad args; missing project | exit codes 0 / 2 / 4 as documented; outputs equal the dialog's |

## 12. End-to-end shots (`tools/synth/shots.py`, truth in `truth.json`)

| Shot | Setup | Pass criteria |
| --- | --- | --- |
| nodal_pan | nodal mode, solve focal (start 20 % off) | rotation < 0.05 deg, focal < 0.5 %, < 0.3 px |
| handheld_blur | free move, solve focal, 180 deg shutter blur | position < 1 % of travel after similarity alignment, rotation < 0.1 deg, focal < 0.5 % |
| zoom | animated focal | per-frame focal < 1 % mean |
| distortion | classic model, solve distortion through the Solver panel | lens mapping vs truth < 0.5 px over the frame |
| rolling_shutter | rolling shutter on, solve readout | readout within 5 %, camera as handheld |
| moving_object | object group on the box | relative object rotation < 0.5 deg |
| two_camera | witness offset -2 | both cameras as handheld |
| every shot | orient (ground, origin, axis, scale), lineup a cube, export all formats, re-read, UD + STMap render, CLI batch | ground points at y=0 within 0.5 cm, cube corners < 1 px, exports verify ~0, CLI exit codes as documented |
