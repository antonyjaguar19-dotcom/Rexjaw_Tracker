# RexJaw Tracker QA report (Phase 12)

Branch `team/qa`, `main` merged at `72d7872` (all 12 phases). Machine: Windows 11,
24 logical CPUs, Python 3.11 venv of the main repo, C++ core rebuilt with
`tools/build_core.py` (`_core`, `_lens`, `_solve`, `_track` all built).
Plan: `docs/QA_PLAN.md`. Raw results: `build/qa/` (gitignored; regenerate with the
commands below).

## Verdict

**NOT APPROVED.** Every phase gate passes and most of the application works
end to end with numbers close to ground truth, but the UI sweep found a hard
freeze (B1: changing footage while frames load deadlocks the app), and the
end-to-end runs found
defects that give wrong cameras without warning (object solve, zoom solve,
witness solve, distortion names in the Solver panel), export verification
that fails on correct files (so `--verify` batch jobs exit 5), and unreadable
overlay text in the 2D viewport on the real GPU. See the defect list.

Counts: **1 blocker, 12 majors, 15 minors** (28 defects).

## How to reproduce everything

```bat
.venv\Scripts\python.exe tools\build_core.py
.venv\Scripts\python.exe -m pytest -q                                  :: full suite incl. tests/qa
.venv\Scripts\python.exe -m tools.synth.shots --out build\qa\shots     :: 7 synthetic shots + truth.json (~10 min CPU)
.venv\Scripts\python.exe tools\qa_e2e.py nodal_pan handheld_blur zoom zoom+focal distortion rolling_shutter moving_object two_camera two_camera+meta
.venv\Scripts\python.exe tools\qa_gui_check.py build\qa\e2e\rolling_shutter\shot.rjt   :: desktop screenshots
.venv\Scripts\python.exe tools\qa_repro_phase7_order.py                :: Phase 7 flake
.venv\Scripts\python.exe tools\qa_inventory.py                         :: control inventory
```

## 1. Test suite and phase gates (main merged into team/qa)

| Check | Result |
| --- | --- |
| `pytest -q` on main merged, before adding QA tests | **241 passed, 5 skipped** (194 s). The 5 skips are `tests/test_phase10_dcc.py` (needs `REXJAW_DCC_TESTS=1` and Maya / Blender / Nuke) |
| `pytest -q` with `tests/qa` (QA tests run last, in their own config folder) | **403 passed, 5 skipped, 19 xfailed** (399 s); the 19 xfails are the known-defect checks (16 sweep, 3 regression reproductions) |
| `tools/lens_gate_report.py` | Gate 1 round trip max **2.4e-10 px** (all models, numpy and native); Gate 2 chart **0.069 px RMS**, 0.220 px max, focal **20.0008 mm** (truth 20), lens vs truth 0.140 px max; Gate 3 STMap max **0.0003 px**. PASS |
| `tools/track_gate_report.py` | similarity max **0.0503 px**, rms 0.0181; affine boxes at 30 deg max 0.0442 px; translation only max 0.340 px; gate 2: 40 points x 200 frames max **0.0634 px**, 0.42 ms per point-frame. PASS |
| `tools/solve_gates.py` | free move **0.235 px**, focal 40.016 mm (0.04 %); nodal 0.229 px, focal 30.000; zoom 0.241 px, focal mean 0.022 % / max 0.191 %; rolling shutter 0.236 px, readout **0.6045** (truth 0.6); hinge max **0.035 deg** (noise 0.1); 3 cameras Main 0.242 / W1 0.242 / W2 0.239 px; mocap mean 0.031 cm, max 0.088 cm. PASS |
| Phase 7 gate (`test_gate_brute_force_focal_and_distortion`) | passes in the suite and 4/4 times under 10-process render load, but **fails for 2 of 7 trial completion orders** (see 5). FLAKY |
| `tools/check_viewport_gl.py` (desktop GPU) | GPU vs CPU colour worst **0.56/255**. PASS |
| `tools/view3d_check.py` (desktop GPU) | all pane types draw; through-camera cube, plate overlay, difference compare (0.004, black), projection. PASS |
| `tools/bench_phase1.py` (4K 300-frame playback, existing 4096x2160 half EXRs) | **GATE (cached playback) PASS**: 299/299 frames shown, 0 dropped, 12.51 s for 12.46 s real time. Streaming from disk: decode 1.6 frames/s (proxy 1/2, all cores), 298 of 299 dropped (the tool reports it as FAIL; it is not the gate). Run while the UI sweep was finishing |

## 2. UI sweep (`tests/qa/test_ui_sweep.py`, offscreen real MainWindow)

Fixture: a project with every node kind (2 cameras incl. a witness with frame
offset, lens, camera / object / mocap groups, 7 tracked points, curves, a
distance constraint, a cube), EXR + JPEG footage with a missing frame. Every
check reopens the fixture. Dialogs are scripted (file, message, input, colour
dialogs, `QDialog.exec`, `QMenu.exec`) and the controls of every dialog or
window that opens are poked too. Each interaction must raise no exception (Qt
slot, log record with a traceback, Qt critical) and, when it edits the
project, leave undo steps that restore it exactly and a redo that restores the
edit. Errors the app *reports* to the user (an ERROR log line plus a message,
e.g. "distance constraint: select two points") count as warnings.

Run: `pytest tests/qa/test_ui_sweep.py` - 177 tests, 2 min 47 s, **1,670
interactions checked: 1,570 pass, 79 warn, 21 fail, 9 skip** (report
`build/qa/test_ui_sweep.json`).

| Area | Checks | Result |
| --- | --- | --- |
| Registered actions (130, each with the windows it opens swept) | 129 | 122 pass, 6 warn (open-file dialogs not scripted), **1 fail: File > Import Footage hangs the app (B1)** |
| Menu entries that are not actions (48: panels, layouts, split / show toggles, recent, custom tools) | 100 | 93 pass, 7 skip (disabled entries) |
| Dock panels (20; all controls, 2 passes; mouse gestures on the painted Timeline, Pattern Zoom, Track Frames) | 654 | 628 pass, 19 warn, **7 fail**: Footage Browse... (B1); Solver Solve / Refine with text in "Solve only" (m10); Tracking "Track" combo and Points "Save" set undo residue (m14) |
| Dialog / window controls (Export, Render, Preferences, Hotkeys, Adjustment, Transform, Lens files, ...) and the window size check | 640 | 589 pass, 49 warn (unscripted file pickers, reported errors), **2 fail**: Hotkeys > Import of a broken file raises (m12); minimum window size (m6) |
| Attribute editor, every node kind + multi-selection edit | 108 | 105 pass, 3 fail (harness: widgets of the previous selection poked, see below) |
| Hotkeys: no conflicts in `Hotkeys.conflicts`, every hotkey reaches its action | 73 | conflicts: none; **5 hotkeys never fire (M12)**: Alt+L, Alt+R, Alt+T, Alt+F, Alt+P are ambiguous with the menu mnemonics &Lens, &Render, &Track, &File, &Playback |
| Hotkeys while typing in text / number fields | 2 fields | pass (letters, digits, Space, arrows stay in the field; F-keys act, by design) |
| Toolbar, playback bar, layouts (3) | 30 | pass |
| File: new / open / save / save as / recent, malformed projects (6 kinds), missing recent file, quit (cancel, clean) | 13 | pass except **3 malformed files raise AttributeError instead of "Could not open project" (m11)** |
| Preferences apply (units, cache, autosave) | 1 | pass |
| Hotkey editor: filter, edit, export, import broken file, OK with a clash | 3 | edit/export pass; **import of a broken file raises, a clash is accepted and both keys go dead (m12)** |
| Frame box with an out-of-range frame | 1 | **fail (m13)**: shows 999999 while frame 1013 is displayed |
| Window fits 1920x1080 in every layout | 1 | **fail (m6)**: minimum size 2105x783 (offscreen font metrics; on the desktop the window opens at 1920x1080 with clipped panels) |
| Viewport navigation (wheel, pans, Alt drags, region box, fit, 1:1, pixel read-out), failing tool / overlay contained, browser rename / context menu / Del key | 3 | pass alone; inside the full module the viewport and the browser stop receiving input after earlier checks (harness state, not reproduced by hand: wheel zoom x1.2 and Del in a fresh window work) |

Known-defect checks are marked `xfail` in `tests/qa/conftest.py`
(`KNOWN_DEFECTS`) so `pytest -q` stays usable; remove an entry when its defect
is fixed. `tests/qa/test_regressions.py` holds strict-xfail reproductions of B1,
M1 and M6 (they turn into failures when fixed, as a reminder to drop the mark).

Harness limits: the 3 attribute-editor failures come from the sweep editing
fields that belong to the previously selected node kind while the editor
rebuilds; a hand check (type in a name field, select another point) did not
rename anything, so they are not counted as product defects. Viewport mouse
drags in the sweep are synthetic events; graph-editor drags and mask drawing
were not checked by eye.

## 3. End-to-end synthetic shots (`tools/qa_e2e.py`)

Each shot is rendered by `tools/synth` (NumPy ray casting, independent of the
app) at 960x540 (witness 720x404), 48 frames, EXR (witness JPEG), with
`truth.json`. The runner drives the real MainWindow offscreen through the UI
code paths: Footage panel load, Attribute values (filmback, start focal **20 %
low**, frame offset, rolling shutter, lens model), track controller
`place()` on 36 markers (click noise 0.25 px, pattern 41 / search 101 px) and
**Track Both Ways**, Solver panel settings + Solve, Scene menu orientation
tools (ground from all well-solved ground points, origin, X axis, scale from
the true distance), lineup controller (cube on box A, 15 clicks at 3 frames,
align with scale), Export dialog for all 9 formats with verify, Render dialog
UD plate and STMaps, then `python -m rexjaw.cli` on the saved project.
Camera numbers are after a robust similarity alignment of the solved static
points to truth (rotation-only for the nodal shot).

### Tracking accuracy against truth (px, all tracked samples)

| Shot | points | median | p95 | max | truth frames missed | frames tracked while hidden |
| --- | --- | --- | --- | --- | --- | --- |
| nodal_pan | 36 | 0.281 | 0.556 | 0.765 | 184 / 1648 | 0 |
| handheld_blur (motion blur) | 36 | 0.296 | 0.686 | 2.57 | 67 / 1722 | 4 |
| zoom (30 -> 60 mm) | 29 | 0.263 | 0.720 | **112.0** | 84 / 1246 | **47** |
| distortion | 36 | 0.286 | 0.633 | 11.5 | 210 / 1728 | 0 |
| rolling_shutter | 36 | 0.335 | 0.670 | 4.72 | 228 / 1631 | 0 |
| moving_object | 42 | 0.293 | 0.710 | 38.1 | 239 / 1912 | 11 |
| two_camera main / witness | 36 / 16 | 0.312 / 0.247 | 0.703 / 0.660 | 8.39 / 1.07 | 261 / 141 | 0 |

Throughput 300-590 point-frames/s at 960x540. One point per shot at most
drifts (median > 1 px only once per shot); the zoom drift is defect M9.

### Solve against truth

| Shot | Solver panel setup | avg / worst px | camera position | rotation | focal | other |
| --- | --- | --- | --- | --- | --- | --- |
| nodal_pan | Nodal, Focal | 0.055 / 0.311 | (fixed) | mean 0.0024, max **0.0072 deg** | 35.008 (**0.023 %**) | PASS |
| handheld_blur | Free, Focal | 0.106 / 1.99 | mean 4.26 cm (1.4 % of 3 m travel) | mean 0.083, max 0.122 deg | 31.908 (0.29 %) | PASS |
| zoom | Free, "Animated focal (zoom)" ticked | **2.31 / 14.4** | wrong (10 m) | wrong | focal not solved at all | FAIL, M2 |
| zoom+focal | Free, Focal + Animated focal | 0.579 / 5.01 | wrong | wrong (160 deg) | solved 50.7 -> 108.7 mm (truth 30 -> 60) | FAIL, M3 |
| distortion | Free, Focal, classic model, "Distortion, Quartic Distortion" | 0.091 / 4.57 | mean **0.60 cm** | mean 0.033, max 0.053 deg | 24.009 (0.038 %) | lens map vs truth **max 0.189 px** (uncorrected 28.5 px); Quartic not solved: M1 |
| rolling_shutter | Free, Focal, Rolling shutter | 0.110 / 1.46 | mean 7.05 cm (4.4 % of travel) | mean 0.26 deg | 28.046 (0.17 %) | readout **0.6285** (truth 0.6, +4.8 %). PASS |
| moving_object | Free, Focal (object group on the box) | **163.8 / 1000** | camera mean 4.21 cm | 0.23 deg | 34.857 (0.41 %) | object: every object point 1000 px, object static (rotation error up to 70 deg). FAIL, M5 |
| two_camera | Free, Focal (witness start 20 % low) | 0.093 / 2.80 | main 7.63 cm | main 0.16 deg | main 0.52 % | **witness not solved** ("Camera 2: no frame could be solved"). FAIL, M4 |
| two_camera+meta | as above, witness start 8 % low | 0.087 / 2.77 | main 3.24 cm, witness 2.03 cm | 0.054 / 0.180 deg | main 0.27 %, witness **0.021 %** | witness offset -2 handled. PASS |

### Orient, lineup, export, render, CLI

| Step | Result |
| --- | --- |
| Orientation tools (ground, origin, X axis, scale) | every shot: chosen point exactly at the origin, axis point off-axis 0.0000 cm and on +X, axis length = the true distance to 1e-3 cm; ground points mean abs y 0.18 cm (handheld) to 1.96 cm (two_camera+meta); up axis vs truth 0.08-0.95 deg. Structure at true scale vs truth (rigid fit) median 2.0-2.5 cm (handheld, distortion, moving), 11 cm (two_camera), 23 cm (rolling shutter, from the 4 % scale error of the solve). PASS |
| Lineup of a cube on box A (15 clicks, align with scale) | corner reprojection over all 48 frames: max 0.51 px (handheld), 0.31 (distortion), 2.16 (rolling shutter, RS not in the lineup model), 0.46 (moving), 0.56 / 0.48 (two_camera); scale 1.38-1.43 (truth 1.40 x solve scale ~1). PASS (wrong only where the solve is wrong: zoom) |
| Export dialog, 9 formats (maya, nuke, blender, fbx, 3de JSON + script, houdini, flame ASCII + FBX, 2D tracks per point, 2D tracks matchmove layout) | all written on every shot. Re-read: Maya / Nuke / Blender projection ~1e-8 px, FBX <= 0.03 px on single-camera shots; false failures M6, M7, m3 |
| Independent re-read (own parsers) | Maya focal attribute and `tx` key at mid frame equal the project to 1e-9; matchmove 2D tracks equal the project with a bottom-left origin to 5e-10 px; 3DE JSON has cameras/groups/units |
| Render dialog: UD plate, STMaps | files written; UD plate vs an independent truth undistortion of the same plate: identical (0.0) on undistorted shots; distortion shot 1020x574 overscan box (-30,-17,990,557), mean abs diff **0.00088** (plate mean 0.30), p99 0.0078. PASS |
| CLI (`formats`, `info --json`, `solve --out`, `export --verify` x4, `render-ud`, `render overlay`, `stmap`, `run SCRIPT`, bad format -> 2, missing project -> 4) | all exit codes as documented on nodal, handheld, distortion, rolling shutter, moving object; `export --verify` exits 5 on zoom and two_camera (M6, M7); the dialog and CLI Maya files are identical apart from the file name and root node name |

## 4. Visual check on the desktop (`tools/qa_gui_check.py`, `docs/qa_screens/`)

Real `windows` platform, 2560x1440 screen, window 1920x1080, project
`build/qa/e2e/rolling_shutter/shot.rjt` with 3 points selected.
`layout_tracking.png`, `layout_solving.png`, `layout_lineup.png`, 20
`panel_*.png`, `notes.json` (tab bars with text widths).

* Viewport overlay text is garbled on the GPU (M8): the frame/zoom read-out
  ("frame 1024  118%") and every point label render as broken glyphs; markers,
  boxes, trails and the lined-up cube draw correctly.
* Right-side tab labels truncated (m5): Tracking 7 tabs in 340 px ("A...",
  "F...", "Ima...", "Lens...", "L...", "T...", "Pa..."), Solving 8 tabs
  ("A...", "L...", "L...", "P...", "C...", "S...", "S..." + scroll arrows),
  Lineup 5 tabs. The Solver tab is unreadable in the Solving layout.
* Narrow left panel (m6): the Points panel at 280 px clips the Frames column,
  the batch buttons ("Move", the "to" spin box) and needs a horizontal scroll
  bar; the Solver panel at 340 px clips the Cancel button.
* "A tab strip that appears twice": not reproduced at 1920x1080. Two extra
  tab bars exist off-screen at negative coordinates (hidden dock areas,
  `notes.json`), harmless.
* With `--hidden` (Qt.WA_DontShowOnScreen) `QOpenGLWidget.grab()` drops all
  QPainter overlays, so those shots show no markers; the default run shows the
  window for ~20 s and captures the screen.

## 5. Phase 7 intermittent failure (investigation)

`tests/test_phase7_adjust.py::test_gate_brute_force_focal_and_distortion`
depends on the **order in which the process pool returns trials**, which
depends on CPU load, not on test order.

* `rexjaw/core/adjust/search.py`: trials are appended to `result.trials` in
  completion order (`_record` in `run_jobs`, `wait(FIRST_COMPLETED)`).
* `_polish` calls `local_quadratic(trials, ...)`, which picks the 12 trials
  nearest the best with `np.argsort(dist)[:12]` on a Chebyshev grid distance.
  On the 21 x 9 grid there are 8 trials at distance 1 and 16 at distance 2,
  so the cut falls inside a group of ties, and the default (unstable)
  argsort keeps whichever tied trials come first in completion order. The
  quadratic fit, hence the polish steps and the stall test, change with it.
* `tools/qa_repro_phase7_order.py` replays the gate with the trials in index
  order and 6 shuffled orders: index order PASS (focal 34.9486, 242 trials);
  **shuffle0 FAIL (34.6884 mm, distortion 0.04126, 217 trials)**, **shuffle2
  FAIL (34.5741 mm, 0.04154, 216 trials)**, the other 4 PASS. The gate needs
  focal within 0.2 mm of 35.
* The real test passed 4/4 runs under a 10-process render load: the bad
  orders are possible but not frequent.
* Fix suggestion (rig team): sort the trials by `index` before the fit and
  use `np.argsort(dist, kind="stable")`, or take every trial tied at the
  cut-off distance. Same issue makes Parameter Adjustment results differ run
  to run in production (M11).

## 6. Pipeline features (Phases 10-11, no hand-off was written)

Worked out from `rexjaw/core/export/`, `rexjaw/core/render/`, `rexjaw/cli.py`,
`rexjaw/ui/extensions/pipeline_*.py`, `integrations/`, `tests/test_phase10_*`,
`tests/test_phase11_*`, `docs/api/`:

* **Scene export** (`rexjaw.core.export.export_scene(project, fmt, path, ExportOptions)`), all formats from one
  `Snapshot`, byte-deterministic: `maya` (.ma: camera, focal, filmback, image plane, locators, object groups,
  meshes), `nuke` (.nk: Camera, Read, lens-distortion node via a JSON `ld_profile`, STMap undistort/redistort
  route, Axis per point), `blender` (.py script), `houdini` (.py script), `fbx` (FBX 7.4 ASCII, 32-bit keys,
  camera PostRotation), `flame` (ASCII channels + FBX), `3de` (open `.rjx.json` + an import script using 3DE's
  public API), `tracks` (one text file per point, bottom-left origin), `tracks3de` (single matchmove text file).
  No Alembic writer (documented: convert from FBX/host). Options: cameras, frame range, frame shift, units,
  scale, plate path + overscan, resolution, solved-only, points/groups/meshes, STMap paths, shot name.
* **Re-read verification** (`rexjaw.core.export.readback.verify`): reads maya / nuke / fbx / blender back and
  reports channel, focal and projection errors (dialog "Re-read and verify", CLI `--verify`, exit 5 over 1e-4 /
  1e-3 (fbx) or 0.5 px).
* **Renders** (`rexjaw.core.render.jobs.make_job(kind, project, RenderSettings)`): `ud` undistorted plate with
  automatic overscan box (EXR attributes `rexjaw/overscan_box`, `rexjaw/plate_size`, `rexjaw/lens_model`),
  `redistort` (CG at overscan size back to the plate), `stmap` (undistort / redistort EXR pairs, one pair for a
  static lens), `overlay` (wireframe, cones, points), `playblast` (burn-in, optional .mov); filters bilinear /
  nearest / bicubic / lanczos, half or float EXR, 8-bit JPEG/PNG through the display transform.
* **UI**: File > Export (Scene Export Ctrl+E, Repeat Last Ctrl+Shift+E, 2D Tracks Ctrl+Alt+E, one entry per
  format), Render menu (Undistorted Plate Ctrl+R, Playblast Ctrl+Shift+R, Redistort CG, STMaps, Wireframe and
  Cones), Tools > Script Editor (F9, dock with `session, window, project, api, export, render, np` in scope,
  Run / Open / Save / Clear Output), Run Script File (Shift+F9), Tools > Custom Tools (every .py in the user
  tools folder, plus "Open <folder>"). Dialog settings are remembered per kind.
* **Batch** (`python -m rexjaw.cli`, no Qt import): `formats`, `demo OUT.rjt`, `info [--json]`,
  `solve [--out --mode --solve-focal --refine --frames --max-error]`, `render-ud`, `render KIND`, `stmap`,
  `export --format --out [--verify ...]`, `run SCRIPT [PROJECT] [--save] -- args`. Exit codes 0 ok, 1 failure,
  2 bad arguments, 3 feature unavailable, 4 project cannot be opened, 5 verification failed, 130 cancelled.
* **API docs** `docs/api/*.md` (+ runnable examples, checked by `test_api_docs_are_current`), generated by
  `tools/gen_api_docs.py`.
* **Host checks** `integrations/checks/` (maya_check, nuke_check, nuke_ld_check, blender_check): scripts run
  inside mayapy / nuke -t / blender -b by `tests/test_phase10_dcc.py`; skipped here (no hosts installed), so
  **no export has been opened in a real Maya, Nuke, Blender, Houdini, Flame or 3DE**.

## 7. Defects

Owner areas: lens, track, curves, solve, rig, view3d, pipeline, shared core.
"rig" owns `solve_panel.py` since the Phase 7 hand-off.

### Blocker

**B1. The app freezes (deadlock) when footage is changed while frames are still loading** (shared core:
`rexjaw/core/frame_cache.py`, `main_window.py`)
Steps: open a project with a plate sequence and, while its frames are still decoding (right after
opening or after a jump), use File > Import Footage... (or Footage panel > Browse...) and pick another
sequence. The UI thread hangs for ever (found by the sweep, `test_action[file.import_footage]`, stack
dump after 300 s). Cause: `FrameCache.clear()` -> `cancel_pending()` calls `Future.cancel()` while holding
`self._lock`; `cancel()` runs the future's done-callbacks synchronously, and the main window's callback
(`_on_frame_ready` -> `_show_frame` -> `cache.get()`) takes the same non-reentrant lock. Regression test:
`tests/qa/test_regressions.py::test_B1_...` (fails now). Fix: collect the futures under the lock and
cancel them after releasing it (or use an RLock and make the callback post to the UI thread only).

### Major

**M1. Solver panel cannot take distortion parameter names with spaces** (rig: `solve_panel.py`; lens naming;
regression test `test_M1_...`)
`SolverPanel.options()` splits the distortion field on `[,\s]+`, but every lens model uses names with
spaces ("Quartic Distortion", "Distortion - Degree 2", ...). Steps: load `build/qa/shots/distortion`, set the
lens model to classic, Solver panel: tick Focal length, type `Distortion, Quartic Distortion`, Solve. Result:
"Lens 1: lens model has no parameter 'Quartic'"; only "Distortion" is solved. No parameter of
`radial_standard_deg4`, `radial_fisheye_deg8` or the anamorphic models can be solved from the panel at all.

**M2. "Animated focal (zoom)" alone is silently ignored** (solve: `build.py:220/257`; rig: panel)
Zoom is solved only when "Focal length" is also ticked. Steps: zoom shot, tick only "Animated focal (zoom)",
Solve. Result 2.31 px average, 14.4 px worst, focal not in the solved parameters, no message, camera wrong.
Either imply Focal length or report it.

**M3. Zoom solve converges to a wrong minimum and is ~10 % off even from a good start** (solve)
Zoom shot (30 -> 60 mm, 1.2 m truck), Focal + Animated focal, lens start 24 mm: 0.579 px average, focal
curve 50.7 -> 108.7 mm, camera rotated 160 deg vs truth. From 30 mm: 0.131 px, 27.0 / 40.5 / 55.0 mm at
1001 / 1024 / 1048 (truth 30 / 44.5 / 60, about -9 %); from 36 mm: 26.2 / 39.4 / 53.6. `focal_search`
does not cover the animated focal, and the result is not flagged although the error is 4x the static solves.

**M4. Witness camera not solved when its start focal is 20 % off** (solve)
two_camera shot, witness lens start 20.8 mm (truth 26): "Camera 2: no frame could be solved" with 8-10
shared solved points per witness frame; with a 24 mm start it solves to 26.005 mm and 2 cm / 0.18 deg.
The main camera recovers from the same 20 % error through `focal_search`; the witness resection does not.

**M5. Object solve with 6 points fails silently** (solve; rig for the pivot/object path)
moving_object shot: object group with 6 well-tracked points (median 0.08-0.36 px) on one face of the
moving box. Solve: every object point 1000 px, average 163.8 px, object stays static (70 deg truth
rotation), no message beyond "4 points could not be triangulated". Adding 6 more object tracks gives
0.10 px. Needs a working start for 6 points or a clear "object group needs N points" error.

**M6. Export verify reports 180 deg channel error for equivalent Euler angles** (pipeline: `readback.verify`;
regression test `test_M6_...` reproduces it on the demo shot: projection 2e-9 px, channel 180)
Steps: solve the zoom shot (any camera whose ZXY middle angle passes +-90 deg), export maya/nuke/blender/fbx
with verify, or `python -m rexjaw.cli export shot.rjt --format maya --out x.ma --verify`. Result
`channel_error 180.0` with `projection_error_px 1e-8`; the CLI exits 5 on a correct file. `verify` wraps
angles by 360 only; compare rotation matrices (or the other Euler triple) instead.

**M7. Maya / Nuke verify fail on two-camera projects with a smaller witness plate** (pipeline)
two_camera+meta (both cameras solved, witness 720x404, main 960x540): Maya and Nuke verify projection
error **373 px** (2420 px with the witness unsolved), Blender 6e-4 px, FBX 0.18 px; CLI `--verify` exits 5.
The Maya witness keys are written in shot frames (camera frame 1003 -> key 1001), consistently with the
other formats; the likely cause is a single scene/root resolution used for both cameras in the readers or
in the files. Needs triage: either the verify is wrong (false exit 5) or witness cameras are mis-exported.

**M8. Garbled text in the 2D viewport on the GPU** (shared core: viewport)
Desktop, any project with tracked points: the frame/zoom read-out and point names / errors are drawn as
corrupted glyphs (see `docs/qa_screens/layout_solving.png`, top-left and labels). Offscreen and CPU
paths are not affected. Point names and per-frame errors are unreadable on the plate.

**M9. Tracker keeps tracking a point that is gone (zoom)** (track)
zoom shot, default pattern settings except sizes, Track Both Ways: one point (Point 24) tracked 47 frames
where truth says it is not visible, error up to 112 px, without stopping on quality. Moving-object (11
frames) and handheld (4 frames) show the same on a smaller scale.

**M10. Selecting a camera point group switches the active camera; a following Track run overwrites the
other camera's tracks** (shared core: `main_window._selection_to_camera`)
Two cameras, active camera = witness, select "Camera Group 1" in the Object Browser (to add points to it),
click to place points, Track Both Ways: the active camera silently changed to the main camera, the new keys
and the run went to the main camera and replaced its good tracks of the shared points with 1-frame tracks.
No status message. (Selecting a point of the group instead keeps the camera.)

**M11. Parameter Adjustment results depend on process completion order** (rig: `adjust/search.py`)
See section 5. Same settings give focal 34.95 or 34.57 mm depending on CPU load; makes the Phase 7 gate
flaky.

**M12. Five documented hotkeys never fire: Alt+L, Alt+R, Alt+T, Alt+F, Alt+P** (curves: Isolate Alt+L,
Reduce Alt+R; track: Stop Tracking Alt+T; view3d: Flicker Alt+F, Project plate Alt+P; shared core: menu
mnemonics and `Hotkeys.conflicts`)
They are ambiguous with the menu-bar mnemonics &Lens, &Render, &Track, &File and &Playback, so Qt fires
neither (sweep `test_hotkeys_reach_their_action`, `QEvent.Shortcut` with `isAmbiguous()`; same result in a
fresh window). `Hotkeys.conflicts` reports no conflict because it does not know the mnemonics. Stop
Tracking has no working hotkey.

### Minor

**m1. CLI `solve` cannot reproduce panel solves** (pipeline): no options for animated focal, rolling shutter,
distortion parameters, lens centre or robust loss, so zoom / RS / distortion shots solved in the UI cannot
be re-solved in batch.

**m2. Solver gives no warning when the solution is far worse than usual** (solve): 163.8 px (M5) and
2.31 px (M2) averages are reported as plain numbers, same as a 0.1 px solve.

**m3. FBX verify exceeds its own 0.5 px limit on some solved scenes** (pipeline): two_camera 0.515 px and an
earlier rolling-shutter solve 0.85 px (channel error 1.4e-5 deg): 32-bit FBX keys on unoriented solves
(scene far from the origin). CLI `--verify` exits 5. Orient the scene, or write more precise keys.

**m4. Points table sorts names as text** (track): "Point 9, 8, ... 4, 36, 35, ... 30, 3, 29".

**m5. Right-dock tab labels truncated to 2-4 characters** (shared core: layouts), all layouts at 1920x1080.

**m6. Left / right panels too narrow for their content** (shared core: layouts; track Points panel; rig Solver
panel): clipped columns and buttons, horizontal scroll bars. The sweep measures a minimum window size of
2105x783 (offscreen font metrics), wider than a 1920 screen.

**m7. Attributes with several points selected show "Solved position 0, 0, 0"** (shared core: attribute
editor): read-only results of a multi-selection show zeros instead of blank / mixed.

**m8. Solving layout does not raise the Solver panel** (shared core: layouts): it opens on Footage /
Attributes; the Solver tab is one of 8 truncated tabs.

**m10. Solver panel "Solve only" with non-numeric text** (rig: `solve_panel.parse_frames`): typing e.g.
`qa` and pressing Solve or Refine raises `ValueError` in the slot; nothing happens and nothing is shown.

**m11. Some malformed project files raise instead of being reported** (shared core: `project_io.load_project`,
`Project.from_dict`): a top-level JSON list, `"project": null` and `"cameras": "abc"` raise AttributeError
out of File > Open (no "Could not open project" message). Bad JSON, `{}`, invalid values and missing
files are reported correctly.

**m12. Hotkey editor** (shared core: `dialogs.HotkeyEditor`): Import... of a broken JSON file raises
JSONDecodeError in the slot; OK with the same key on two actions is accepted (only the status line warns)
and then neither action fires.

**m13. Frame box keeps an out-of-range value** (shared core: playback bar): typing 999999 leaves 999999 in
the box while the last frame (1013) is displayed.

**m14. Undo leaves empty tracking containers** (track: `SetTrackExtra`): on a project without tracking data,
setting a point's Track mode (or saving a point set) and undoing leaves `Project.extra["track"] =
{"points": {}}` (`{"sets": {}}`): the project is not identical after undo.

**m15. Lens Editor records no-op undo steps** (lens): "Reset All to Defaults" on a default lens and "Load from
Library..." of an identical lens add an undo step that changes nothing.

**m9. Rolling-shutter shot with a constant pan: readout not recovered** (solve, low priority): with a constant
angular rate (first version of the RS shot) the solve returns readout 0.0 (truth 0.6) with 0.077 px, the
same as without the RS model; the skew is absorbed by the structure. With a varying pan (final shot) the
readout is 0.6285. Worth a warning when the readout sits on its bound.

## 8. What was not exercised

* Mouse gestures marked (M) in the plan were exercised only through the
  sweep's synthetic events (clicks, drags on the viewport); graph-editor key
  drags, mask drawing, timeline drags and 3D orbit were not checked by eye.
* No export was opened in a real DCC (no Maya, Nuke, Blender, Houdini, Flame,
  3DE on this machine).
* `tools/bench_phase1.py` (4K real-time playback) not re-run (busy machine).

## Re-test after fix round 1

`main` at `c56038a` merged into team/qa, core rebuilt, same synthetic shots
(`build/qa/shots`), same harness. Every claim below was checked here, not taken
from the hand-offs.

### Suites and gates

| Check | Result |
| --- | --- |
| `pytest -q` (product + tests/qa) | **455 passed, 5 skipped (DCC), 7 xfailed** (475 s). The xfails: B1 (3: regression `test_B1b`, sweep import-footage action, Footage Browse...), m6 window width, 3 harness-state checks. `test_B1`, `test_M1`, `test_M6` regression tests now pass without marks |
| UI sweep | 177 tests, 1,670 interactions: **1,579 pass, 82 warn, 6 fail, 9 skip**. Fails: B1 (2, not run), attribute editor harness artefact (3), minimum window width 2045 px (1). All hotkeys, including the new Ctrl+Shift+I, Ctrl+Shift+D, Ctrl+., Shift+F, Shift+P, reach their action; malformed projects, hotkey import / clash, frame box, Solve only, undo of tracking settings and sets all pass |
| Lens / track / solve gate reports | unchanged and passing: lens round trip 2.4e-10 px, chart 0.069 px RMS, STMap 0.0003 px; track 0.0503 / 0.0634 px; solve free 0.235 px, nodal 0.229, zoom 0.240 px (focal max **0.048 %**, was 0.191), RS readout 0.6045, hinge 0.035 deg, 3 cameras 0.239-0.242 px, mocap 0.031 cm |
| Phase 7 order repro (`tools/qa_repro_phase7_order.py`) | **7/7 orders identical**: focal 34.9459 mm, distortion 0.04025, 238 trials, all PASS |
| Desktop screenshots (`docs/qa_screens/`, real GPU) | overlay text readable ("frame 1024 128%", "Point 28 0.02px"); no truncated tab at 1920x1080 in any layout (Tracking 5 right tabs, Solving 6 + scroll arrows, Lineup 3); Solving opens on the Solver panel; Points panel sorted numerically |

### Per defect

| Defect | Status | Evidence |
| --- | --- | --- |
| **B1** footage change while loading | **NOT FIXED (now a crash)** | The deadlock is gone (`test_B1` passes), but `cancel_pending()` now cancels outside the lock while the cancelled future is still in `_pending`; `Future.cancel()` runs the main window's callback, `_show_frame()` calls `request()` and gets the same cancelled (done) future back, `add_done_callback()` runs at once, and so on: **Windows fatal exception: stack overflow**. File > Import Footage on the sweep fixture crashed in **6 of 8** isolated runs (`QA_RUN_HANGS=1 pytest tests/qa/test_ui_sweep.py -k import_footage`). Regression `test_B1b_...` (callback re-requests the frame: 200+ callback calls). Fix: remove the keys from `_pending` before cancelling, or make `request()` skip a cancelled future. Owner shared core. Blocker |
| M1 distortion names | FIXED | distortion shot: both "Distortion" and "Quartic Distortion" solved through the panel (0.0608, 0.000944); lens map vs truth mean 0.040 px, max 0.244 px; camera 0.38 cm / 0.046 deg (was 0.60 cm / 0.053) |
| M2 zoom tick alone | FIXED | "Animated focal" alone now solves the focal curve (`focal (animated)` in the parameters) |
| M3 zoom wrong minimum | **PARTLY** | QA's tracked zoom shot from a 24 mm start: 0.155 px average, focal **18.4 / 27.9 / 38.1 mm** at 1001 / 1024 / 1048 (truth 30 / 44.5 / 60: **38 % low**), camera 626 cm and 9 deg off, cube lineup 12.9 px mean. A warning is shown ("1 warning(s), see the report"): "zoom focal is poorly determined: two halves of the points put the focal curve 14.5 % apart (expect several % error)". The team's 0.73 % is one noise draw of its own simulated tracks; on real tracker output the error is 38 % |
| M4 witness at -20 % | FIXED | two_camera (witness start 20.8 mm): witness 26.023 mm (0.09 %), position 6.7 cm mean / 15.0 max, rotation 0.52 / 1.11 deg; main 4.9 cm, 0.15 deg |
| M5 6-point object | FIXED | 0.089 px average, 2.2 px worst; object relative rotation error median 0.42 deg, p95 6.6, max 10.1 deg (frames where few object points are visible), 70 deg truth turn |
| M6 Euler verify | FIXED | zoom exports: channel error 5e-10, CLI `--verify` exit 0; regression passes |
| M7 two-camera verify | FIXED | two_camera / two_camera+meta Maya and Nuke 1.2e-7 / 2.5e-8 px; FBX <= 0.0045 px |
| M8 garbled GL text | FIXED | desktop screenshots |
| M9 tracker on hidden point | **PARTLY** | zoom: max error 2.19 px (was 112), mean 0.30, points over 1 px 0; still **47 frames tracked after the face turns away** (error 0.2 -> 6 px, quality 0.92-0.97), moving_object 11 frames (max 4.5 px) |
| M10 group selection | FIXED | selecting "Camera Group 1" with the witness active keeps the witness active |
| M11 adjustment order | FIXED | see the repro above |
| M12 hotkeys | FIXED | sweep: every hotkey fires; new keys as listed |
| m1 CLI solve options | FIXED | `solve --help` lists `--animated-focal --zoom-smoothness --rolling-shutter --lens-center --stereo --distortion --loss --max-iterations --no-points` |
| m2 bad-solve warnings | FIXED | zoom solve reports a warning in the panel status and report |
| m3 FBX verify | FIXED | FBX <= 0.0045 px on every shot, CLI exit 0 |
| m4 numeric sort | FIXED | screenshot |
| m5 truncated tabs | FIXED | `notes.json`: no truncated tab |
| m6 narrow panels | **PARTLY** | right dock 420 px fine; the left Points panel (320 px) still clips the Frames column and "Remove" / "Move to group" / track buttons; offscreen minimum window width 2045 px (was 2105) |
| m7 multi-selection results | not re-verified | |
| m8 Solving layout | FIXED | opens on the Solver panel |
| m9 RS on constant pan | ACCEPTED | documented as unobservable; a readout on its bound now warns |
| m10, m11, m12, m13, m14, m15 | FIXED | sweep (Solve only, malformed projects, hotkey import + clash refused on OK, frame box, undo residue) and no "no-op undo step" warnings left on the Lens Editor |

### New defect

**N1. Blender export of an animated object group fails its verify (11,300 px)** (pipeline: `export/blender.py`
or `readback.read_blender`; major)
Steps: run the moving_object shot (`tools/qa_e2e.py moving_object`), or
`python -m rexjaw.cli export build/qa/e2e/moving_object/shot.rjt --format blender --out x.py --verify`: exit 5,
projection error 11,300 px. Maya, Nuke and FBX of the same project verify at 3e-8 / 3e-8 / 4e-4 px.
The re-read object points are mirrored in x and y at frame 1001 (host (5.24, 1.08, 6.15) m vs scene
(-5.24, -1.08, 6.15) m) and correct at frame 1021, so the object group's rotation is converted wrongly for
part of the shot (an Euler branch problem like M6, here in the Blender path). It only became visible now
that M5 makes the object solve work. Needs a check in real Blender (`integrations/checks/blender_check.py`).

### Judgement of the partial fixes

* **M9: acceptable for an artist beta.** The catastrophic case (a 112 px jump onto the next dot) is
  gone; what remains is a point that keeps tracking a marker turning edge-on, drifting to 3-6 px over
  15 frames. Artists review tracks, and the solver's robust loss and the new outlier warnings flag it
  (the solves here are unaffected). Downgraded to minor; the options in HANDOFF_fix1.md (scale consistency
  across points, a foreshortening limit) are worth doing before release.
* **M3: not acceptable as it stands.** On real tracker output the zoom focal is 38 % low and the camera
  is 6 m and 9 deg off, so a zoom shot gives an unusable camera. The warning does fire, which turns a
  silent failure into a visible one, but it tells the artist to "expect several % error" when the error is
  tens of percent. It would be acceptable for a beta if the warning said plainly that the focal curve
  cannot be trusted (and to solve with lens metadata or a survey), and the release notes listed zoom shots
  as unsupported. Stays major.

### Verdict after fix round 1

**NOT APPROVED.** Of the 28 defects, 22 are fixed, m9 is accepted as a documented limit, M9 and m6 are partly fixed, M3 is partly fixed but not acceptable, m7 was not re-verified and B1 is not fixed. All gates are green, but:

| Open | Severity | Owner |
| --- | --- | --- |
| B1 File > Import Footage / Browse while frames load crashes the app (stack overflow, 6/8 runs) | blocker | shared core (`frame_cache.cancel_pending` / `request`, `main_window._show_frame`) |
| M3 zoom focal 38 % low on real tracks; warning understates it | major | solve |
| N1 Blender export of animated object groups (verify 11,300 px, CLI exit 5) | major (new) | pipeline |
| M9 point tracked 47 frames past a grazing angle (max 6 px) | minor (was major) | track |
| m6 Points panel clipped at 320 px; minimum window width 2045 px | minor | shared core / track |

With B1 fixed, the M3 warning reworded and N1 fixed or confirmed in Blender, I expect to approve the
artist beta.

## Re-test after fix round 2

`main` at `d780cd8` merged into team/qa, core rebuilt, same synthetic shots
(`build/qa/shots`), same harness. Every claim in `HANDOFF_fix2.md` was checked
here. Raw output: `build/qa/full_suite_r2.txt`, `build/qa/gates_r2/`,
`build/qa/e2e/` (round 1 kept in `build/qa/e2e_r1/`), `build/qa/n1_r2/`,
`build/qa/b1_r2_iso*.txt`, `build/qa/b1_stress_*.txt`.

### Suites and gates

| Check | Result |
| --- | --- |
| `pytest -q` (product + tests/qa) | **473 passed, 5 skipped (DCC), 3 xfailed** (534 s). The 3 xfails are the harness-state checks only; the B1 and m6 marks are gone and their checks pass. `tests/test_fix_round2.py` 14/14. After this run QA added `test_B1c_finished_load_is_not_left_pending` (strict xfail, see B1): `tests/qa/test_regressions.py` 4 passed, 1 xfailed |
| UI sweep (Import Footage and Browse... now run for real) | 177 tests, **1,677 interactions: 1,583 pass, 82 warn, 3 fail, 9 skip**. Fails: the attribute-editor harness artefact (3, as before). File > Import Footage, Footage Browse... (both passes) and the window size check pass; offscreen minimum window 1775x791 |
| B1 sweep checks in isolation (`-k "footage or window_fits or B1"`, 5 tests) | **8 / 8 runs pass** |
| B1 stress (`tools/qa_b1_stress.py`, 60 footage changes per run, menu and Browse..., loads queued) | **4 of 9 runs crash: Windows fatal exception: stack overflow** (see B1) |
| Lens / track / solve gate reports | **identical to fix round 1** (line-by-line diff of the outputs, timings aside): lens round trip 2.4e-10 px, chart 0.069 px RMS / 20.0008 mm, STMap 0.0003 px; track 0.0503 / 0.0442 / 0.340 / 0.0634 px; solve free 0.235 px (0.040 %), nodal 0.229, zoom 0.240 px (focal mean 0.015 %, max 0.048 %), RS readout 0.6045, hinge 0.0351 deg, 3 cameras 0.239-0.242 px, mocap 0.0311 cm |
| Euler maths (`transforms.py`), QA fuzz | 20,000 random rotations plus 14,000 rotations at 0 to 0.1 deg from gimbal lock with 1e-16 noise, all 6 orders, with and without `near`: rebuild error max **3.5e-11**; `unwrap_euler` through lock and from a locked first frame: rebuild 1e-15, no step larger than the input's own |
| Phase 7 order repro (`tools/qa_repro_phase7_order.py`) | **7/7 orders identical**: focal 34.9459 mm, distortion 0.04025, 238 trials, all PASS (as in round 1) |
| End-to-end, all 9 shots (`tools/qa_e2e.py`, then `zoom+focal two_camera+meta`) | **0 errors, 0 defects flagged.** Solves equal to fix round 1 on every shot (same average / worst px, focal, camera, object numbers); orientation equal to 0.005 cm. Export verify, every shot: Maya / Nuke <= 8.0e-8 px, Blender <= 3.9e-6 px, FBX <= 4.2e-3 px, channels <= 3.0e-5 deg. CLI: every exit code as documented on all 9 (all 4 `export --verify` exit 0) |
| Desktop screenshots (`docs/qa_screens/`, real GPU, `windows` platform) | all 3 layouts and 20 panels retaken; no truncated tab; overlay text readable. `tools/qa_gui_check.py` now keeps its window on top (a window in front of the app was captured otherwise). Real-font minimum window size: Tracking **1176x859**, Solving 1029x499, Lineup 978x478 |

### Per defect

| Defect | Status | Evidence |
| --- | --- | --- |
| **B1** footage change while loading | **NOT FIXED (third form, still a crash)** | The second form is gone (`test_B1b` passes, the sweep's import checks pass 8/8). A third path remains in `FrameCache.cancel_pending()`: it pops every pending future under the lock, calls `cancel()` outside it, and puts back the futures that cannot be cancelled with `setdefault`. A load that finishes between the pop and `cancel()` (its decode ends at that moment) is put back **already done**, and stays in `_pending` for good: `cancel()` of a done future always fails, so every later `cancel_pending()` puts it back again, and `_load` has already removed its own entry. Once that frame is no longer in `_items` (the next footage change clears it, an undo of Import Footage brings the same plate back, or the LRU budget evicts it on a long plate), `request()` hands out the done future, `add_done_callback()` runs the main window's callback at once, `_on_frame_ready()` -> `_show_frame()` -> `request()` gets the same future again: **stack overflow** (faulthandler: `main_window.py:621 <lambda>` -> `_base.py add_done_callback` -> `_show_frame` -> `_on_frame_ready:626`, repeated). `tools/qa_b1_stress.py` crashed 4 of 9 runs; `test_B1c_...` reproduces it deterministically (201 callback calls). Fix: in `request()` hand back a pending future only if `not f.done()` (otherwise submit a new load), and in `cancel_pending()` put back only futures that are not done; making the `_frame_ready` signal a queued connection would also stop any re-entry of `_show_frame`. Owner shared core. Blocker |
| M3 zoom focal | **ACCEPTED for the beta (documented limit)** | Solver panel report on QA's zoom shot: "WARNING: this solve is suspect / ! zoom focal is poorly determined and cannot be trusted: two halves of the points put the focal curve 9.0 % apart, and the real error can be tens of percent, with the camera position off to match. Do not deliver this camera. Solve with lens metadata (set the focal curve and lock it), add survey points or constraints, or track more points spread across the frame and in depth". Plain, and says what to do. `docs/BETA_NOTES.md` lists "Zoom shots without lens data" under "Not supported in this beta". The solve itself is unchanged (focal 37-38 % low, camera 6.3 m / 9 deg off), which is what the warning now says. Both of my conditions are met |
| **N1** Blender object group | **FIXED** | `tools/qa_e2e.py moving_object`: Blender verify 2.9e-7 px (was 11,300); CLI `export --format blender --verify` exit 0, "projection 2.92e-07 px (48 frames, 42 points)". **Real Blender 4.2.0** (background, `--factory-startup`): the exported script was run and every object's world matrix read on every frame, then compared with the scene independently of the readback code: object-group empties (6 points) max **1.3e-6 m** over 48 frames (4.7e-7 m at frame 1001), camera-group empties 4.6e-7 m, camera position 2.4e-7 m, rotation entries 6.9e-8 (Blender stores keys as 32-bit floats). Dialog and CLI files give identical results. Control: round 1's export of the same shot puts the object points **10.97 m** off at frame 1001, so the comparison does see the old defect. The hand-off's 2.0e-7 m is for its own solve; 1.3e-6 m here is equally negligible |
| N1 side effects (shared Euler maths) | none found | gates identical, 9 shots identical, Maya / Nuke / FBX verify unchanged, M6 regression passes, zoom exports channel error 5e-10 deg, fuzz above |
| M9 tracker on hidden point | ACCEPTED (unchanged) | zoom 47 frames tracked after the face turns away, max 2.19 px; moving_object 11 frames, max 4.5 px; listed in `docs/BETA_NOTES.md` |
| m6 narrow panels | **PARTLY (acceptable for the beta)** | Real fonts: Points panel minimum width 303 px; at 320 px and at the default 380 px the panel has **no** scroll bar and no clipped button or label (all set and "Selected points" actions on 3-column grids, `r2_points_320.png`, `r2_points_default.png`). Window minimum fits 1920 in every layout (above). Left: the points **table** still scrolls sideways at both widths, because its 8 columns keep Qt's default 100 px; at 320 px only Name / Group / Frames show, at 380 px Error is cut to "Er" (`layout_tracking.png`). The comment in `main_window._arrange_builtin` ("380 px shows it without a horizontal scroll bar") is not true. Sizing the columns to their contents (Name, Group and Frames need about 70 / 100 / 50 px) would show Error at 380 px. Owner track. Minor |
| m7 multi-selection results | **FIXED** | 3 points selected: title "3 points selected (edits apply to all)", only editable shared fields (colour, weight, passive, survey); no solved position or error shown (`r2_attributes_3_points.png`). One point selected: name, position, solved flag and error (0.216 px) shown again. Weight 2.0 typed with 3 points of weights 1.0 / 0.5 / 1.0 selected sets all three; one undo restores 1.0 / 0.5 / 1.0, redo re-applies. (With mixed values an editable box shows the first point's value, as in Maya; not a defect) |
| m9 RS on constant pan | ACCEPTED (unchanged) | listed in `docs/BETA_NOTES.md` |

### New defect

**N2. CLI `solve` does not print the solve's warnings** (pipeline: `rexjaw/cli.py::cmd_solve`; minor)
Steps: `python -m rexjaw.cli solve build/qa/e2e/zoom/shot.rjt --animated-focal --out x.rjt`. Output: "solved:
average 0.155 px, worst 4.758 px, 48 frames, 12.05 s - 1 warning(s), see the report", then only the notes
(`report.messages`); the warning text ("cannot be trusted ... Do not deliver this camera") is never printed and
there is no report to see, and the exit code is 0. The Solver panel shows it. A batch user does not get the zoom
warning that `docs/BETA_NOTES.md` relies on. Fix: print `report.warnings` (for example as "WARNING: ...") before the
notes.

### Verdict after fix round 2

**NOT APPROVED**

Of the 30 defects (28 from the first pass, N1 from re-test 1, N2 from this one), 24 are fixed (the 22
from round 1 plus N1 and m7), 3 are accepted as documented beta limits (M3, M9, m9), and 3 are open
(1 blocker, 2 minors). All gates and the 9 synthetic shots are green and unchanged, N1 is confirmed in real
Blender and the M3 warning is what I asked for, but the footage-change crash is still there in another form:

| Open | Severity | Owner |
| --- | --- | --- |
| B1 footage change while frames load: a load finishing during `cancel_pending()` is left in `_pending` done; showing that frame later recurses to a stack overflow (4 of 9 stress runs) | blocker | shared core (`frame_cache.request` / `cancel_pending`, `main_window._show_frame`) |
| m6 Points table columns at the default 100 px: Error column off-screen at 320 px, cut at 380 px | minor (partly fixed, acceptable for the beta) | track |
| N2 CLI `solve` does not print warnings, so batch users miss the zoom warning | minor (new) | pipeline |

Only B1 blocks the beta. With B1 fixed (`test_B1c` passing, its strict xfail removed, and
`tools/qa_b1_stress.py` surviving 10 of 10 runs), I expect to approve the artist beta; m6 and N2 can
go into the beta as known minors.

## Re-test after fix round 3

`main` at `bc83854` merged into team/qa (fast-forward over QA's own `563e7be`), core rebuilt. Fix round 3
touches only `frame_cache.py`, `main_window.py`, `track_panels.py`, `cli.py` and docs; the solver, lens,
tracker and exporters are unchanged, so the gate reports and the 9 synthetic shots of round 2 still stand
(the phase gates inside `pytest` pass again). Raw output: `build/qa/full_suite_r3.txt`,
`build/qa/b1_r3_*.txt`, `build/qa/n2_stderr_*.txt`.

### Suites and gates

| Check | Result |
| --- | --- |
| `pytest -q` (product + tests/qa) | **476 passed, 5 skipped (DCC), 3 xfailed** (550 s); the 3 xfails are the harness-state checks only. `test_B1c_...` now runs without its mark and passes; `tests/test_fix_round2.py` (incl. `test_N2_*`) passes |
| UI sweep | 177 tests, **1,677 interactions: 1,583 pass, 82 warn, 3 fail, 9 skip**; the 3 fails are the attribute-editor harness artefact as before. Import Footage and Footage Browse... (both passes) pass; offscreen minimum window 1775x791 |
| B1 sweep checks in isolation (`-k "footage or window_fits or B1"`, now 6 tests incl. `test_B1c`) | **8 / 8 runs pass** |
| B1 stress `tools/qa_b1_stress.py` | **10 / 10 runs of 60 footage changes survive** (was 4 of 9 crashing), and **5 / 5 runs of 200** (1,600 footage changes in all, menu and Browse..., with loads queued), 0 left pending |
| Frames still reach the viewport (queued frame-ready signal) | the decoded image is in the viewport 0.44 s after File > Import Footage and 2-6 ms after each jump (1040, 1003, 1025, 1047) |
| Desktop screenshots (`docs/qa_screens/`, real GPU) | 3 layouts and 20 panels retaken, no truncated tab, minimum window size Tracking 1176x859, Solving 1029x499, Lineup 978x478 (real fonts) |

### Per defect

| Defect | Status | Evidence |
| --- | --- | --- |
| **B1** footage change while loading | **FIXED** | `request()` hands back a pending load only while it is not done, `cancel_pending()` puts back only loads still running, and the frame-ready signal is a queued connection, so `_show_frame` cannot re-enter itself even if a done load were handed out. Deterministic `test_B1c` passes; stress and sweep results above; no fatal exception in any run. A load that finishes between the `done()` check and the `setdefault` can still go back into `_pending`, but it is now harmless: `request()` replaces it and nothing recurses |
| **N2** CLI warnings | **FIXED** | `rexjaw solve build/qa/e2e/zoom/shot.rjt --animated-focal`: stderr has the full "WARNING: zoom focal is poorly determined and cannot be trusted: ... Do not deliver this camera. ..." line, exit 0. With `--fail-on-warning`: same warning plus "1 solver warning(s) and --fail-on-warning is set", **exit 5**. nodal_pan with `--fail-on-warning`: no warning, exit 0. `docs/api/cli.md` and `docs/BETA_NOTES.md` mention the flag |
| **m6** narrow panels | **FIXED** | Points table columns sized to content, Name 110 px: Name 110 / Group 93 / Frames 66 / Error 54 px. At the default 380 px left dock all four show in full (`r3_points_default.png`, `layout_tracking.png`); Weight, Mode, Locked, Hidden scroll, which is normal for a table. Panel: no scroll bar, nothing clipped at 380 or 320 px. Only if the artist narrows the dock to 320 px is Error partly hidden (`r3_points_320.png`). Window minimum fits 1920 in every layout |
| M3, M9, m9 | ACCEPTED (documented beta limits, unchanged) | `docs/BETA_NOTES.md` |

### New defects

None.

### Verdict after fix round 3

**APPROVED FOR ARTIST BETA**

Of the 30 defects (28 from the first pass, N1 and N2 from the re-tests), **27 are fixed** and **3 are
accepted as documented beta limits** (M3 zoom without lens data, unsupported and warned about; M9 a point
tracked past a grazing angle, minor; m9 rolling-shutter readout on a constant pan). **None is open.**

Not a defect, but still required before release beyond the beta (from `docs/BETA_NOTES.md`): file Science-D-Visions'
written confirmation of the LDPK licence in `docs/THIRD_PARTY.md`.

## Production hardening, 15 December 2026

After the new look (`1dd690e`) the full test suite sometimes died with Windows heap corruption. Looking
for the cause turned into a check of everything that could cost an artist work. The bugs below were in
the published version; most are older than the new look.

### The crash

`1dd690e` blamed `QMainWindow.setMenuWidget`. That was wrong, and the crash was still there. The cause,
reproduced and then fixed:

- `QApplication.topLevelWidgets()` hands Python a list of raw Qt pointers, wrapped one after the other.
  Wrapping allocates memory, so Python's garbage collector can start halfway and delete a widget that is
  still on the list. Wrapping that one then uses freed memory, and it is deleted twice.
- This needs widgets that nobody owns. Every main window left seven of them behind.

Every widget now has a parent, and top-level widgets are listed, and the application is restyled, only
while the collector is held (`rexjaw/ui/qt_safe.py`). `tests/test_widget_ownership.py` fails when a window
leaves a widget without an owner or when anything lists top-level widgets on its own.

### Work that was lost or changed without a word

| What happened | Now |
| --- | --- |
| File > New, Open or a 3DE scene import in a second window dropped unsaved work without asking | asks, from every window |
| Autosave stopped for good at the undo limit (1000 steps), and skipped an undo followed by another edit | saves every change; a failed autosave is shown |
| "Save Backups" copied only the `.rjt`, so no backup could be opened | the track data is kept too, and Open... reads backups |
| A save that failed halfway could leave a `.rjt` and a `.npz` that do not belong together | both files are replaced together or not at all |
| Notes typed in the project were not in the saved file, and closing did not ask, while the cursor was still in them | what is typed counts before a save, a close, a button or a hotkey |
| Leaving a field rounded the value to the decimals shown: focal length, camera roll, scene position ... | a field writes only what was typed |
| Leaving a field with several cameras selected gave all of them the first one's value | only a typed value or Enter does |
| A field that still had the focus wrote into the object selected next: its name, number or footage path | typed text goes to the object it was typed for |
| Typing X for several points also overwrote their Y and Z | only the typed number changes |
| Scrolling a panel with the mouse wheel changed the numbers and menus under the mouse | the wheel scrolls |
| Keypad arrows (Num Lock off) nudged the selected points while a path was typed | text fields keep their keys |
| A panel that went behind another one of its tab group kept the keyboard: the hotkeys 5 and 1 then turned an outlier limit of 2 px, out of sight, into 51 px | the view gets the keyboard |
| In Motion Curves and Orientation, and after Hide Panes in other places, the letter hotkeys were typed into the frame number or another field nobody had clicked | the view gets the keyboard |
| Tab from field to field stopped at the first menu of a panel, and the next Tab hid all panels | Tab goes from field to field |
| Switching the look in the Preferences left the colours of the look before | follows the look |

A damaged project, preferences, layout or hotkey file is reported in plain words and no longer stops the
start. Errors go to a log file per session, and a crash leaves a report beside it (README, "When something
goes wrong").

### Checks

| Check | Result |
| --- | --- |
| `pytest -q` with `tests/qa`, in one process, three times side by side, each in its own clone | each run: 1,814 passed, 0 failed, 8 skipped, 3 expected failures, exit code 0, no crash, no hidden error in a Qt callback; 68 to 80 minutes |
| Exports opened in Maya 2022, Blender 4.2 and Nuke 15.0v4 (`REXJAW_DCC_TESTS=1`, 5 of the 8 skipped tests) | 5 of 5 pass |
| Setup on an empty folder: clone, `setup_rexjaw.bat`, `run_rexjaw.bat` | 2 min 20 s with all four C++ modules built; RexJaw opens a project, responds and closes |
| Starting and closing RexJaw in seven situations (footage, playback, a second window, floating panels, look switch), without and with a display | exit code 0 in 14 of 14 |
| Changing the footage while it loads (`tools/qa_b1_stress.py`, 1280x720 EXR) | 10 of 10 runs of 60 changes and 2 of 2 runs of 200 survive |
| Damaged project and track data files | 9 of 9 kinds are reported in plain words |
| Going through the fields without typing: all workspaces, all other windows | 252 fields visited, 0 changes to the project |
| Speed, medians on the real display; in brackets `b1d96e8`, before the new look | frame change 17.2 ms (18.1), edit 21.2 ms (39.4), workspace switch 77 ms (83), window start 2.0 s (2.2); slower: mouse move 82 us (79), full repaint 13.2 ms (11.6) |

All on `abeed69`, except the setup: that was `c2911f7`, and nothing it uses has changed since.

Earlier rounds of the three runs each stopped at something, and none of it was pushed: hotkeys typed into
fields nobody had clicked (one test, in all three runs), a test that allowed 15 seconds for starting worker
processes on a busy machine, and an error in the log when the Lens Editor took the keyboard, in the first
version of the keyboard fix. All three are corrected.

### Open

- The three accepted limits of the beta stand (`docs/BETA_NOTES.md`): zoom without lens data, a marker
  turning edge-on, rolling shutter on a constant pan.
- Houdini, Flame, FBX, USD, Alembic and After Effects exports have not been opened in those applications.
- Tested on one machine: Windows 11, NVIDIA graphics, Python 3.11.
- The licence remark that closes the section above no longer applies: RexJaw has its own lens models and
  contains nothing of the LDPK (`docs/THIRD_PARTY.md`). RexJaw itself still needs a licence of its own.
