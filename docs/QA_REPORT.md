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
