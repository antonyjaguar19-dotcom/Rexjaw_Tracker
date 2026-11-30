# Hand-off: rigging and solve tools (Phase 6 UI, Phase 7, Solver panel range)

Branch `team/rig`. Built on the merged solver (`rexjaw.core.solve`); there is no
fake solver in the shipped code or the tests: every test runs the real solver
on synthetic shots.

## What was built

| Path | What |
| --- | --- |
| `rexjaw/ui/extensions/pivot_editor.py` | Pivot Editor panel (Phase 6 UI) |
| `rexjaw/core/adjust/params.py` | Adjustable parameters, values, undoable value commands |
| `rexjaw/core/adjust/search.py` | Brute force / adaptive / straight search, local refinement, results, uncertainty |
| `rexjaw/core/adjust/_worker.py` | Process-pool side (one maths thread per process) |
| `rexjaw/core/adjust/backend.py` | Loads the solver with a friendly "not available" message; builds `SolveOptions` tolerantly |
| `rexjaw/core/adjust/rotations.py` | Orientation from two points / a plane; point and locator positions in a group's rest space (Euler maths from `solve.transforms`) |
| `rexjaw/ui/extensions/adjust_window.py` | Parameter Adjustment window (Phase 7 UI) |
| `rexjaw/ui/extensions/solve_panel.py` | (taken over from the solver team) frame range = project solve range, both ways |
| `tests/test_phase6_pivot_ui.py`, `tests/test_phase7_adjust.py`, `tests/test_phase7_adjust_ui.py`, `tests/test_phase7_solve_range.py`, `tests/test_phase7_shot.py` (shot builder, no tests) | Tests |

## Pivot Editor (Solve > Pivot editor, F6; Solving layout)

Select a point group in the Object Browser (or any point of it).

* **Picked points 1-3**: combo boxes listing every solved point (with its group)
  and every mesh as a locator (its translate). "Fill from selection" copies the
  browser selection in browser order. Points of the same group are used in rest
  space as stored; anything else is converted through world space at the
  current frame (`solve.transforms.group_to_world`).
* **Pivot position**: type x y z (group rest space), or "Position at pick 1".
* **Pivot orientation**: type the three angles (degrees, group rotation order),
  "Aim axis 1 -> 2" (chosen axis along pick 1 -> pick 2; for X/Z the local Y
  stays closest to world up, for Y the local Z stays closest to world Z), or
  "Axis = normal of plane 1 2 3" (chosen axis along (p2-p1) x (p3-p1), the next
  in-plane axis along p1 -> p2).
* Position/orientation edits are pending ("- not applied") until:
  **Set pivot** (writes pivot_pos / pivot_rot only, curves unchanged, so the
  object moves) or **Change pivot keeping motion** (`convert_pivot`, the object
  stays put on every key). "Default" fills origin + world axes, "Revert" reloads.
* **Solved channels** tx..rz: writes `solve_channels` and locks the unticked
  channels / unlocks the ticked ones, one undo step per tick. For a camera group
  the locks go on its camera (that is what moves).
* **Rotation order**: the group's; for a camera group the camera's (and the
  group's, kept equal).
* **Pivot parent**: object groups or world; loops are refused (status line says
  so, nothing is recorded).
* **Scale**: shown read-only (fixed, never solved).
* **Solve this group** (Ctrl+F6) / Cancel: runs the solver in a QThread on a copy,
  with the Solver panel's settings and `groups=[this group]`. For an object
  group, cameras that already have a pose are held (it passes the group id as
  the camera list, which selects no camera); cameras without a pose are solved.
  For a camera group, its camera is solved. Parents are held by the solver
  (solve parents first; the status line reminds when the group has a parent).
  One undo step "Solve group <name>".

## Parameter Adjustment (Solve > Parameter adjustment..., Shift+F6)

* **Parameters of**: all cameras, or the active camera (and the lenses they use).
  One row per parameter: lens focal, every parameter of the lens's distortion
  model (`get_model(lens.model).params`, plus extra keys already on the lens),
  lens centre x / y, filmback w / h, rolling-shutter readout. Animated focal or
  distortion (a curve overrides the static value) is listed greyed out and
  cannot be ticked. Columns: On, Parameter, Current, Start, Min, Max, Steps.
  "Reload values" re-reads current values and keeps ticks/ranges.
* **Search**: Brute force (every combination of the grids), Adaptive (the grid,
  then N fine rounds of 5 values per parameter at +- one previous step around
  the best; keep the first grid coarse), Straight solve (one solve from the
  start values with the solver solving the ticked parameters; filmback cannot
  be solved and stays at its start). "Refine around the best": after the grid,
  a local search (below). The trial count is shown before you start.
* **Trials**: "Start each trial from the current solve" (`refine`), "Use the
  Solver panel's settings" (motion mode, solve range, robust loss, iterations,
  other solve flags; parameters being searched are never also solved),
  Processes (0 = all cores).
* **Start / Cancel / Measure current error** (`evaluate_error`, no solve).
  Progress bar and best-so-far; the results table and chart update live.
* **Results**: sorted by error, best row bold and highlighted; columns per
  parameter (straight mode shows the solved values) and error px.
* **Chart**: pick a parameter; dots = lowest error at each tried value, line
  through the grid trials, yellow = best, dashed = best + 5 %, green band = the
  range of values within 5 % of the best error. The text below gives that
  range per parameter (the uncertainty readout).
* **Apply best / Apply selected**: parameter values + that trial's solve
  commands in ONE undo step ("Apply parameter adjustment (trial n)").

Engine API (scriptable, no Qt):

```python
from rexjaw.core.adjust.search import AdjustSettings, ParamRange, run_adjustment
st = AdjustSettings([ParamRange(f"{lens.id}:focal_mm", 30, 20, 60, 21),
                     ParamRange(f"{lens.id}:dist:Distortion", 0, -0.1, 0.1, 9)],
                    mode="brute", workers=0, refine=True, solve={"mode": "free"})
res = run_adjustment(session.project, st, progress=lambda done, total, trial, best: ..., cancel=lambda: False)
res.best.values, res.best.error, res.uncertainty(key), res.series(key)
session.batch("Apply", res.commands(session.project, res.best))
```

Keys are `"<node id>:<field>"`, fields `focal_mm`, `dist:<param>`, `center_x`,
`center_y` (lens), `filmback_w`, `filmback_h`, `rs_readout` (camera; applying a
readout also turns rolling shutter on).

### How it plugs into the solver

Each trial: unpickle the project snapshot (taken once at Start, so edits during
a run are safe), set the values, `solve(project, SolveOptions(**settings.solve,
refine=..., searched params not solved), cancel=event.is_set)`, error =
`report.average_px`, keep `pickle(result.commands())`. Trials run in a
`ProcessPoolExecutor` (spawn) on all cores; the pool's initializer receives the
snapshot once per process. Cancel sets a multiprocessing Event (the solver's
`cancel` raises `SolveCancelled` inside running trials) and drops queued ones.
Commands of the worst trials are dropped beyond 256 MB and re-solved on demand
when such a row is applied. `backend.make_options` drops option names the
solver does not know, so solver option changes do not break the window.

### Local refinement (why it exists)

Focal and distortion trade off along a narrow diagonal valley; a 2 mm x 0.025
grid lands up to 1 mm off and a plain stencil or per-axis search stalls on the
valley walls. After the grid, each iteration fits a quadratic to error^2 over
the trials nearest the best, then tries (in parallel) its minimum and two points
along each principal axis spaced where error^2 should rise 5 %, so it walks
along the valley floor. Falls back to an axis stencil when the fit is not a
bowl; stops after 12 iterations or two iterations without 0.01 % improvement.

## Solver panel solve range

The Solver panel's Frames row is the project's solve range
(`rexjaw.core.curves.ranges`, `Project.extra["solve_range"]`, the band on the
timeline). "Whole shot" = no solve range (the spin boxes show the active
camera's frames, disabled). Editing first/last or the tick writes the range with
`set_solve_range_cmd` (one undo step; nothing recorded when unchanged); any
project change (timeline drag, undo, open) updates the panel. `options()` takes
`frame_range` from the project. The parameter adjustment, when using the panel's
settings, therefore also uses the solve range.

## Tests and gate numbers

`.venv\Scripts\python.exe -m pytest -q` (full suite green at the final commit).

Gate shot (`tests/test_phase7_shot.py`): 20 frames, 60 box points, free move,
noise 0.1 px, truth 35 mm and classic-model "Distortion" 0.04 (tracks distorted
through `rexjaw.core.lens.distort`), pre-solved with the wrong lens (30 mm, no
distortion). Real solver, `refine=True`, 24 cores.

| Test | Result |
| --- | --- |
| Gate: brute force focal 20-60 mm (21 steps, 35 not on the grid) x distortion -0.1..0.1 (9 steps) | focal **34.943 mm** (0.057 off, limit 0.2), distortion **0.04026** (0.65 %, limit 5 %), 0.1107 px; 232 trials in 31 s; 5 % range focal 34.51-35.48 mm, distortion 0.0375-0.0429 |
| Adaptive (9 x 5 grid, 2 fine rounds, refine off) | 34.944 mm, 0.04027; 112 trials in 17 s |
| Straight solve from 30 mm / 0 | 34.941 mm, 0.04025 (1 trial) |
| Straight solve reference (solver solves both) | 34.941 mm, 0.11067 px: the search reaches the same minimum |
| Apply best | one undo step; `evaluate_error` after applying = the trial's error |
| Cancel | stops a 400-trial run after the first result |
| Pivot UI | follows selection, channel ticks/locks per undo step, camera-group locks on the camera, pick position / plane / two-point aim, change pivot keeping motion (world transforms equal to 1e-6 at every frame), Set pivot keeps curves, parent loop refused, Solve this group = one step with the camera untouched, hotkeys |
| Solve range | both directions, undo, no-op edits not recorded, a solve uses only the range's frames |

## Known gaps

* Brute force cost is the product of the step counts: 2 parameters x ~200
  trials at ~1.6 s per solve is ~30 s on 24 cores; more parameters need the
  adaptive mode with coarse grids. `max_trials` (20000) guards silly grids.
* Animated focal / distortion values are not adjustable (only static values);
  adjust the curves in the graph editor.
* Rolling-shutter readout and filmback rows work as static values; the readout
  row turns rolling shutter on when applied.
* "Fill from selection" uses browser (tree) order, not click order; set the
  pick combos directly for a specific order.
* Pivot picks use solved points only (an unsolved point has no position).
* Holding all cameras for "Solve this group" passes the group id as the camera
  list (empty list would mean "all cameras"); a dedicated option in the solver
  would be cleaner.
* The adjustment window is a separate top-level window (not a dock); it is not
  part of saved layouts.
* `set_solver_module` only affects the UI process; workers use the default
  module or `$REXJAW_SOLVER_MODULE`.

## Shared-file changes

None. (`solve_panel.py` was handed over to this team; its changes are listed
above. The docs/CONVENTIONS.md ownership table names `rexjaw/core/solve/pivot*.py`
and `adjust*.py`; as instructed the engine lives in `rexjaw/core/adjust/`
instead, so the solver package stays the solver team's.)

## Hotkeys

F6 Pivot editor, Ctrl+F6 Solve selected group, Shift+F6 Parameter adjustment.
Alt+F6 is unused (free in this team's pool).
