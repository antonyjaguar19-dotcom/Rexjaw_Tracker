# Hand-off: solver (Phases 5, 6 engine, 8)

Branch `team/solve`. Classic multi-view geometry and bundle adjustment, written
from scratch (no 3DEqualizer code, no Co_Tracker code, no neural solvers).

## Architecture

```
rexjaw/core/solve/
  api.py          SolveOptions, SolveReport, SolveResult, solve, evaluate_error, convert_pivot
  transforms.py   Euler <-> matrix (6 orders), unwrap, camera-to-world, pivots, pivot chains
  build.py        Project + options -> Problem (read only), plate size lookup
  problem.py      the bundle problem as arrays: State, prediction, finite-difference Jacobians
  bundle.py       sparse Levenberg-Marquardt, Schur complement, robust loss (IRLS)
  terms.py        extra residuals: constraints, survey priors, smoothness, weak gauge priors
  geometry.py     essential matrix / homography start, DLT triangulation, PnP, Kabsch, Umeyama
  initialize.py   incremental start: two-view keyframes, resection, intersection, rotation-only
  pipeline.py     the solve sequence (world, alignment, bundle, objects, passive points, mocap)
  survey.py       CSV/OBJ survey import with units, outlier finder, one-click disable
  native.py       rexjaw._solve when built, NumPy fallback otherwise
  synthetic.py    synthetic shots with known answers (tests, tools)
cpp/modules/solve/solve.cpp   rexjaw._solve: projection and point blocks, GIL released
rexjaw/ui/extensions/solve_panel.py    Solver panel, Outliers panel, overlay, Solve menu
rexjaw/ui/extensions/solve_editors.py  Constraints panel, Survey panel, File > Import > Survey
```

The solver is pure: `solve()` reads the project and returns a `SolveResult`;
`result.commands()` are applied in one `session.batch("Solve", ...)`, so one
undo reverts the whole solve.

### Model

* Parameters per camera frame: `tx ty tz rx ry rz focal` (scene channels
  directly, so locking a channel is just not freeing it). Per object frame:
  `tx..rz` in the pivot's axes. Per point: position in its group's rest space.
  Globals: static focal per lens, lens centre, distortion parameters,
  rolling-shutter readout per camera, stereo interocular/convergence,
  nodal pivot and offset.
* Projection follows docs/CONVENTIONS.md: `x_cam = R^T (X - C)`, looks down -Z,
  `u = cx + fx x/(-z)`, `v = cy - fy y/(-z)`, `fx = focal * W / filmback_w`,
  `fy = fx * pixel_aspect`, `cx = W/2 + centre_x_mm * W / filmback_w`,
  `cy = H/2 - centre_y_mm * W * pixel_aspect / filmback_w`.
* Distortion only through `rexjaw.core.lens` (`get_model`, `lens_params`,
  `lens_context`, `distort`, `undistort`). Without solved distortion parameters
  the observations are undistorted once and compared in ideal pixels; with
  them the prediction is distorted and compared with the plate. Reported
  errors are always plate (distorted) pixels.
* Rolling shutter: an image row is exposed at `frame + readout * (y/H - 0.5)`
  (the middle row at the frame time, so the curves stay valid for a global
  shutter render). The camera moves within the frame with the velocity and
  body rate taken from its neighbouring frames; the Jacobian sees that
  coupling exactly (rows are 3-coloured for the finite differences).
* Jacobians: central differences vectorised over the block structure (one
  prediction per channel for all frames at once). The Schur complement
  eliminates the 3x3 point blocks; the reduced system is solved densely
  (Cholesky) up to 4000 unknowns, sparse LU above. Robust loss by IRLS on each
  observation's 2D error (`huber`, `cauchy`, `none`, scale `robust_scale_px`).
* Object groups: `world = parent(s) @ P0 @ M(s) @ inv(P0) @ X_rest`
  (transforms.py). Points stay in rest space, so moving a pivot only
  re-expresses curves. Parents are held at their current curves when a child
  is solved (chain transforms before solving; loops are rejected).
* Gauge: weak priors on the first frame's pose and the keyframe baseline keep
  the system regular; they cost nothing when locks, survey or constraints fix
  the world. Object groups hold their first frame (angle convention: the
  current value there, 0 by default) unless they have >= 3 survey points.

### Solve sequence (pipeline.py)

1. Build the problem. Frames with tracks in range; witness frames map to shot
   frames with `shot = frame * sync_rate + frame_offset`.
2. World start: if frames or points already have values (held cameras,
   `refine`, survey points in view) resect against them; otherwise pick two
   keyframes with the best inliers x parallax, try every plausible two-view
   solution (flat scenes have two), grow by PnP + triangulation with bundle
   passes as the reconstruction grows. Tripod modes start rotation-only.
3. Align an arbitrary-frame start: >= 3 survey points (Umeyama), else locked
   channels (least squares over a similarity), else distance constraints
   (scale), else camera at the origin of its first keyframe.
4. Bundle adjustment with all enabled parameters, constraints and priors,
   then a completion pass for frames/points the start missed.
   `focal_search` retries 0.5x..2x start focals when a focal solve ends > 1 px.
5. Objects: resect when the rest points are known, else a two-view start in
   object space mapped to the pivot (scale from survey, distance constraint,
   or a search that best honours the locked channels), else rest-space
   triangulation through the current motion. Then one joint bundle.
6. Passive points (and exact survey points without tracks) and mocap points
   (per shot frame, >= 2 synced views) are triangulated with the cameras held.

## Public API

```python
from rexjaw.core.solve import SolveOptions, solve, evaluate_error, convert_pivot, transforms

opts = SolveOptions(
    cameras=[],              # empty = all; unselected cameras with curves are held and still used
    groups=[],               # empty = all; points of unselected groups are held if solved
    frame_range=None,        # (first, last) in shot frames
    mode="free",             # free | nodal | fixed_position | nodal_offset
    solve_focal=False, solve_distortion=[], solve_lens_center=False, solve_rolling_shutter=False,
    refine=False,            # start from the current curves / point positions
    robust_loss="huber", max_iterations=50,
    # extras
    animated_focal=False, focal_smoothness=1.0,   # zoom: per-frame focal as the camera "focal" curve
    frames=None,             # solve only these shot frames, others held
    solve_points=True,       # False: resection only against points that have positions
    solve_stereo=False, stereo_rig=True, robust_scale_px=2.0, focal_search=True,
    outer_iterations=4, plate_sizes={})           # {camera_id: (w, h)} override
res = solve(project, opts, progress=lambda f, text: ..., cancel=lambda: False)
res.report.average_px, res.report.worst_px, res.report.frames_solved, res.report.params_solved
res.report.per_point[point_id], res.report.per_frame[camera_id][frame], res.report.messages
res.report.focal_mm["Lens 1"], res.report.extra["Cam.rs_readout"]       # solved scalars
session.batch("Solve", res.commands())

err = evaluate_error(project, opts)   # average px of the CURRENT values, no solve (parameter adjustment)
session.batch("Move pivot", convert_pivot(project, group_id, new_pos, new_rot_deg))
```

`SolveCancelled` is raised when `cancel()` returns True. `report.worst_px` is
the largest single-frame error; `average_px` the mean over all observations
(mocap and passive points included).

What `commands()` writes: camera `tx..rz` curves (unlocked, solved or derived:
nodal positions, stereo partner), camera `focal` curve (zoom), `Lens.focal_mm`
(static focal; unlocked camera `focal` curves on that lens are removed),
`Lens.center_offset`, `Lens.distortion` (SetData), `Camera.rs_readout`,
`Camera.interocular` / `convergence`, nodal pivot/offset in
`project.extra["solve"]["nodal"][camera_id] = {"pivot", "offset"}`, group
`tx..rz` curves for ticked channels, `Point.pos/solved/error_px` (SetResult),
`Point.errors[camera_id]` (SetData, per-frame px), mocap `pos_x/pos_y/pos_z`
point curves. Existing keys outside the solved frames are kept. Locked
channels are never written.

Other helpers: `survey.import_survey(project, path, unit, group_id, kind,
weight)`, `survey.find_outliers(project, px)`, `survey.find_frame_outliers`,
`survey.disable_commands(ids)` (points become passive),
`survey.disable_frames_commands`. `transforms.euler_to_matrix`,
`matrix_to_euler(near=)`, `unwrap_euler`, `camera_to_world`, `pivot_frame`,
`group_to_world`, `pivot_chain`, `convert_pivot_curves`.

Rotation order strings list the axes in application order (Maya): `"ZXY"`
rotates about Z first, then X, then Y, i.e. `R = Ry @ Rx @ Rz`.

## Panels, menu, hotkeys (Solving layout)

| Panel | Use |
| --- | --- |
| Solver | Camera motion mode, all / active camera, all / selected groups, frame range, "solve only" frame list (`5-8, 12`), what to solve (focal, zoom, lens centre, rolling shutter, stereo, points, distortion parameter names), robust loss, iterations, zoom smoothness. Solve / Refine / Cancel, progress bar, report. "Show solved points" draws each solved point's reprojection (green cross) and its deviation to the track (red line) in the viewport. |
| Outliers | Threshold, Find (points over it, worst first; clicking selects them), Disable selected / all (points become passive). |
| Constraints | Type + "Add from selection" (2 points distance with the current distance, 3+ plane, 2+ line; camera kinds use the active camera), table with name, on, value, weight, extra (`channel=rz`, `normal=0,1,0 offset=120`). Remove. |
| Survey | Group, unit and kind, Import CSV / OBJ, table with survey kind, x y z and weight per point. |

| Action | Hotkey |
| --- | --- |
| Solve > Solve | F5 |
| Solve > Refine solve | Shift+F5 |
| Solve > Solve current frame | Ctrl+F5 |
| Solve > Cancel solve | Alt+F5 |
| Solve > Find outliers | F8 |
| Solve > Disable outliers | Shift+F8 |
| Solve > Add constraint from selection | (none) |
| File > Import > Survey... | (none) |

A solve runs in a QThread on a deep copy of the project; the UI stays live and
the result lands as one undo step "Solve".

## Constraint and survey weights

Residuals are in pixel equivalents: a world distance d at the typical point
depth costs `d * fpx / depth` px. Constraint weight 1 multiplies that by 10
(`camera_height`, `camera_axis`, `camera_plane`, `distance`, `plane`, `line`);
`smooth` uses weight x 1 on second differences of the camera path. Approximate
survey: `survey_weight` x the same factor. Exact survey points are fixed.
`camera_axis` channel comes from `extra["channel"]`; `camera_plane` from
`extra["normal"]`, `extra["offset"]` (default value); `plane` may carry a fixed
`extra["normal"]`/`offset`, otherwise points are made coplanar with any plane.

## Tests and gate numbers

`.venv\Scripts\python.exe -m pytest -q` (73 tests). `tools\solve_gates.py`
prints the numbers, `tools\solve_bench.py [frames] [points]` times a long shot.

| Gate | Test | Measured |
| --- | --- | --- |
| P5 free move < 0.3 px, focal 0.5 % (start 34 mm, truth 40, noise 0.2 px) | test_phase5_gate | 0.235 px, focal 40.016 mm (0.04 %) |
| P5 nodal | test_phase5_gate | 0.229 px, focal 30.000 mm (< 0.01 %), centre fixed, relative rotations < 0.05 deg |
| P5 zoom (35 -> 55 mm animated) | test_phase5_gate | 0.241 px, focal per frame mean 0.022 %, max 0.19 % |
| P5 rolling shutter (readout 0.6 frame) | test_phase5_gate | 0.236 px (0.325 without the model), readout 0.6045, focal 0.04 % |
| P5 locked focal + locked tilt curve | test_phase5_gate | curve bit-identical, focal unchanged, < 0.3 px |
| P6 hinge angle < 0.05 deg (pivot on hinge, ry only) | test_phase6_gate | noise 0.1 px: max 0.035 deg, rms 0.013 deg (noise 0.2 px: max 0.070, rms 0.025) |
| P6 default pivot gives the same on-screen motion | test_phase6_gate | mean < 0.15 px apart |
| P6 convert_pivot keeps motion | test_phase6_gate | world transforms equal to 1e-9 at every key |
| P8 three cameras, witness 2 frames late, < 0.3 px each | test_phase8_gate | Main 0.242, W1 0.242, W2 0.239 px; a wrong offset gives > 1 px |
| P8 mocap 20 points within 1 mm | test_phase8_gate | noise 0.1 px: mean 0.031 cm, max 0.088 cm (noise 0.2 px: mean 0.062, max 0.176) |

Also tested: constraints (distance sets scale to 1e-3, height, axis, camera
plane, plane, line, smooth), exact/approximate survey, CSV/OBJ import with
units, robust loss vs gross outliers, outlier finder and disable, distortion
solved through the lens interface (test model), frame range, selected
frames, refine, cancel, purity, reference stills, stereo rig (interocular and
convergence recovered), witness solved against existing points, sync rate,
parenting chains, C++ vs NumPy agreement, the panels offscreen.

Timing: 60 frames x 80 points about 1.2 s; 300 frames x 200 points (36k
observations) about 15 s.

## Decisions

* Gate noise: Phase 5 at 0.2 px. The hinge and mocap gates are met at 0.1 px
  marker/feature noise; at 0.2 px they are noise limited (numbers above). The
  door starts at an oblique angle: a door seen face-on at the gauge frame has
  almost no observable hinge rotation, which shows up as a constant offset.
* Euler channels are the parameters (locks are trivial and curves stay
  continuous); near gimbal lock LM damping copes.
* Finite-difference Jacobians instead of analytic ones: one code path for every
  camera model, lens model, rig and rolling shutter; the block structure keeps
  them cheap. C++ covers projection and point blocks.
* Rolling-shutter time origin is the middle row (documented above).
* Lens centre offset is the principal point (mm, +y up) and is also passed to
  the lens model through `lens_context`.
* Stereo rig: the camera listed first is the master; the partner's pose is the
  master's times `T(interocular, 0, 0) @ Ry(convergence)` (positive = toe-in).
  The partner's curves are written for display and export.
* Mocap results are point curves `pos_x/pos_y/pos_z` in shot frames, plus
  `pos` = first frame.
* `Point.passive` is the "disable" of the outlier finder (still triangulated
  and reported, not used for the cameras).
* Plate size lookup (the schema has no plate size): `options.plate_sizes`,
  `project.extra["plate_size"][camera_id] = [w, h]`, camera `width`/`height`
  if added later, the footage's first frame, else 1920x1080 with a message.

## Known gaps

* Rolling shutter is modelled for camera motion only, not for moving objects.
* A child group is solved with its parents held (solve parents first).
* Stereo interocular/convergence are static; partners must share the master's
  shot frames.
* Nodal + zoom starts from the current focal (no per-frame focal search).
* Witness frames that land between shot frames (non-integer sync) are used for
  static points but skipped for objects and mocap.
* Animated distortion curves are held; solved distortion is static.
* A moving object seen by one camera has an arbitrary scale (physics): set it
  with survey or a distance constraint; otherwise a weak prior keeps the start.
* `convert_pivot` is exact at keys; between keys the re-expressed channels are
  interpolated by the curves.
* Position constraints on nodal cameras are ignored (positions are derived).
* `evaluate_error` rebuilds the problem each call (fast for typical shots, but
  not incremental).

## Shared-file changes

* `rexjaw/core/scene.py` (additive): `Camera.sync_rate` (float, default 1.0,
  shot frame = camera frame x sync_rate + frame_offset), `Camera.interocular`
  (default 6.5 scene units), `Camera.convergence` (degrees, default 0). Old
  projects load unchanged (missing attributes keep their defaults).
* No other shared file is changed. New extension modules only; C++ in
  `cpp/modules/solve/` (built by the existing CMake glob).
