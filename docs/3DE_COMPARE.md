# Checking RexJaw against a 3DEqualizer solve

Use this to open a shot that was solved in 3DEqualizer, then find out whether
RexJaw (a) reads the scene exactly as 3DE does and (b) arrives at the same
solve.

RexJaw does not read 3DE's own `.3de` project files. That format is private
and undocumented. Instead, a script runs inside 3DE and writes the scene to an
open JSON file through 3DE's public `tde4` Python API.

## Workflow

1. **RexJaw > Import > Save 3DE Export Script...** saves
   `export_scene_for_rexjaw.py`. The same file is in the repository at
   `rexjaw/core/tde/tde4_export_scene.py`.
2. In **3DEqualizer4**, open the solved project and run the script. You can run
   it from the Python console, or copy it to your 3DE scripts folder, where it
   appears as *Export Scene for RexJaw...*. It writes `<project>.3de.json`.
3. In RexJaw: **RexJaw > Import > 3DEqualizer Scene...** and pick that JSON.
   This opens a new project, and the *3DEqualizer comparison* window shows the
   **import check**.
4. Solve in RexJaw (**Calc**). Then use **Calc > Compare with 3DEqualizer...**
   (or **Compare Now** in the window).
5. **Calc > Restore 3DEqualizer Solve** puts 3DE's result back. It is one undo
   step.

## What is imported

| From 3DE | In RexJaw |
| --- | --- |
| cameras: footage path, frame range (start, end, step), plate size, fps, type | Camera |
| solved camera pose per frame, focal per frame (zoom) | camera `tx ty tz rx ry rz` curves (ZXY), `focal` curve when it changes |
| lenses: model, parameters, filmback, pixel aspect, lens centre, focus | Lens (`center_offset`, `focal_mm`, `focus_m`), plus Camera filmback and pixel aspect |
| dynamic distortion (parameters per frame) | `dist:<parameter>` curves on the lens |
| camera and object point groups | PointGroup; object motion as group curves, pivot at the origin |
| points: name, 2D tracks per camera (keyframes kept), survey (exact / approx), calc mode, calculated 3D | Point (`survey`, `survey_pos`, `pos`, `solved`, `passive`), Track2D in plate pixels |
| 3DE's deviation of each point | `error_px` and the per-frame error curves, so the deviation browser shows 3DE's numbers |
| 3D models: the file if RexJaw can read it, otherwise 3DE's vertices and faces (written to `<name>_3de_models/*.obj`), with their placement | Mesh, attached to its object group |

Unit and frame conversions:

- cm stay cm.
- Focal, filmback and lens centre go from cm to mm. Focus goes from cm to m.
- 3DE unit coordinates (origin bottom-left) become plate pixels (origin
  top-left).
- 3DE frame `f` becomes plate frame `start + (f - 1) * step`.

The 3DE solve itself is stored unchanged in the project (`extra["tde_reference"]`)
and is saved with it.

## The import check (before solving anything)

The export script also saves the numbers 3DE computes itself. RexJaw then runs
its own maths on 3DE's solve and compares:

| Check | Compares | Tests |
| --- | --- | --- |
| lens | 3DE `removeDistortion2D` on a 17 x 11 grid vs RexJaw `undistort` | the lens model alone |
| pinhole backprojection | 3DE `calcPointBackProjection2D(..., 0)` vs RexJaw pinhole projection | pose, focal, filmback, pixel aspect, lens centre |
| distorted backprojection | 3DE `calcPointBackProjection2D(..., 1)` vs RexJaw projection | all of the above, plus the lens |
| deviation | 3DE's own deviation vs the deviation RexJaw measures for 3DE's solve | |

**OK** means at most 0.01 px. A failing lens check with a passing pinhole check
points at a lens model difference. See `HANDOFF_lens.md`, "Where my models may
differ": the models have not yet been verified against LDPK, and this check is
the way to verify them.

The importer does not assume how 3DE hands out a rotation (rows or columns), or
whether an object group's pose is in world space or relative to the camera. It
tries each reading and keeps the one that reproduces 3DE's pinhole
backprojection. The choice is printed in the report. If the file has no
backprojections, it uses the readings as given and marks them "unverified".

## The solve comparison (after Calc)

A solve is only fixed up to its gauge: position, orientation, and also scale
when there is no survey. The RexJaw solve is therefore aligned onto 3DE's
first, with a similarity fit on camera centres and camera-group points. Both
aligned and raw numbers are shown:

- the alignment that was needed (scale, rotation, shift)
- deviation: the RexJaw solve, 3DE's solve measured by RexJaw, and 3DE's solve
  as 3DE measured it
- per camera: position (rms, max, % of scene size, worst frame), rotation and
  focal differences
- 3D points: aligned rms and max, the largest differences, and points that 3DE
  solved but RexJaw did not
- object groups: compared in camera space, so the alignment does not affect them
- lens parameters, side by side

The verdict is **SAME RESULT** when all of these hold:

- positions within 0.1% of the scene size
- rotations within 0.1°
- focal within 0.1%
- RexJaw's deviation no more than 0.05 px worse than 3DE's

Otherwise the verdict is **DIFFERENT**, followed by a list of the differences.
The tolerances are `compare.TOL`.

## Limits

- **The export script has not been run inside 3DEqualizer.** It was written
  from the public tde4 documentation and tested against a stand-in module
  (`tests/tde_fake.py`). Every tde4 call is guarded: a missing or renamed
  function is listed under *Problems* rather than stopping the export, and the
  JSON keeps the list of tde4 functions found (`api`). Send that JSON if
  something is missing. The 3D model calls (`get3DModelVertex`, faces) and
  `getPointWeight` are the least certain.
- An object group seen by several cameras keeps the motion from one of them.
- If dynamic distortion is shared by several cameras, the curves come from the
  first camera.
- 3DE's lineup survey mode and other survey modes are imported as free.
- Lens models other than the six 3DE4 models RexJaw implements are imported
  without distortion. The problem list names them.

## Note on exports made with script 1.0

3DE 7.1 has `isPointCalculated3D` (not `getPointCalculated3D`) and a two-argument `get3DModelRotationScale3D`, and its lens parameter types were filtered out by script 1.0, so those exports had no calculated points and no lens values. The importer works around the point flag for such files, but save the export script again (File > Save 3DE Export Script) and re-export from 3DE to get the lens values and 3DE's backprojections. A comparison now says NOT COMPARED instead of SAME RESULT when nothing could be compared or when the project still holds 3DE's solve unchanged (solve with Calc first).
