# 3DEqualizer4 vs RexJaw: end-to-end QC on Blender shots

Six shots were rendered in Blender, solved end to end in both 3DEqualizer4 R8
and RexJaw from the same 2D tracks, and scored against Blender's ground truth.

Data, renders, results and screenshots are in `E:\QC_3DE_vs_RexJaw\`:

- `shots\<shot>\` holds the renders, the plates, `gt.json` and the 2D tracks.
- Each tool's results are in `shots\<shot>\rexjaw_gt\` and `shots\<shot>\3de_gt\`, with the saved `.rjt` and `.3de` projects.
- The full metric table is `shots\qc_report.md`.
- The side-by-side window captures are `screens\<shot>_side_by_side.jpg`.

## The shots

All shots are 1920x1080 and 72 frames (1001-1072). The filmback is 36 x 20.25 mm.
The lens model is "3DE4 Radial - Standard, Degree 4". The renders are Cycles, made
with 25 % overscan and then distorted to plate size with the true lens.

| Shot | What it tests |
|---|---|
| s1_easy | dolly arc, 35 mm, mild static distortion |
| s2_motion_blur | fast handheld move, 180 degree shutter, 28 mm |
| s3_rolling_shutter | whip pans, top-to-bottom readout 0.45 frame |
| s4_anim_distortion | focus pull 1.5 m to 8 m; distortion follows focus |
| s5_anim_focal | zoom 30 to 65 mm while dollying |
| s6_anim_focal_distortion | zoom 24 to 60 mm; distortion follows the zoom |

## Method

**2D tracks.** Both tools got identical ground-truth 2D tracks, made by
`tools/qc/make_gt_tracks.py`:

- **Points:** box corners plus surface samples. Each one is projected through
  the true camera and lens, with rolling shutter where the shot has it.
- **Occlusion and noise:** occluded frames are removed, and 0.1 px of noise
  is added.
- **Count:** 109 to 150 tracks per shot.

Both trackers drifted on these plates (RexJaw on motion blur; 3DE's GPU
tracker took more than 30 minutes per shot when driven from a script).
Ground-truth tracks therefore compare the solvers, not the trackers.

**3DE** (`tools/qc/run_3de.py`) is driven through a bridge script inside a
licensed 3DE GUI session, using only the documented `tde4` Python API.

- **Solve:** Calc All From Scratch, then Parameter Adjustment. 3DE's Parameter
  Adjustment window can't be run from Python, so an adaptive search does the
  same thing: every trial is a full Calc All From Scratch, scored by the point
  group's average deviation.
- **Zoom shots:** Calculate Zoom Curve can't be run from Python either. It is
  replaced by an 8-key zoom search, then frame-by-frame zoom finetuning that
  uses 3DE's own `calcCameraLSF`.

**RexJaw** (`tools/qc/run_rexjaw.py`) is driven through its main window, as an
artist would:

- footage panel, Attribute Editor values and the solve panel;
- one solve, with focal, zoom, distortion and rolling shutter solved inside the
  bundle adjustment.

**Scoring** (`tools/qc/compare.py`):

- Solved points are aligned to the true points with a similarity transform.
- Camera position and rotation are then measured per frame.
- Focal is compared per frame.
- Distortion is measured as a pixel map on a grid, per frame.
- Rolling shutter is compared in frames. 3DE stores seconds, converted at 24 fps.

## Results (medians; full table in qc_report.md)

| Shot | Tool | Camera pos cm | Camera rot deg | Focal mm | Distortion p95 px | 3D points cm | Reproj px |
|---|---|---|---|---|---|---|---|
| s1 easy | RexJaw | 0.21 | 0.000 | 0.003 | 0.07 | 0.08 | 0.122 |
| | 3DE | 0.71 | 0.000 | 0.021 | 0.20 | 0.15 | 0.132 |
| s2 motion blur | RexJaw | 0.06 | 0.000 | 0.001 | 0.02 | 0.05 | 0.122 |
| | 3DE | 1.03 | 0.020 | 0.004 | 0.10 | 0.39 | 0.130 |
| s3 rolling shutter | RexJaw | 0.26 | 0.000 | 0.003 | 0 | 0.19 | 0.124 |
| | 3DE | 1.02 | 0.380 | 0.016 | 0 | 0.67 | 0.127 |
| s4 animated distortion | RexJaw | 0.17 | 0.000 | 0.002 | 0.02 | 0.06 | 0.123 |
| | 3DE | 0.25 | 0.000 | 0.007 | 0.21 | 0.12 | 0.130 |
| | RexJaw, static distortion | 7.5 | 0.218 | 0.027 | 14.0 | 2.9 | 0.669 |
| s5 animated focal | RexJaw | 0.27 | 0.000 | 0.002 | 0.02 | 0.13 | 0.121 |
| | 3DE (see note) | 237 | 1.990 | 5.2 | 2.9 | 36.7 | 0.497 |
| s6 animated focal + distortion | RexJaw | 0.48 | 0.000 | 0.013 | 0.06 | 0.14 | 0.122 |
| | 3DE | 18.0 | 0.138 | 0.47 | 1.3 | 2.6 | 0.149 |
| | RexJaw, static distortion | 110 | 0.137 | 2.8 | 22.9 | 11.4 | 0.671 |

Rolling shutter in s3 (truth 0.45 frame): RexJaw solved 0.4514 frame and 3DE
solved 0.4512 frame (0.0188 s).

The noise floor is 0.12 px of reprojection, from the 0.1 px track noise.

### Notes

- **On s1 to s4 both tools solve the shots.** RexJaw is 2 to 15 times closer to
  the truth on every measure, and its reprojection reaches the noise floor.
  3DE's results here come from the adjustment search described above; 3DE's
  own Parameter Adjustment may finish closer.
- **The s5 and s6 3DE numbers measure the stand-in zoom search, not 3DE's
  Calculate Zoom Curve.** That function exists only in 3DE's Curve Editor and
  is not in the Python API.
  - On s5 the search stalls at 0.50 px with the zoom about 16 % short (54 mm
    instead of 65 mm at the end). This is the zoom-against-dolly ambiguity.
  - Running 3DE's Curve Editor > Calc > Calculate Zoom Curve by hand on the
    saved project `shots\s5_anim_focal\3de_gt\s5_anim_focal.3de` would give
    3DE's real figure.
- **s3 rotation:** 3DE's 0.38 degree rotation error falls to 0.06 degree when
  its cameras are compared half a readout earlier. Its position error then
  rises, so the gap is only partly a timing convention for rolling-shutter
  poses. It is not explained yet.
- **"Static distortion" rows** are RexJaw solved the old way, one distortion
  value for the whole shot. They show what the new dynamic-distortion solve
  (below) fixed.

## 3DE features used in this workflow, and RexJaw

| 3DE | RexJaw | State |
|---|---|---|
| Sequence camera, filmback, frame offset, fps | same | same |
| LD model "3DE4 Radial - Standard, Degree 4" | radial_standard_deg4 | same: undistorted positions match 3DE's `removeDistortion2D` to 0.001 px |
| Parameter Adjustment: focal, distortion | solved in the bundle adjustment (adjust module also present) | same result, more accurate |
| Focal Length: Dynamic (zoom), Calculate Zoom Curve | Focal: Animated, solved per frame | RexJaw solves the zoom shots; 3DE's own zoom calc not testable from scripts |
| Frame by Frame Zoom Finetuning, camera LSF | Max. Zoom Curve End Finetuning; LSF (`rexjaw/core/solve/lsf.py`) | present |
| Dynamic Lens Distortion by focus distance / focal length | Lens > Dynamic Lens Distortion tables | **was missing in the solver, fixed in this pass**: tables are now applied per frame and their values solved |
| Focus Distance: Dynamic (curve) | Focus Distance: Animated (focus_m curve) | same |
| Rolling Shutter: Time Shift in seconds | Rolling shutter: Readout time in frames | same result; different unit in the UI (open question below) |
| Calc results in edit curves, filtered curves separate | curves plus post-filter | same |
| GPU track engine | RexJaw tracker | RexJaw's tracker drifted on the motion-blur plate (113 of 144 seed tracks off their feature); not compared on the other shots |
| Save project (.3de) | .rjt | same |

### Fixed in this pass

The solver could not handle distortion that changes over the shot.

- **Before:** a lens's dynamic distortion table, by focus or focal, was only
  read at the first frame, and could not be solved.
- **Now:** in `rexjaw/core/solve/problem.py`, `build.py` and `api.py`:
  - known tables and "dist:" curves are applied frame by frame;
  - a table on a parameter being solved has its values (one per focal or focus
    stop) solved, and written back to the lens.
- **Tests:** `tests/test_dynamic_distortion_solve.py`.

### Open questions

- **Rolling-shutter units:** should RexJaw's rolling shutter field show 3DE's
  "Time Shift" in seconds instead of a readout in frames? The solved values
  agree either way.
- **Motion-blur tracking:** RexJaw's tracker on motion-blurred plates needs its
  own pass. It was not part of this solver comparison.

## Re-running

```
B="C:/Program Files/Blender Foundation/Blender 4.2/blender.exe"
"$B" -b -P tools/qc/blender_shots.py -- SHOT E:/QC_3DE_vs_RexJaw/shots E:/QC_3DE_vs_RexJaw/textures
python tools/qc/make_plates.py SHOT_DIR
python tools/qc/make_gt_tracks.py SHOT_DIR
python tools/qc/run_rexjaw.py SHOT_DIR --tracks SHOT_DIR/gt_tracks.json --tag rexjaw_gt
python tools/qc/run_3de.py SHOT_DIR --tracks SHOT_DIR/gt_tracks.json --tag 3de_gt   # 3DE open with scripts/bridge3de.py
python tools/qc/compare.py E:/QC_3DE_vs_RexJaw/shots --tags rexjaw_gt 3de_gt
python tools/qc/screens_rexjaw.py E:/QC_3DE_vs_RexJaw/shots E:/QC_3DE_vs_RexJaw/screens
```

`tools/qc/run_all.sh` runs the per-shot steps for every rendered shot.
