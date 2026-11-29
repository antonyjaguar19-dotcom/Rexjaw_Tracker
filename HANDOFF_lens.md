# Hand-off: Phase 2, lens and optics (branch `team/lens`)

## Summary

All six lens models in `scene.LENS_MODELS` are implemented twice: in NumPy as
the reference and in C++ (`rexjaw._lens`, GIL released, OpenMP). Lenses can be
static, animated or dynamic. They can be calibrated from a checkerboard chart
or from straight lines, and loaded from lens metadata. The 2D viewport shows
the undistorted plate live on the GPU, and STMaps export to EXR.

**LDPK is not vendored.** The tech lead allowed it mid-task. I found the
official page and archive URL, but this machine's tool permission policy
refused the archive download. Following condition 1 of that instruction, our
own implementation is the main path. The backend switch is in place for when
LDPK can be added; see `docs/THIRD_PARTY.md`.

## Gate numbers (`tools/lens_gate_report.py`)

| Gate | Requirement | Result |
| --- | --- | --- |
| 1. Round trip distort/undistort over the frame, every model, both backends | < 0.001 px | max **2.4e-10 px** (4K radial, 1080p fisheye, 2:1 anamorphic) |
| 2. Synthetic chart through a known lens (radial deg 4, 2 frames, focal solved from a wrong 28 mm start) | < 0.2 px | residual **0.069 px RMS** (0.22 px max, OpenCV corner noise is about 0.07 px RMS); focal **20.0008 mm** (true 20); calibrated vs true lens over the whole frame 0.014 px mean, **0.140 px max** |
| 3. STMap EXR vs model, at pixel centres | < 0.01 px | max **0.0003 px** (undistort and redistort, every model); bilinear lookups between centres also < 0.01 px (test) |

GPU check on real hardware (`tools/lens_check_warp_gl.py`): the GPU warp
matches `distort()` to 1.79 px max. That is within 8-bit framebuffer
quantisation (3 px at that test size), and outside-plate areas draw black.
**PASS.**

Tests: `tests/test_phase2_models.py`, `test_phase2_calibration.py`,
`test_phase2_stmap.py`, `test_phase2_ui.py`, with shared values in
`tests/lens_fixtures.py`. Full suite: 87 passed.

**We cannot run third-party Nuke nodes here.** The STMap orientation follows
the common convention (below), but it has not been checked inside Nuke or any
other compositor.

## Models (`rexjaw/core/lens/models.py`)

| Key | Parameters (names and order follow LDPK naming) |
| --- | --- |
| `classic` | Distortion, Anamorphic Squeeze, Curvature X, Curvature Y, Quartic Distortion |
| `radial_standard_deg4` | Distortion - Degree 2, U - Degree 2, V - Degree 2, Quartic Distortion - Degree 4, U - Degree 4, V - Degree 4, Phi - Cylindric Direction, B - Cylindric Bending |
| `radial_fisheye_deg8` | Distortion - Degree 2, Quartic Distortion - Degree 4, Degree 6, Degree 8 |
| `anamorphic_standard_deg4` | Cx02/Cy02/Cx22/Cy22 - Degree 2, Cx04/Cy04/Cx24/Cy24/Cx44/Cy44 - Degree 4, Lens Rotation, Squeeze-X, Squeeze-Y |
| `anamorphic_deg6` | the deg 4 set, plus Cx06/Cy06/Cx26/Cy26/Cx46/Cy46/Cx66/Cy66 - Degree 6, Lens Rotation, Squeeze-X, Squeeze-Y |
| `anamorphic_rescaled_deg4` | the standard deg 4 set, plus Rescale |

Conventions shared by every model:

- Coordinates are diagonally normalised: origin at the plate centre plus
  `Lens.center_offset` (mm, x right, **y up**), in filmback mm divided by half
  the filmback diagonal. The filmback height is the one implied by the plate:
  `H * fb_w / (W * pixel_aspect)`, which matches the pixel-focal rule in
  `CONVENTIONS.md`.
- The polynomial maps **plate to ideal** (distorted to undistorted).
  `undistort` evaluates it directly. `distort` inverts it with a damped 2D
  Newton iteration (tolerance 1e-13 normalised, about 1e-10 px), starting
  inside the model's domain.
- Points with no inverse come back as NaN: beyond the fold of a strong
  pincushion lens, or beyond 90 degrees on a fisheye.
- Sign: a **positive** degree-2 term is barrel distortion (the undistorted
  image is bigger and gets overscan). Negative is pincushion.
- The parameter keys in `Lens.distortion` and the `dist:<param>` curve names
  are the full names (for example `dist:Distortion - Degree 2`).
- `Lens.squeeze` is not used by any model, because the models carry their own
  squeeze parameters.

Formulas, all written from published descriptions:

- **classic:** the mixed quadratic/quartic radial form with squeeze and x/y
  curvature terms.
- **radial deg 4:** Brown-Conrady radial (r², r⁴) plus decentering
  (U, V at degree 2 and r²-scaled at degree 4), then a cylindric
  stretch along direction phi by sqrt(1+b).
- **fisheye deg 8:** an even polynomial in the fisheye image, then equisolid to
  rectilinear with the focal: `r_u = f tan(2 asin(r_e / 2f))`.
- **anamorphic:** separate x and y series in r^m cos(lφ), in lens axes rotated
  by Lens Rotation, then rotated back and scaled by Squeeze-X/Y. Rescale
  multiplies the result.

### Where my models may differ from the industry models of the same name

These were not verified against LDPK, because the source could not be
downloaded:

1. **Classic:** I am confident about the mixed-term layout. I am not sure the
   squeeze enters exactly as `/sq` on the x terms only.
2. **Radial deg 4:** I am unsure whether the cylindric correction is applied
   before or after radial/decentering, and about its exact matrix. The
   degree-4 decentering form is a reasonable reading, not a checked one.
3. **Fisheye:** I am unsure of the order (polynomial in the fisheye image, then
   projection).
4. **Anamorphic:** I am unsure about the placement of the squeeze (filmback
   axes, after rotating back) and the direction of Lens Rotation.
5. **Rescaled:** I implemented Rescale as a uniform scale of the undistorted
   result. The industry model may rescale the input coordinates instead.
6. **Parameter order:** it matches the names as I know them from lens exports,
   but I have not checked it against the source.
7. **Default ranges** are my own. Lens Rotation is ±10° and squeeze is
   0.5 to 2; widen them if production needs more.

When LDPK is vendored, `test_cpp_matches_numpy` becomes the template for an
LDPK-vs-native comparison. Any model that disagrees should be corrected to
match LDPK.

## Backends (`rexjaw/core/lens/backend.py`)

`REXJAW_LENS_BACKEND` selects the implementation:

- `ldpk`: the default when `rexjaw._lens.HAS_LDPK` is true. Today it falls
  back to native with one log warning.
- `native`: the C++ module, or NumPy if it is missing.
- `numpy`: forces the NumPy implementation.

The C++ entry points already take a `use_ldpk` flag, so wiring LDPK in later
is confined to `cpp/modules/lens/`. The steps are in `docs/THIRD_PARTY.md`.

## Dynamic distortion (`rexjaw/core/lens/dynamic.py`)

`Lens.dynamic[param]` is a JSON table with `by` set to `focal`, `focus` or
`focal_focus` (a 2D grid). Interpolation is monotone cubic (C1, no overshoot)
and holds the end values outside the measured range.

`lens_params(lens, frame, camera=None)` takes each parameter from the first
source that has it:

1. a `dist:` curve
2. the dynamic table, looked up at that frame's focal and focus
3. the static value
4. the model default

Focal comes from the camera `focal` curve, then the lens `focal_mm` curve,
then the static value (`focal_at`). `lens_context` now uses the same rule.

## Using it

### Lens menu

| Item | Hotkey | What it does |
| --- | --- | --- |
| Lens Editor | F7 | Opens the Lens Editor panel |
| Save Lens to Library... / Load Lens from Library... | | Library actions on the edited lens |
| Export Lens File... / Import Lens File... | | Lens files anywhere on disk |
| Lens Calibration | | Opens the Lens Calibration panel |
| Draw Straight Lines | Alt+F7 | Toggles the straight-line tool in the viewport |
| Show Undistorted Plate | Shift+F7 | Also in the View menu |
| Show Distortion Grid | Ctrl+F7 | Also in the View menu |
| Lens STMaps (EXR)... | | Also under File > Export |

**File > Import > Lens Metadata (CSV/JSON)...** imports focal, focus and iris
curves onto the active camera's lens, as one undo step. It asks for the focus
unit when the column name does not give one. Column names are matched
loosely, for example `Frame`, `Focal Length`, `Focus (ft)`, `focus_mm`,
`T-Stop`.

### Lens Editor panel

- **Lens** picks the lens; it follows the active camera's lens by default.
  **Distortion model** changes the model and keeps the parameters the new
  model shares.
- **Focal length / Focus distance** edit the static values. They are
  read-only while the value is animated.
- One row per parameter:
  - **Value:** a spin box limited to the parameter's range, which is also
    shown in the **Range** column.
  - **Mode:** Static, Animated or Dynamic.
    - Animated: editing sets a key at the current frame on `dist:<param>`.
    - Dynamic: you choose focal, focus or both; editing sets or adds the
      table entry at the current focal/focus.
  - **Table...:** edits the lookup table (add stop, add focus stop, remove,
    add current).
- **Reset All to Defaults** clears static, dynamic and animated values.
- **Lens library:**
  - Save to Library... writes `<config>/lenses/<name>.json`.
  - Load from Library...
  - Export Lens File... / Import Lens File... read and write anywhere on
    disk; you can share these files with other artists.
  - Open Library Folder.
  - Lens files record the filmback and pixel aspect. A mismatch on load is
    logged as a warning.

### Lens Calibration panel

- **Parameters to solve:** a check list shared by both methods. Defaults are
  the main radial and decentering terms.
- **Grid chart:**
  1. Set the inner corner count (columns x rows).
  2. Use **Add Current Frame** for each frame showing the chart.
  3. **Detect Chart** marks the corners in green on the viewport.
  4. **Calibrate from Chart** solves the checked parameters, plus the focal
     when "Also solve the focal length" is ticked (the chart must be at an
     angle for this).
  - The result is written as one undo step. The panel reports RMS, max and
    per-frame residuals, and the viewport draws residual vectors in red,
    magnified 20 times.
- **Straight lines:**
  1. Toggle **Draw Lines** (or Alt+F7).
  2. Click points along an edge that is straight in reality. Double-click,
     Enter or right-click ends the line; Backspace removes a point; Esc
     cancels it.
  3. **Straighten Lines** solves the checked parameters and lists the
     residual of each line.
  - Lines are saved with the project in
    `Project.extra["lens_lines"][lens_id]`, so they can be undone.
  - The tool works in the undistorted view too, because points are mapped
    back to plate pixels.

### Undistorted view and grid

The undistorted plate is drawn through an RG32F warp texture on the GPU.
It covers the automatic overscan box: the smallest box, centred on the plate,
that holds the whole undistorted plate. A dashed line shows where the plate
edge lands. The warp is rebuilt when the parameters or the frame's values
change.

The distortion grid shows straight lines of the ideal image bent onto the
plate. In the undistorted view, it shows the plate's pixel grid bent instead.

### STMaps

The export dialog has these options:

- folder and base name
- current frame or the camera's frame range
- an undistort map and/or a redistort map
- overscan (on by default)

Files are named `<base>_undistort.####.exr` and `<base>_redistort.####.exr`.
They are 32-bit float EXR with only the channels R and G, ZIP-compressed, and
carry `rexjaw/*` metadata (model, overscan box, plate size). A sequence uses
one overscan box (the union over all frames), so every frame has the same
size.

**Orientation:**

- Each output pixel stores R = s = x_src / W_src and G = t = 1 - y_src / H_src.
- s and t are normalised with the origin at the **bottom-left** of the
  source image, sampled at output pixel centres.
- The undistort map's output is the undistorted image including overscan, and
  its source is the plate.
- The redistort map's output is the plate, and its source is the undistorted
  image *with overscan*.
- Invalid pixels are (-1, -1).

## Decisions

- The polynomial runs from plate to ideal, as in the industry models, so
  values typed in from other packages behave the same. Distorting is the
  iterative direction.
- The filmback height comes from the width, pixel aspect and plate size. The
  stored `filmback[1]` is ignored by the lens maths, which avoids two
  inconsistent heights.
- The lens centre offset is in mm with y up, as other matchmove packages use it.
  It also acts as the principal point in chart calibration.
- Chart calibration minimises residuals in ideal pixels, which is fast and
  smooth, and reports them in plate pixels, which is what the artist sees.
- Calibration and straightening write results straight into the lens as one
  undo step, rather than through a separate Apply button.
- Iris from lens metadata is stored as an `iris` curve on the Lens. This adds
  a channel name to the conventions; please confirm.
- The lens UI is two panels: Lens Editor and Lens Calibration.

## Shared-file changes (all additive)

- `rexjaw/core/scene.py`: `Lens.dynamic: dict` field, serialised in
  `Project.to_dict/from_dict` (deep copy), plus `import copy`. The schema
  version is unchanged; older files load with an empty dict.
- `rexjaw/ui/viewport.py`:
  - `set_warp(map_or_None, rect, plate_to_view, view_to_plate)`,
    `plate_to_view(xy)`, `view_to_plate(xy)`, and the `warp` /
    `warp_rect` attributes.
  - The shader samples the plate through an optional `warp` texture (unit 2,
    `use_warp`).
  - The pixel readout maps through the warp.
  - No behaviour changes when no warp is set.
  - **Other teams:** overlays and tools that draw or pick in plate pixels
    should map through `viewport.plate_to_view` / `view_to_plate`, so they line
    up in the undistorted view. Both are the identity when no warp is set.
- `requirements.txt`: added `scipy>=1.11` and `opencv-python-headless>=4.8`.
  Both were already in the venv but not listed.
- `docs/THIRD_PARTY.md`: new. It records the LDPK version, URL, date checked,
  that nothing is vendored, the permission status ("verbal approval from
  Science-D-Visions reported by the product owner on 29 Nov 2026; written
  confirmation pending"), and how to vendor it later.
- `rexjaw/core/lens/__init__.py`: this is my own area, but other teams use it.
  - `ParamSpec` gained `unit` and `decimals`.
  - New `focal_at()`.
  - `lens_params()` gained an optional `camera` argument and returns model
    defaults for parameters that have no value.

## New dependencies

- Python: scipy (least squares) and OpenCV (checkerboard detection). Both were
  already installed.
- C++: none. `rexjaw._lens` is built automatically from `cpp/modules/lens/`.
- LDPK: not vendored (see above).

## Known gaps

- **LDPK:** not vendored, and the formulas are not verified against it. See
  "Where my models may differ".
- **Compositor check:** the STMaps have not been tried in Nuke or another
  compositor.
- **Chart calibration:**
  - Checkerboards only (no circle or dot grids).
  - The lens centre offset is not solved.
  - Detection runs on the full-resolution frame, which is slow on 6K plates.
- **Focal-only lens:** the focal can only be solved with a tilted chart, not
  from straight lines.
- **Dynamic tables:**
  - Focus is interpolated in metres, not in 1/distance.
  - Tables cannot be imported from CSV.
- **Undistorted view with an animated lens:** the overscan box changes per
  frame, so the view size can move slightly.
- **Tools from other teams:** existing overlays (tracks, from Phase 3 and
  later) need to adopt `plate_to_view` to line up in the undistorted view.
- **Import/export:** there is no import/export of other packages' lens files
  (3DE `.txt` and similar). The parameter names already match, so it should be
  small to add.
- **Rolling shutter:** it stays a camera attribute for the solver and is not
  part of the lens maths.
