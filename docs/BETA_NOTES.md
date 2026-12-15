# RexJaw Tracker artist beta: known limits

Read this before using the beta on a production shot.

## Not supported in this beta

- **Zoom shots without lens data.** Solving an animated focal from the tracks
  alone is not reliable: on QA's synthetic zoom the focal came out up to 38 %
  low, with the camera several metres off. When this happens the solver warns
  "zoom focal is poorly determined and cannot be trusted". Do not deliver such
  a camera. On the farm, `rexjaw solve` prints every warning to stderr, and
  `--fail-on-warning` makes such a solve exit 5. Set the focal curve from lens metadata and lock it, or add survey
  points or constraints.

## Known limits

- **Rolling shutter on a constant pan.** The readout time cannot be measured
  when the camera pans at a steady rate. The solver warns when the readout
  ends on its bound. Enter the readout from the camera's data sheet instead.
- **Tracker on a marker turning edge-on.** A point can keep tracking for a
  stretch after its marker turns away from the camera, drifting by 3 to 6 px.
  Review tracks and mark those frames invalid. The solver's outlier warnings
  usually flag them.

## How fields behave

- A field changes the project only when something was typed in it. Clicking into a
  field and out again leaves the solved value with all its decimals.
- What is typed counts even without Enter: before a save, the question about unsaved
  changes, a button or a hotkey, and when another object is selected.
- With several objects selected, a typed number goes to all of them, and of a position
  only the number that was typed. Enter in an untouched field gives all of them the
  value shown.
- The mouse wheel scrolls a panel. It turns a number only after a click into its field,
  and never a menu.
- The keyboard is with a view, or with the field you clicked. Changing the workspace,
  Hide Panes, and closing a panel or bringing another one of its tab group to the front
  give it back to the view, so the hotkeys work at once.
- Tab goes from field to field of a panel, past the menus and check boxes. Anywhere else
  it is Hide Panes.

## Before shipping beyond the beta

- Lens distortion uses RexJaw's own models, written from the published
  equations. Nothing from the Lens Distortion Plugin Kit (LDPK) is included, and
  the formulas have not been compared with it (see `docs/THIRD_PARTY.md`). Compare
  an undistorted plate with your other package before mixing the two on a shot.
- Exports to Maya (2022), Blender (4.2) and Nuke (15.0) are opened in the real
  application by `tests/test_phase10_dcc.py` (run it with `REXJAW_DCC_TESTS=1`):
  camera, focal length, points and the ST-map arrive as RexJaw has them. Houdini,
  Flame, FBX, USD, Alembic and After Effects files are only checked by reading
  them back; try one in your application before relying on it.
- RexJaw has been tested on one Windows 11 machine with an NVIDIA graphics card. The
  log of a session names the versions in use; send it along with a report.
