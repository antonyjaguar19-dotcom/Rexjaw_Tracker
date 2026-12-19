# RexJaw Tracker artist beta: known limits

Read this before using the beta on a production shot.

## Not supported in this beta

- **Zoom shots without lens data, with few or noisy tracks.** With many good tracks an
  animated focal now solves well (0.3 cm camera error on two computer-made zooms). With few
  points or tracks noisier than about 0.3 px it is still loose: the focal can come out far
  off and the camera with it. The solver then warns "zoom focal is poorly determined and
  cannot be trusted", and Check Shot says when the focal length is loosely held. Do not
  deliver such a camera. On the farm, `rexjaw solve` prints every warning to stderr, and
  `--fail-on-warning` makes such a solve exit 5. Set the focal curve from lens metadata and
  lock it, or add survey points or constraints.

## Known limits

- **Rolling shutter on a constant pan.** The readout time cannot be measured
  when the camera pans at a steady rate. The solver warns when the readout
  ends on its bound. Enter the readout from the camera's data sheet instead.
- **Tracker on a marker turning edge-on.** A point can keep tracking for a
  stretch after its marker turns away from the camera, drifting by 3 to 6 px.
  Review tracks and mark those frames invalid. The solver's outlier warnings
  usually flag them.
- **New tracker on real footage.** The tracker for blur and fast pans (Track menu, New
  Tracker, on by default) was developed on six computer-made shots and tried on one real
  one. If it does worse than the old one on a shot, untick it and say which shot.
- **Distant points.** A point seen from less than 1 degree apart is kept and listed as "weak
  depth": its direction is good, its distance is not. Do not place geometry on it.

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

- Lens distortion uses RexJaw's own models; nothing from the Lens Distortion
  Plugin Kit (LDPK) is included. All six models were compared with the real
  LD_3DE4 nodes in Nuke 15.0 and give the same positions to about 0.0001 px, both
  directions, also with pixel aspect and lens centre offset
  (`tests/test_lens_ld_nodes.py`, `tests/test_phase10_dcc.py`). Past the radius
  where an extreme lens folds over itself there is no answer: RexJaw leaves it
  empty, the nodes give some point.
- Before 17 December 2026 the fisheye and the three anamorphic models did not
  match the nodes. Calibrate or solve lenses of those models made before that
  again. Values typed in or imported from 3DE are right as they are.
- 3DE models RexJaw does not have: Brown-Conrady, Anamorphic Rescaled Degree 6, the
  stabilizer and homomorphic models, and the four other fisheyes. A scene import
  names them and brings the lens in without distortion.
- Exports to Maya (2022), Blender (4.2) and Nuke (15.0) are opened in the real
  application by `tests/test_phase10_dcc.py` (run it with `REXJAW_DCC_TESTS=1`):
  camera, focal length, points and the ST-map arrive as RexJaw has them. Houdini,
  Flame, FBX, USD, Alembic and After Effects files are only checked by reading
  them back; try one in your application before relying on it.
- RexJaw has been tested on one Windows 11 machine with an NVIDIA graphics card. The
  log of a session names the versions in use; send it along with a report.
