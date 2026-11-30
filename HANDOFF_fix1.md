# Hand-off: fix round 1 (rigging, pipeline, tracking, lens, curves, 3D view)

Defects from `docs/QA_REPORT.md`. Tests: `tests/test_fix1.py` (rigging, pipeline, lens, hotkeys),
`tests/test_fix1_track.py` (tracking), and QA's `tests/qa/test_regressions.py::test_M1_*`, `test_M6_*`
(xfail marks removed). QA sweep entries removed from `tests/qa/conftest.py` KNOWN_DEFECTS: m10
(`dock.solve`), m14 (`dock.track_settings`, `dock.track_points`), M12 (`test_hotkeys_reach_their_action`).
No shared-core file and nothing under `rexjaw/core/solve/` was changed.

## Rigging

**M11 Parameter Adjustment depends on process completion order** (`rexjaw/core/adjust/search.py`)
* Cause: trials were stored in completion order, and `local_quadratic` cut the 12 nearest trials with an
  unstable `argsort` inside a group of equal grid distances, so the fit, the polish steps and the stall test
  changed with the order.
* Fix: each batch is stored in trial-index order; `local_quadratic` sorts its input by index and uses a stable
  argsort (ties broken by index); `best` / `ranked` break error ties by index.
* Test: `test_M11_local_quadratic_does_not_depend_on_trial_order`, `test_M11_best_breaks_ties_by_trial_index`.
* Numbers: `tools/qa_repro_phase7_order.py` before: index PASS (34.9486 mm), shuffle0 FAIL (34.6884 mm),
  shuffle2 FAIL (34.5741 mm). After: all 7 orders identical, focal 34.9459 mm, distortion 0.04025, 238 trials,
  gate PASS.

**M1 Solver panel splits distortion names on spaces** (`solve_panel.py`)
* Fix: `parse_distortion()` splits on commas / semicolons / new lines, matches names to the parameters of the
  lens models in use (case and spacing ignored; a space-separated run of known names is also understood) and
  keeps unknown text so the solver reports it. A "Distortion..." button next to the field opens a checklist
  built from `get_model(lens.model).params`.
* Test: QA `test_M1_solver_panel_accepts_distortion_names_with_spaces`, `test_M1_parse_distortion_names_with_spaces`
  (every parameter of every model round-trips).
* Before: "Distortion, Quartic Distortion" -> "no parameter 'Quartic'". After: both solved names reach `SolveOptions`.

**m10 "Solve only" with text raises** (`solve_panel.parse_frames`)
* Fix: non-numeric parts raise a readable ValueError, which `start()` shows in the panel status and log.
* Test: `test_m10_parse_frames_rejects_text`, `test_m10_solver_panel_reports_bad_solve_only`.

## Pipeline

**M6 verify reports 180 deg for equivalent Euler angles** (`readback.verify`)
* Fix: rotations compared as matrices (`rotation_angle_deg`, the angle between them).
* Test: QA `test_M6_verify_accepts_equivalent_euler_angles`, `test_M6_rotation_angle_between_matrices`.
* Numbers: channel error 180.0 -> 4e-10 (demo shot); QA zoom project Maya 6.7e-10.

**M7 Maya / Nuke verify 373 px on two-camera projects** (`readback.read_maya`, `read_nuke`, `verify`)
* Triage: the files are right, the readers were wrong. Each camera's film back is written correctly and the
  witness plate has its own size in the file (Nuke: the witness Read format feeding its ScanlineRender; Maya:
  the image plane coverage). The readers projected every camera at the root format / `defaultResolution`
  (the main plate). Blender and FBX already used per-camera sizes, hence their small errors.
* Fix: Nuke reader takes each camera's format from its ScanlineRender background; Maya reader from the camera's
  image plane coverage; with no per-camera size in the file (Maya without a plate) verify scales the projection
  to the camera's plate width about the centre (horizontal film fit, as Maya does).
* Test: `test_M7_verify_two_cameras_with_a_smaller_witness_plate[False/True]` (main 960x540, witness 720x404,
  offset -2, smaller film back; with and without plates).
* Numbers: synthetic two-camera scene Maya / Nuke 266.6 px -> 5.5e-9 / 3.1e-9 px; QA `two_camera+meta`
  project 373 px -> 2.5e-8 px (Maya and Nuke).

**m1 CLI solve options** (`rexjaw/cli.py`)
* Added `--animated-focal`, `--zoom-smoothness`, `--rolling-shutter`, `--lens-center`, `--stereo`,
  `--distortion "NAME, NAME"` (repeatable), `--loss`, `--max-iterations`, `--no-points`, mapped to `SolveOptions`
  (defaults equal the panel's). `docs/api/cli.md` regenerated.
* Test: `test_m1_cli_solve_options_reach_solve_options`.
* Note: `--animated-focal` without `--solve-focal` behaves as the solver does (M2, solver team).

**m3 FBX verify over 0.5 px** (`readback.verify`)
* Cause: not the 32-bit keys as such (channel error 1.5e-5). The 0.515 px came from solved points next to the
  camera plane (depth ~1 cm, projected at ~46,000 px), where the 32-bit rounding of the camera keys is magnified
  into pixels. Such points are not on the plate.
* Fix: verify compares only points in front of the camera inside the plate plus a half-plate margin (overscan).
  The 0.5 px limit is unchanged; the FBX writer still writes 32-bit keys (FBX has no double keys).
* Test: `test_m3_fbx_verify_ignores_points_off_the_plate` (2.87 px before, 1.7e-5 px after).
* Numbers: QA `two_camera` project FBX 0.515 -> 0.00084 px; `rolling_shutter` 0.030 -> 9.2e-5 px.

## Tracking

**M9 tracker keeps tracking a point that is gone (zoom)** (`rexjaw/core/track/matcher.py`) - partly fixed
* Cause of the 112 px: on the backward pass Point 24 (a dot on box C's -X face, a regular dot grid) slid onto
  the neighbouring dot between frames 1011 and 1007 with quality 0.79-0.86, above the 0.6 stop.
* Fix: a jump stop rule. Each match's distance from the predicted position is compared with the median of the
  last 8; a match more than 5x that median and more than 3 px away stops the run ("jumped N px from the
  predicted position"). Real features move smoothly, so the residual of a fast or shaky move stays near its
  recent values; the rule resets after hidden frames. Constants `JUMP_*` at the top of `matcher.py`.
* Tests: `test_M9_tracker_stops_on_a_sudden_jump`, `test_M9_smooth_fast_motion_does_not_trigger_the_jump_rule`;
  all Phase 3 tests pass and `tools/track_gate_report.py` is unchanged (gate 1 max 0.0503 px, all 1920 frames;
  gate 2 max 0.0634 px, 8000/8000 frames).
* Numbers (QA e2e zoom, 29 points, both ways): max error 111.98 -> 2.19 px, mean 0.97 -> 0.30 px, points over
  1 px median 1 -> 0. Handheld and moving-object results unchanged (max 2.57 / 4.51 px).
* Not fixed: the 47 "tracked where hidden" frames remain. They are Points 24-26 after frame 1032-1033, when
  box C's face turns past QA's 81 deg grazing cut-off. Projecting the true 3D points there gives 0.2-1 px error
  at the cut-off, rising to 3-6 px by frame 1048, with match quality still 0.92-0.97 and smooth motion, so
  neither quality nor the jump rule can tell. A foreshortening test (affine fit anisotropy) does not separate
  them from good ground points (0.56 vs 0.69 singular-value ratio). Options: a per-run scale-consistency check
  across points, or a "max foreshortening" setting; needs a design decision.

**m4 Points table sorts names as text** (`track_panels.py`)
* Fix: table cells sort text with `natural_key` ("Point 2" < "Point 10").
* Test: `test_m4_natural_sort_key`.

**m14 undo leaves empty `Project.extra["track"]` containers** (`rexjaw/core/track/data.py`, `SetTrackExtra`)
* Fix: `do()` records how many containers it created; `undo()` removes them again when they are empty.
* Test: `test_m14_undo_leaves_no_empty_track_containers` (four paths, undo / redo / undo, existing containers kept).

## Lens

**m15 no-op undo steps** (`rexjaw/core/lens/editing.reset_commands`, `library.apply_commands`)
* Fix: both emit only the commands that change something; an empty list adds no undo step (`LensEditor._batch`
  already skips empty batches).
* Test: `test_m15_lens_reset_and_identical_load_record_no_undo_step`.

## Hotkeys (M12, team part)

All defaults were listed first (73, from `DEFAULT_HOTKEYS` and every `default=` in the extensions). New defaults,
none used before and none Alt+letter:

| Action | Old | New |
| --- | --- | --- |
| `curves.isolate` Isolate Selected Channels | Alt+L | Ctrl+Shift+I |
| `curves.reduce` Reduce Keys (Preview) | Alt+R | Ctrl+Shift+D |
| `track.stop` Stop Tracking | Alt+T | Ctrl+. |
| `view3d.flicker` Flicker | Alt+F | Shift+F |
| `view3d.project_plate` Project plate | Alt+P | Shift+P |

Updated: `curves_panels.py`, `channel_tree.py` (tooltip), `track_main.py` (message), `view3d_lineup.py`,
`HANDOFF_curves.md`, `HANDOFF_track.md`, `HANDOFF_view3d.md`. Remaining Alt+letter defaults (Alt+B, Alt+G,
Alt+M) do not collide with a menu mnemonic. The team key pools in `tests/test_phase3_ui.py` and
`tests/test_phase4_graph_ui.py` now list the new keys. Test: `test_M12_no_default_hotkey_is_alt_plus_a_menu_mnemonic`
and QA's `test_hotkeys_reach_their_action` (no longer xfail).

## Also

`HANDOFF_pipeline.md` (new): the pipeline area's features, dialogs, CLI and formats.
