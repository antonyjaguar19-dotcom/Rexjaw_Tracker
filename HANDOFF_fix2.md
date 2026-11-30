# Hand-off: fix round 2 (B1, N1, M3, m6)

Open items from the "Re-test after fix round 1" section of `docs/QA_REPORT.md`. Tests:
`tests/test_fix_round2.py` (N1) and QA's `tests/qa/test_regressions.py::test_B1*`. Removed from
`tests/qa/conftest.py` KNOWN_DEFECTS: B1 (`test_action[file.import_footage]`,
`test_dock_controls[dock.footage]`) and m6 (`test_window_fits_1080p`). `HANGS` / `HANG_BUTTONS` in
`tests/qa/test_ui_sweep.py` are now empty, so the sweep runs Import Footage and Browse... for real.

## B1: footage change while frames load (blocker)

Fixed in `f65d1af` (shared core: `frame_cache.py`, `main_window.py`).
* Cause: `cancel_pending()` cancelled futures while they were still in `_pending`. `Future.cancel()` ran
  the main window's done-callback, `_show_frame()` called `request()`, got the same cancelled future
  back, attached a callback that ran at once, and so on until the stack overflowed.
* Fix: `request()` never hands back a cancelled future, and the main window ignores cancelled loads.
* Check: `QA_RUN_HANGS=1 pytest tests/qa/test_ui_sweep.py -k import_footage` crashed 6 of 8 runs
  before. After: 8 of 8 runs pass (import footage, Footage Browse..., window size).

## N1: Blender export of an animated object group (11,300 px)

`rexjaw/core/solve/transforms.py` (`_decompose`, `matrix_to_euler`, `unwrap_euler`).
* Cause: not the Blender exporter. The object group's frame 1001 is its rest pose, which after the
  Y-up to Z-up turn is exactly 90 deg about X: gimbal lock for ZXY. Its -1 entry came out as
  -0.9999999999999999, and `arcsin` made that cos(mid) = 1.5e-8, above the 1e-10 lock threshold.
  The first and last angles were then read from 1e-17 noise in two independent `arctan2` calls,
  giving angles that rebuild a matrix 180 deg off. Maya, Nuke and FBX were not hit because their
  Y-up rest pose is the identity, far from lock.
* Fix: the middle angle is `arctan2(s R_ik, hypot(R_ii, R_ij))`. The last angle is read from what is left
  after removing the first two (`R @ inv(R_mid R_first)`), so the three angles always rebuild R,
  locked or not. At lock (cos < 1e-9) the free first angle takes the `near` value when one is given.
  `unwrap_euler` now starts at the first frame clear of lock and walks back to earlier locked frames,
  so a locked first frame continues the curve instead of jumping. The solver uses the same module,
  and its gates did not change (see the suite run).
* Tests: `test_N1_qa_moving_object_rest_pose` (QA's exact matrix; fails on the old code),
  `test_N1_euler_exact_gimbal_lock_rebuilds_matrix` and `test_N1_unwrap_starts_continuous_from_a_locked_frame`
  (all six orders), `test_N1_blender_object_group_round_trip`.
* Numbers on QA's moving_object (`tools/qa_e2e.py moving_object`, re-solved): Blender verify before
  11,300 px (CLI exit 5), after 2.2e-07 px (exit 0). Maya 8.1e-09 px, Nuke 8.4e-09 px, FBX 4.8e-05 px.
* Real Blender 4.2 (background, `--factory-startup`): the exported script was run, and the world
  positions of the six object-group empties were read on every frame and compared with the scene.
  Old export: 0.818 m off at frame 1001 (exact on the other frames). New export: at most 2.0e-07 m
  over all 48 frames.

## M3: zoom warning understated the error

`rexjaw/core/solve/pipeline.py::_zoom_level`. The solver itself is unchanged: zoom from tracks alone is
still unreliable. The warning now says the focal "cannot be trusted", that the error can be tens of
percent with the camera off to match, and "Do not deliver this camera". It lists what to do: set the
focal curve from lens metadata and lock it, add survey or constraints, or track more points spread
across the frame and in depth. The new `docs/BETA_NOTES.md` lists zoom shots without lens data as
not supported in the beta, together with M9, m9 and the pending LDPK written confirmation.

## m6: Points panel clipped; window too wide

* Points panel (`track_panels.py`): the set buttons and the "Selected points" actions are now grids of
  at most three columns. The value boxes have explicit small minimums, because their ±10,000,000
  ranges and prefixes asked for about 260 px each.
* Footage panel: the camera label wraps, and the layer, colour space, display and view combos shrink
  to 14 characters. The drop-downs still show full OCIO names.
* Playback bar: the In and Out boxes have the same minimum width as the frame box.
* Real Windows font metrics: Points panel minimum width 592 -> 309 px (the left dock is 320 px), Footage
  panel 337 -> 280, central widget 949 -> 857. With offscreen metrics, the window minimum in the Tracking
  layout went from 2037 to 1721 px (Solving 1523, Lineup 1489), so `test_window_fits_1080p` passes.

## Fix round 3 (after QA's re-test of round 2)

QA's verdict on round 2 was NOT APPROVED, with one blocker (B1, a third form) and two minors.

**B1c: a finished load left in `_pending`** (`frame_cache.py`, `main_window.py`)
* Cause: `cancel_pending()` pops every pending load, then cancels outside the lock, and puts back any it
  cannot cancel. A load that finished in between cannot be cancelled either, so it went back in already
  done, and nothing ever removed it. Once its frame left the cache (footage change, undo, eviction),
  `request()` handed back that finished future, its callback ran at once and re-entered `_show_frame`,
  and the stack overflowed.
* Fix: `request()` hands back a pending load only while it is not done. `cancel_pending()` puts back only
  loads still running. The frame-ready signal is a queued connection, so `_show_frame` can never re-enter
  itself through a callback.
* Tests: QA's `test_B1c_finished_load_is_not_left_pending` (strict xfail removed, passes). QA's stress tool
  `tools/qa_b1_stress.py` (60 footage changes per run): 10 of 10 runs survive. As a control, the same tool
  on the old code ended abnormally in 2 of 6 runs here (QA saw 4 of 9).

**N2: CLI solve did not print its warnings** (`cli.py::cmd_solve`)
* Every solver warning is now printed in full to stderr as `WARNING: ...`. The new `--fail-on-warning`
  flag makes the solve exit 5 when there is a warning; without it the exit code stays 0, as farm scripts
  expect. Tested with `test_N2_cli_solve_prints_warnings_and_can_fail_on_them`. On QA's zoom project
  the full "cannot be trusted" text is printed and `--fail-on-warning` exits 5.

**m6: Points table columns** (`track_panels.py`)
* Columns are sized to their content, and Name starts at 110 px. With real fonts, Name, Group,
  Frames and Error end at 321 px in the 358 px table viewport of the 380 px dock. The other columns
  scroll. The wrong `main_window` comment about the scroll bar is corrected.
