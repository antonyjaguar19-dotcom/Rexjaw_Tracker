# 3DE vs RexJaw workflow: what was and was not compared (handover for Agy)

## Honest status

The end-to-end QC (docs/QC_3DE_VS_REXJAW.md) did NOT record button clicks or
mouse drags in either tool. Both runs were scripted:

- **3DE** was driven through its Python API (`tde4.*`) by a bridge script
  inside the GUI session (tools/qc/run_3de.py). No clicks.
- **RexJaw** was driven through MainWindow methods and the Session API
  (tools/qc/run_rexjaw.py), with no simulated clicks either. Examples:
  `footage panel`, `track.place`, `Session.set_track`, `SetData` for the
  dynamic tables, solve panel fields.

So the QC compares **solver results**, not the **artist workflow**. A
click-by-click comparison still has to be done.

## Step-level differences found (verified in code or in the runs)

> **Status (2026-12-10):** Items 1–8 are fixed and covered by automated tests (see status per item below).

1. **Parameter Adjustment.** — **FIXED** (`tests/test_adjust_window_3de.py::test_ae_two_way_sync_no_silent_default_and_remove_all`, `tests/test_adjust_window_3de.py::test_buttons_methods_ranges_plus_minus_all_and_layout`, `tests/test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`).
   - **3DE:** mark parameters "Adjust" in the Attribute Editor (lens, camera),
     then open the Parameter Adjustment Window and press Adjust. It runs
     adaptive or brute-force trials of full calcs.
   - **Fix applied:** Attribute Editor rows (`focal_mm`, `focus_m`, `center_x/y`, `filmback_w/h`, `pixel_aspect`, `interocular`, `vertical_shift`, `depth_shift`, `dist:*`) now include two-way synced `Adjust` checkboxes and feed the Parameter Adjustment window (which lists only adjusted parameters).
2. **Rolling-shutter units (confirmed).** — **FIXED** (`tests/test_step_diffs_3de.py::test_rolling_shutter_units_in_seconds_ae_and_adjust_window`).
   - **3DE:** the camera's "Rolling Shutter Time Shift" is in **seconds**;
     s3 solved 0.0188 s.
   - **RexJaw:** the Attribute Editor row "Framewise Time Shift"
     (attribute_editor.py:197) showed `rs_readout` in **frames**; s3 solved
     0.4514.
   - **Fix applied:** `AttributeEditor` and `AdjustWindow` now display and edit `rs_readout` in **seconds** (`frames / fps`, unit `(s)`), converting back to stored frames on write and rescaling dynamically when `cam.fps` changes.
3. **Zoom.** — **FIXED** (`tests/test_step_diffs_3de.py::test_zoom_calc_workflow_solves_from_zero_curves`).
   - **3DE:** camera Focal Length = "Dynamic", then Curve Editor > Calc >
     Zoom Curve > Calculate Zoom Curve... (a requester), then Classic Frame
     by Frame Finetuning.
   - **Fix applied:** `AttributeEditor` labels `focal_mode="animated"` as `"Dynamic"`; `ce.zoom_calc` ("Calculate Zoom Curve...") opens a requester with `Curve Smoothness` and `Refine existing camera motion` (unchecked automatically when the camera has no solve yet, so unsolved zoom shots like `s5_anim_focal` solve cleanly without a prior Solve Panel run), switches `cam.focal_mode = "animated"`, enables `c_zoom`/`c_focal`, and `ce.zoom_classic` keeps `c_points`/`smooth` guarded cleanly.
4. **Dynamic lens distortion.** — **FIXED** (`tests/test_step_diffs_3de.py::test_dynamic_distortion_click_setup_and_focus_distance_cm`, `tests/test_dynamic_distortion_solve.py`, `tests/test_phase2_ui.py`).
   - **3DE:** Lens attribute "Dynamic Distortion" (Off, Focal Length, Focus
     Distance, both). Parameter Adjustment then adjusts the parameter at each
     focal/focus key. Keys are made through the Curve Editor distortion
     curves.
   - **Fix applied:** Switching `dynamic_mode` on Lens Attribute Editor now reveals `Create Dynamic Stop` and `Edit Dynamic Table...` buttons; `ce.add_dyn_stop` and `ce.dyn_keys` seed `Lens.dynamic` tables from focal/focus keyframes when tables are empty (while keeping existing `bake_dynamic` behavior when populated); `channels._dynamic_data`, `lens.editing`, and `GraphEditor.edit_dynamic` now evaluate `focus_at(cam, lens, f)` instead of static `lens.value("focus_m", f)` so Camera `focus_m` curves drive dynamic tables consistently.
5. **Focus distance.** — **FIXED** (`tests/test_step_diffs_3de.py::test_dynamic_distortion_click_setup_and_focus_distance_cm`, `tests/test_phase2_ui.py::test_dynamic_table_dialog_round_trip`).
   - **3DE:** camera Focus Distance mode "Dynamic", keyed in the Curve Editor
     in cm.
   - **Fix applied:** `Prefs.focus_units` and `start_dirs.UNITS["focus"]` now default to `"cm"`; `AttributeEditor` labels `focus_mode="animated"` as `"Dynamic"`; `CAMERA_CHANNELS` includes `"focus_m"` (with `static_value` falling back to `lens.value("focus_m", frame)`); `ChannelTree`, `CurveView` (`to_disp`/`from_disp`/`_draw_values`), `GraphEditor.edit_keys`, `LensEditor`, and `DynamicTableDialog` display/edit focus distance in **cm** while storing metres internally.
6. **Importing 2D tracks.** — **FIXED** (`tests/test_step_diffs_3de.py::test_import_2d_tracks_gaps_status_colors_names_and_curves`, `tests/test_exports_3de_menu.py`).
   - **Fix applied:** `tracks3de_commands` / `read_tracks3de_full` handle trailing blank lines, preserve track names verbatim, map 3DE colour indices (`_TDE_PALETTE`), convert `(-1, -1)` sentinel rows to `valid=False` gaps, mark contiguous segment endpoints as `keyed=True`, honor `frame_offset`/`sync_rate`, and support `create_new=True` vs replace-existing.
7. **Calc results: edit curves vs filtered curves.** — **FIXED** (`tests/test_step_diffs_3de.py::test_import_2d_tracks_gaps_status_colors_names_and_curves`, `tests/test_weights_postfilter.py::test_postfilter_settings_wait_for_calc_like_3de`, `tests/test_curve_tools.py`).
   - **Fix applied:** Postfilter already preserves raw solve curves in `raw:<ch>` and filtered curves in `<ch>`; `channel_color` now colors `raw:` curves grey (`#8e9196`) and `ChannelTree._rotpos` toggles `Show Raw Curves` / `Show Filtered Curves` across `tx..rz` and `focal`.
8. **Point names.** — **FIXED** (`tests/test_step_diffs_3de.py::test_import_2d_tracks_gaps_status_colors_names_and_curves`).
   - **Fix applied:** Interactive point creation uses sequential `"Point N"`, while `tracks3de_commands` preserves imported point names verbatim (and uses unique derived names on `create_new=True` collisions).

## Unverified: needs a real click-by-click recording

Repeat s1 to s6 by hand in both tools and log every step as
`window > menu > entry`, button, field value or drag. Compare:

- New project.
- Camera: load the sequence, set the frame offset.
- Lens: filmback, start focal, LD model.
- Import tracks.
- Calc All From Scratch: button, hotkey, and the progress window.
- Parameter Adjustment: the window layout and the order of its buttons.
- Deviation Browser after the calc.
- Lineup / 3D Orientation check.
- Curve Editor: zoom curve and distortion curves.
- Export: camera, lens, points.
- Save the project.

Track markers: the RexJaw capture method `QWidget.grab()` missed the GL
overlay. On screen the markers do show. Use a screen grab for captures.

## Data to reuse

- **Shots, plates, ground-truth tracks:** `E:\QC_3DE_vs_RexJaw\shots\<shot>\`.
- **Saved projects** to open in each tool and click through:
  - 3DE: `<shot>\3de_gt\<shot>.3de`
  - RexJaw: `<shot>\rexjaw_gt\<shot>.rjt`
- **Full guide:** docs/QC_HOW_TO_RUN.txt.

## Detail audit: Parameter Adjustment Window (3DE vs RexJaw)

Sources:
- **3DE:** the user's own observation, and 3DE's help text for the
  adjustment window (read only to learn behaviour; never copy it).
- **RexJaw:** rexjaw/ui/extensions/adjust_window.py.

**Only this one window was audited at this level of detail.** Every other
window still needs the same check, behaviour by behaviour.

| # | 3DE | RexJaw before | Status / Covering Tests |
|---|---|---|---|
| 1 | After Adjust finishes, 3DE **asks the user whether to use the result** (a prompt). | No prompt. A status line appears and the "Use Result" button is enabled. | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). Prompts Yes/No on finish; Yes calls `apply_best`, No keeps "Use Result" enabled. |
| 2 | **Adjust...** is a toggle: pressing it again during a run stops the run. | A separate Cancel button; Adjust... is disabled while running. | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). Single `Adjust...`/`Stop` toggle button. |
| 3 | While adjusting, **all other 3DE windows are greyed out** (disabled). | Runs in a background thread on a project snapshot; other windows stay usable. | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). `AdjustWindow` disables top-level RexJaw windows during runs and restores them on stop/finish/close. |
| 4 | **+ All / - All** widen or narrow the **range** of every enabled parameter by 10 %. | `tick_all`: they tick or untick every parameter. | **FIXED** (`test_adjust_window_3de.py::test_buttons_methods_ranges_plus_minus_all_and_layout`, `test_phase7_adjust_ui.py::test_adjust_window_runs_a_trial_and_applies`). Scales enabled ranges +-10% around start. |
| 5 | **Remove All** removes every parameter from the list. | Missing. | **FIXED** (`test_adjust_window_3de.py::test_ae_two_way_sync_no_silent_default_and_remove_all`). Clears the list and unsets Attribute Editor `Adjust` flags. |
| 6 | **Brute Force All / Adaptive All** only set the method of every enabled parameter. They do not start a run. The method is **per parameter**. | Set one window-wide mode and started a run immediately. | **FIXED** (`test_adjust_window_3de.py::test_buttons_methods_ranges_plus_minus_all_and_layout`). Per-row Method combo (`Brute Force` / `Adaptive`); buttons update Method only. |
| 7 | Each parameter has a **Range** option menu plus textfields. | Start/min/max/steps spinboxes per row. | **FIXED** (`test_adjust_window_3de.py::test_buttons_methods_ranges_plus_minus_all_and_layout`). Added `Range` combo (`Min / Max`, `+/- Around Start`, `+/- 10/25/50%`, `Default Bounds`) per row. |
| 8 | Results are coloured dots in a **3D browser** (several parameters against deviation). **Alt + left click** on a dot copies its parameters into the project. | A 2D chart of one parameter, a results table and "Use Selected Row". | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). Added `SampleBrowser3D` with orbit/zoom and Alt+Left-click apply. |
| 9 | **Show All** toggle (also show samples above 10 px), **Auto** toggle, **Dev. Max** slider (y range of the browser). | Missing. | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). All three controls drive `SampleBrowser3D.visible_trials`. |
| 10 | **Network Calc** toggle, plus a text field showing `A / B [C hosts]` (cores in use / cores available / machines). | A workers spinbox. | **FIXED** (`test_adjust_window_3de.py::test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats`). Wired to `rexjaw.core.netcalc.stats`. |
| 11 | Parameters appear in the window because they are set to **"Adjust"** in the Attribute Editor (lens focal, distortion, filmback, camera rolling shutter, interocular, ...). | `reload` listed all parameters and silently defaulted to first lens focal. | **FIXED** (`test_adjust_window_3de.py::test_ae_two_way_sync_no_silent_default_and_remove_all`). Strict two-way sync with Attribute Editor `Adjust` flags; no silent default. |
| 12 | (not in 3DE) | RexJaw-only controls mixed at top of window. | **FIXED** (`test_adjust_window_3de.py::test_buttons_methods_ranges_plus_minus_all_and_layout`). Moved into bottom collapsible `RexJaw Extras` section. |

**3DE behaviour still to check by hand** (not in its help text):
- the exact wording and buttons of the use-result prompt;
- what happens on No (does 3DE restore the values from before the run?);
- whether the 3D browser keeps the samples between runs.

## User-reported bugs (2026-12-10)

### A. 3D model materials do not work — **FIXED**

**Covered by tests:**
- `tests/test_model_materials.py::test_obj_mtl_import_kd_alpha_map_kd_and_uv_seams`
- `tests/test_model_materials.py::test_ply_and_heavy_proxy_preserve_vertex_colors`
- `tests/test_model_materials.py::test_materials_render_in_lineup_f5_and_orientation_f6`
- `tests/test_model_materials.py::test_gl_mesh_shader_source_and_uv_cache_behavior`

Fixes applied:
- `.mtl` parser (`Kd`, `d`/`Tr`, `map_Kd`), `vt` UV seam splitting, multi-material batch rendering (`material_batches` + `draw_mesh_batches` shared between Lineup F5 and 3D Orientation F6).
- Colour, `alpha` transparency (`effective_alpha` avoiding double transparency attenuation), per-vertex colors (`v x y z r g b` / PLY & `heavy.build_proxy`), `"uv"` texture mapping (GL shader `textured == 3`, `1 - v` UV flip, raw vs LUT-linearized texture cache), and `"camera_projection"` in both Lineup (`F5`) and 3D Orientation (`F6`).

### B. Selection and deselection do not work — **FIXED**

**Covered by tests:**
- `tests/test_selection_bugs.py::test_object_browser_and_point_browser_selection`
- `tests/test_selection_bugs.py::test_plate_manual_tracking_and_mask_selection`
- `tests/test_selection_bugs.py::test_lineup_and_3d_orientation_selection`
- `tests/test_selection_bugs.py::test_curves_deviation_timeline_selection`
- `tests/test_selection_bugs.py::test_selection_hotkeys_follow_area_under_mouse`

Fixes applied across all views using simulated Qt mouse clicks, Ctrl/Shift modifiers, rubber-band boxes, empty-space clicks, Edit menu entries, and area-under-mouse hotkeys (`Ctrl+A`, `Ctrl+Shift+A`, `Ctrl+I`, etc.).

### Not reproduced / environment limits
- Manual side-by-side live GUI click capture inside `3DE4.exe` (items under "Unverified: needs a real click-by-click recording" and the 3DE interactive prompt behavior notes) was not run by hand.
- `QT_QPA_PLATFORM=offscreen` logs `QOpenGLWidget is not supported on this platform`, so offscreen runs exercise material batch selection, shader/uniform compilation logic, texture caching, and UI controls; live desktop OpenGL framebuffer pixels should still be visually spot-checked on a GUI display.
- Multi-machine `Network Calc` execution beyond loopback/configured node probing relies on external `CalcNode` daemons running on remote hosts.

## Click-by-click in 3DE: Parameter Adjustment (observed 2026-12-13)

I clicked through these steps in 3DEqualizer4 R8 on the s1_easy project, then
compared each one with RexJaw's current code (rexjaw/ui/extensions/adjust_window.py
and rexjaw/ui/attribute_editor.py).

### What 3DE does, step by step

1. **Attribute Editor > Lens tab.**
   - **Focal Length** has a mode menu with **Fixed / Adjust / Passive**, not a
     checkbox. The same kind of menu is on **Filmback Width** ("Passive" by
     default), **Filmback Height** ("Fixed"), **Film Aspect** ("Passive") and
     **Pixel Aspect** ("Fixed").
   - **Lens Center Offset X**, **Lens Center Offset Y**, **Focus Distance** and
     every distortion parameter (Distortion - Degree 2, U/V - Degree 2,
     Quartic Distortion - Degree 4, U/V - Degree 4, Phi - Cylindric Direction,
     B - Cylindric Bending) have an **Adjust** checkbox. There is one checkbox
     per row, so X and Y are separate.
   - **Edited marker:** after you type a new value, the row label gets " (*)"
     (for example "Focal Length (*)"). The marker goes away after the next
     calculation.
   - **Focus Distance units:** shown in feet here ("3.00 ft"), following the
     project's units.
2. **Windows > Parameter Adjustment Window... (Alt+6).**
   - The Windows menu hotkeys are Object Browser Alt+1, Deviation Browser
     Alt+2, Timeline Editor Alt+3, Curve Editor Alt+4, Attribute Editor Alt+5,
     Parameter Adjustment Alt+6, Image Controls Alt+7, Python Console Alt+8,
     Online Help Alt+9, New 3DE4 Window Alt+0.
   - The window is a separate floating top-level window, titled
     "<app> Parameter Adjustment". It is NOT always on top: clicking the main
     window sends it behind, and Alt+6 brings it back.
3. **Window layout, top to bottom.**
   - **3D sample browser:** three axis lines. Top-left: a **Show All** button.
     Top-right: an **Auto** toggle button, then a **Dev. Max** slider shown as
     "5.00 Dev. Max". Bottom-right: a **Clear** button.
   - **One collapsible block per adjusted parameter.**
     - **Header:** `A: Lens "default lens": Focal Length`. The letter A, B, C...
       names the parameter's browser axis. After a run the header also shows
       `[ Best: 35.02 mm ]`.
     - **Row 1:** **Adjust** checkbox, **Range** menu, min field " - " max
       field (with units, "31.52 mm - 38.52 mm"), then small **-** and **+**
       buttons.
     - **Row 2:** **Visualize** checkbox, **Method** menu, a samples field
       ("20 Samples"), then a **Remove** button.
   - **Advanced Options** (collapsible, closed by default). When opened it shows
     the text "Deviation to be Optimized is Calculated from:" and two lists
     side by side: cameras (the camera name) and point groups ("pgroup#1").
   - **Network Calc** checkbox plus a statistics text field, on the same line
     as Advanced Options.
   - **Bottom row:** Brute Force All, Adaptive All, - All, + All, (gap),
     Remove All, Adjust... (a large button).
4. **Defaults when a parameter is set to Adjust:** Range = Fine, Method =
   Brute Force, 20 Samples.
5. **Range menu: Wide / Fine / Custom.**
   - **Fine:** plus or minus 10 % of the current value (35.02 gives
     31.52 - 38.52). The min/max fields are read-only (greyed).
   - **Wide:** a fixed broad range for that parameter type (focal: 5.00 mm -
     100.00 mm). It **forces Method = Brute Force**, the Method menu goes grey,
     samples stay at 20, and the min/max fields are read-only.
   - **Custom:** the min/max fields become editable. The range stays where it
     is even if the value changes later. Setting focal to 33 did NOT re-centre
     a Custom range.
6. **Method menu: Brute Force / Adaptive.** With Adaptive, the samples field is
   empty and disabled.
7. **Per-row - / +, and - All / + All.** They narrow or widen the range by
   10 % of its width, **around the range's own centre**, not around the
   current value:
   - start: 31.52 - 38.52 (width 7.00);
   - after +: 31.17 - 38.87 (width 7.70);
   - after -: 31.55 - 38.49 (width 6.93);
   - + All and - All do the same to every parameter.
8. **Pressing Adjust...**
   - The whole main window is greyed out (disabled) for the length of the run.
   - The Adjust... button turns red and reads **Stop**.
   - Samples appear as coloured dots in the 3D browser. The best sample is
     marked "Min: 0.1317". The axes get tick labels. Dev. Max adjusts itself
     when Auto is on ("0.26 Dev. Max").
   - The Attribute Editor keeps showing the OLD value for the whole run.
9. **When the run ends, a modal dialog appears.**
   - **Title:** "Adjust Project Parameters..."
   - **Text:** "Transfer best result's parameters back into project database
     (deviation: 0.1317 pixel)?"
   - **Buttons:** **Transfer Parameters** and **Cancel**.
10. **Answering.**
    - **Cancel:** the parameter keeps its pre-run value (tested: focal set to
      33 mm, best 35.02 mm, Cancel left 33.0000 mm).
    - **Transfer Parameters:** the best value is written (35.0207 mm).
    - Either way, the samples, the "[ Best ]" header and the Min label stay in
      the browser until **Clear**.

### RexJaw differences still to fix

| # | 3DE (observed) | RexJaw now (code) | Fix |
|---|---|---|---|
| P1 | End-of-run dialog titled "Adjust Project Parameters...", text "Transfer best result's parameters back into project database (deviation: N pixel)?", buttons Transfer Parameters / Cancel. | `QMessageBox.question` titled "Parameter Adjustment", with "Parameter adjustment finished. Best average deviation: ... Use the result?" and Yes / No (adjust_window.py ~1209). | Use 3DE's title, sentence and button labels: Transfer Parameters applies the best trial, Cancel leaves the project untouched. |
| P2 | One collapsible block per parameter: `A: <Object> "<name>": <Param>  [ Best: v ]`; row 1 Adjust, Range, min - max, - +; row 2 Visualize, Method, N Samples, Remove. | A QTableWidget with columns On / Parameter / Current / Method / Range / Min / Max / Steps. | Replace the table with per-parameter blocks laid out as in 3DE, including the axis letter, the Best value in the header, per-row - / +, Visualize (show or hide this parameter's axis in the browser) and per-row Remove. |
| P3 | Range menu = Wide / Fine / Custom, as described in step 5. | Min/Max, +/- Around Start, +/- 10/25/50 %, Default Bounds. | Use exactly Wide / Fine / Custom with 3DE's behaviour. Wide uses each parameter's broad default range (focal 5 - 100 mm; set sensible ones for the others) and forces Brute Force. Fine is +/-10 % of the current value. Range fields are read-only unless Custom. |
| P4 | - / + and - All / + All scale the range width by 10 % around the range centre. | `scale_ranges` scales around the start value. | Scale around (min + max) / 2. |
| P5 | Defaults for a new parameter: Fine, Brute Force, 20 Samples. With Adaptive the samples field is blank and disabled. | Not the same. | Match these defaults, and disable the samples field under Adaptive. |
| P6 | Advanced Options (collapsed): "Deviation to be Optimized is Calculated from:" with a camera list and a point group list. | A cameras combo ("All cameras" / "Active camera") in the RexJaw extras. | Add the collapsible Advanced Options with both lists (multi-select), and use them to score trials. |
| P7 | During a run the Adjust... button is red and reads Stop. | Text changes to Stop; the colour has not been checked. | Make it red while running. |
| P8 | The Attribute Editor's Focal Length, Filmback Width/Height, Film Aspect and Pixel Aspect use a Fixed / Adjust / Passive menu. | Every row uses an Adjust checkbox (attribute_editor.py `_wrap_adjust`). | Use the three-way menu for those five rows; keep the checkboxes for the rows that have them in 3DE (step 1). |
| P9 | A row label gets " (*)" after the user edits it, until the next calc. | Not seen. | Add the marker. |
| P10 | The window is a normal top-level window that can go behind the main window; Alt+6 brings it forward. | Check RexJaw: it should not be forced always-on-top. | Match. |
| P11 | The Network Calc checkbox and stats field sit on the Advanced Options line, above the bottom buttons. | Check placement. | Match. |
| P12 | The axis tick labels and the "Min: value" label are drawn in the 3D browser. | Check `SampleBrowser3D`. | Match. |

## Click-by-click: Manual Tracking, creating and moving a point (observed 2026-12-13)

I ran the same clicks in 3DE R8 and in RexJaw on s1_easy: Ctrl + left click
on the plate, a click on empty plate, a click on the point, then a left drag
of 30 px. The Manual Tracking pane buttons (Deform Track, Lock Curve, Hide,
Anim Img Ctrls, Edit Tracks, Point Defaults, Align to Key, End Point, Remove
Key, Gauge Marker, Track, Fast, Reset, Pick +, Pick -, Don't Center, Center
2D, Center 3D, Center Box, No 3D Points, 3D Points, 3D Distortion, Full
Frame) match in name and place.

| # | 3DE (observed) | RexJaw (observed) | Fix |
|---|---|---|---|
| M1 | A new point is named with the next number ("151" when the project has 150 points). | Named "Point 1". | Name new points with the next free number, as a plain string. |
| M2 | A new point's default 2D colour is **Red** and its 3D Point Color is **Green**. | Yellow, and 3D Point Color "Same as 2D Color". | Use Red and Green as the defaults for new points. |
| M3 | The selected point's overlay: a small solid pattern box; a larger **dotted** search box; a curved double arrow at the search box's top-right corner (rotate/resize handle); a four-way arrow cross below-left of the box (move handle); and below the box, in red italics, the point name in quotes (`"151"`) and its key status on the next line (`(Startframe)`). Everything uses the point's colour. | A dashed cyan search box with square corner handles, a small blue circle on top, a yellow pattern box with a crosshair, and the plain name "Point 1" beside it. No key-status line. | Draw 3DE's overlay: point colour throughout, dotted search box, curved corner arrow, four-way move cross, quoted name, and the status line under it. Statuses seen so far: `(Startframe)`. Check others in 3DE: keyframe, tracked, endframe, interpolated. |
| M4 | Clicking empty plate deselects; the point is drawn as just a small marker. Clicking the point reselects it, and a drag moves it. | Same. | None. |
| M5 | The Point Browser adds the new point at the bottom of the list, has no header row, and shows: name, Active, Free, Pattern, Fw, 1.00, in Frame, (CALC). | Sorted list with the new point at the top, a header row (Name / Status / Survey / Mode) and a filter bar. | Unsorted (creation order), no header, 3DE's column set and order. A filter bar is a RexJaw extra, so put it at the bottom. |
| M6 | Attribute Editor > Point, new-point defaults: Triangulation Behaviour "Allow Point to be Triangulated Only"; Approx. Survey Radius 10.0000 cm; Valid "Inside Frame Only"; Position Weight Blending "25.0% 25.0%" (two fields); Timeline Weight Blending "10 frames"; Mocap Z-Depth Filter 2.00. The 2D Tracking section is open, in this order: Trackingmode (Pattern), Direction (Forward Only), RGB Weights (1.000 1.000 1.000), Blurring (5x5 Pixel), Deep Tracking (0.00), Compensate Luminance Changes (on), Reference Pattern (Previous Keyframe + frame field), Rotate Reference Pattern (on), Scale Reference Pattern (on), Create Keyframes While Tracking (off), Sensitivity (0.75), Stop Low Quality Tracking (on), Spline Tracking Boxes (on). | Triangulation Behaviour "Default"; Approx. Survey Radius 0.000; Valid "Inside FOV Only"; Position/Timeline Weight Blending are checkboxes; Mocap Z-Depth Filter 0.000; 2D Tracking collapsed. | Use 3DE's labels, defaults, widget types and section order. Keep the RexJaw-only sections (Calculated Result, Weight) at the bottom; they already are. |
| M7 | Creating a point on frame 1044 makes 1044 its start frame. | Not checked on a frame other than the first. | Check. |
| M8 | After a new point is placed on frame 1044, the 3DE API reports: 1043 and earlier POINT_UNDEFINED, 1044 POINT_KEYFRAME, 1045 onward POINT_INTERPOLATED at the same position. The overlay label on 1045 reads `(Splined)`, and a line is drawn from the key position. | Not checked. | Match: frames after a lone start key are interpolated (label "(Splined)"), and frames before it are undefined. |
| M9 | The small ▸ button right of "Track" moved the frame from 1044 to 1045, and the point stayed POINT_INTERPOLATED, so no tracking ran. (Check in 3DE whether ▸ / ◂ only step the frame, or track one frame and failed here.) | ▸ tracked the point one frame ("Track 1 point forwards: 1 frames tracked"). | Confirm 3DE's behaviour, then match it. |
| M10 | Not applicable. | The new pop-up hint ("Track 1 point forwards...") is drawn on top of the Track / Fast button row and hides it. | Place the pop-up so it never covers the bottom button row, for example in the top-centre of the view. |
| M11 | The status bar shows the frame's special tag, for example `(ROOTFRAME B)` on 1045. | Not checked. | Check, and match. |

## Side by side: Attribute Editor > Camera tab (observed 2026-12-13)

| # | 3DE (observed) | RexJaw (observed) | Fix |
|---|---|---|---|
| C1 | "Camera Enabled" is a toggle button across the top of the section. | A checkbox row. | Use a toggle button. |
| C2 | Menu values are capitalised: "Sequence", "Main", "Noninterlace", "Use From Lens", "As Is". | Lower case or different words: "sequence", "Off", "Automatic", "Fixed", "From Lens". | Use 3DE's item names and capitals. |
| C3 | Number format: Weight "1.0000", Rate FPS "24.00", Shutter Angle "180.00", with no unit text. | "1.000", "24.000 fps", "180.000 deg". | Match 3DE's decimals, and only show units where 3DE does (mm, ft, cm, px). |
| C4 | Frame Range shows real frame numbers: 1001 to 1072. | 1 to ... (index). | Show frame numbers, offset by First Frame is Frame. |
| C5 | Start, End and Step are on one row; Browse... is a button left of the path field on the same row. | Three separate rows. | Use one row. |
| C6 | First Frame is Frame = 1001 for this shot. | 0. | Check the meaning, and set it from the footage (first file number) the way 3DE does. |
| C7 | OpenEXR Import and SXR Import are greyed unless the footage is EXR or SXR. | Always enabled. | Grey them for other formats. |
| C8 | Resolution is one read-only text: "1920x1080 PNG [8-bit int (unsigned)]". | Two editable number fields. | A read-only text with size, format and bit depth. |
| C9 | Sections open by default: Camera, Live Action Footage, Lens, Image Controls. Collapsed: 8 Bit Color Conversion, Long-Lat Conversion, Distortion Grid, Camera Constraints, Autotracking Settings, Autotracking Masks, Synchronization, Stereoscopic, Rolling Shutter Compensation. | Every section open. | Match the default open/closed states, and remember the user's choice per section. |
| C10 | Lens section: a "Lens..." button with the lens name in a read-only field; Focal Length = menu ("Use From Lens") plus a value field ("35.0207 mm"); Focus Distance = menu plus a value field ("3.00 ft"). | "Lens..." is a combo; Focal Length and Focus Distance show only the mode; Filmback and Pixel aspect rows sit inside this section. | Match the layout. Move the Filmback and Pixel aspect rows to the bottom (RexJaw extras), or drop them: they live on the Lens tab. |
| C11 | No RexJaw-style extras inside sections. | Rotation order, EXR layer and Colour space are mixed into 3DE's sections. | Move them to a "RexJaw" section at the bottom. |
| C12 | Default names in a new project: lens "default lens", point group "pgroup#1"; the camera is named after the footage. | "Lens 1", "Camera Group 1", "Camera 1". | Check in 3DE with File > New, then match. |

## Side by side: Attribute Editor > Project and Point Group tabs (observed 2026-12-13)

| # | 3DE (observed) | RexJaw (observed) | Fix |
|---|---|---|---|
| A1 | Project > Calculation Settings uses sliders with a value label ("Δ2 Passes", "5 Passes", "500 Passes", "1000 Passes"). | Plain number fields. | Use 3DE's slider-with-label widget and the word "Passes". |
| A2 | Defaults: Point Finetuning 2, Minimum End Finetuning 5, Maximum End Finetuning 500, Max. Zoom Curve End Finetuning 1000. | 0, 5, 50, 50. | Use 3DE's defaults (and check that the solver honours them). |
| A3 | 3D Rendering Settings defaults: Grid Size 10.00 cm; Near Clipping 10.00 cm and Far Clipping 100000.00 cm, both for F1/F5 and for F6, each as a slider plus a value field; Motionblur Rendering Samples 20; Line Rendering Width 1.50; Show Vertical Horizon Lines on; Show Horizon Crosses on. Clipping pairs are grouped with a small gap between the F1/F5 pair and the F6 pair. | Grid Size 0.000; Near 0.1000 and Far 1000000.000 (no units); Samples 7; Line Width 1.000; both Show toggles off. Plain fields. | Use 3DE's defaults, units, and slider + field widgets. |
| A4 | The Project tab has only Calculation Settings and 3D Rendering Settings. | Also a "Project" section (Identifier, Scene Units) and a Project Notes box. | RexJaw extras: keep them at the bottom (they already are). |
| A5 | Point Group: "Point Group Enabled" is a toggle button. Point Group Type is an enabled menu ("Camera"). "Affect Calculation of Synced Cameras" is greyed (only active when cameras are synced). | A checkbox; Type is greyed; "Affect Calculation..." is always enabled and its label wraps onto two lines. | Toggle button; enabled Type menu; grey "Affect Calculation..." unless sync is used; no label wrap. |
| A6 | Postfilter is open by default, with Postfilter Mode "Smoothing-Fourier" and a Position slider "Δ2.00". | Collapsed; contents not checked. | Open by default; check the modes and the slider. |
| A7 | Invert Point Cloud: the Near Point... and Far Point... buttons sit left of a read-only field showing "<undefined>" (or the point's name). They are greyed until "Invert Point Cloud Hint Enabled" is on. | Buttons only, wide, no field, always enabled. | Button + field, greyed until enabled. |
| A8 | Motion Capturing: Overall Motion Extraction "Don't Extract Overall Motion"; Point #1... #2... #3... are button + "<undefined>" field pairs, greyed until extraction is on. | "Off"; buttons only, always enabled. | Match the wording and the greyed state. |
| A9 | No "Camera" row in the Point Group section. | A "Camera" row under the separator. | RexJaw extra: move it to the bottom. |
| A10 | No Pivot Point section. | A Pivot Point section (Position, Rotation, Rotation Order, Parent Point Group, Calculated Channels). | RexJaw extra: already at the bottom; fine. |

## Side by side: Lineup (F5) (observed 2026-12-13)

| # | 3DE (observed) | RexJaw (observed) | Fix |
|---|---|---|---|
| L1 | F5 from F2 kept every pane in place and only swapped the Manual Tracking pane for the Lineup pane. The Attribute Editor kept its tab (Point Group) and content. | F5 swapped the whole layout (Timeline and Curve Editor across the top, no Deviation Browser), and the Attribute Editor dropped to "Nothing selected". | Check 3DE's default per-environment layouts with a fresh preferences folder before changing anything. Whatever the layout, the selection and the Attribute Editor tab must survive an environment switch. |
| L2 | Bottom row: a number field ("-0.00"), then three equal sliders. Each slider has its label and value centred on a Δ marker: "Camera Roll -0.00 deg", "Focal Length 35.02 mm", "Distortion 0.0312". The text is large and fills the slider height. | The same four parts, but the field is narrow, the label text is small and left-aligned in the roll slider, and there is a frame-tick ruler under the row. | Match the sizes and text placement. |
| L3 | No hint text over the view. | A line of mouse hints ("Shift+Alt drag ...") is drawn over the bottom of the view, and "undistorted overscan 1970 x 1108" at the top. | RexJaw extras: hide them by default, or move them into the status bar. |
| L4 | No horizon or axis lines drawn across the plate by default. | Red, green and blue lines are drawn across the plate (horizon / axes). | Check what 3DE's Show Vertical Horizon Lines and Show Horizon Crosses draw, and match: same defaults, same look. |

## Side by side: mouse in the 2D view (observed 2026-12-13)

The same Windows mouse events were sent to both tools' Manual Tracking views.

| # | 3DE (observed) | RexJaw (observed) | Fix |
|---|---|---|---|
| V1 | Three wheel notches **away from the user** (wheel up) **zoom out**, anchored at the cursor. | Three wheel-up notches **zoom in**. | Reverse RexJaw's wheel direction to match 3DE, unless 3DE's preferences have a wheel-direction option; then match its default and add the same option. |
| V2 | The Full Frame button turns off after zooming. | Not checked. | Check, and match. |
| V3 | Middle-button drag pans the image. | Same. | None. |
| V4 | A right click on the plate opens no menu. | No menu. | None. |

## Fix status (2026-12-13, Claude)

Every row above was worked through in RexJaw. Status per row:

| Rows | Status |
|---|---|
| P1-P12 | Fixed. P2: the Adjustment window now shows one block per parameter (`ParamBlocks` in `adjust_window.py`: header "A: <name> [ Best: v ]", Adjust / Range / min - max / - + on row 1, Visualize / Method / Samples / Remove on row 2). P12: tick values along the X and Z edges and "Min: <deviation>" at the best sample. P10: the window is a normal top-level window (no always-on-top flag). |
| M1, M2, M5, M6, M10, M11 | Fixed. New points are numbered per group ("01", "02" ... or the next number), Red with a Green 3D colour; the Point Browser lists names quoted (`"s242":`) in creation order without a header; the pop-up hint sits at the top centre; the status bar shows `[MAIN] (ROOTFRAME A)` in 3DE's order. |
| M3 | Fixed: dotted search box, point colour throughout, quoted name with the key status line under it, a curved double arrow at the search box's top-right corner and a four-way move cross below-left. The handles keep RexJaw's hit areas. |
| M7, M8 | Fixed: frames after a lone start key are drawn as "(Splined)" at the key position; frames before it are undefined. |
| M9 | Open: 3DE's behaviour for the small arrow button next to Track is still unconfirmed. RexJaw tracks one frame. |
| C1-C12 | Fixed (toggle button, 3DE's menu words, number formats, frame numbers, one Start/End/Step row, EXR/SXR rows greyed for other formats, read-only Resolution text, folded sections, Lens... button, RexJaw extras in a "RexJaw" section at the bottom, 3DE default names lens#N / pgroup#N / seq#N). |
| A1-A10 | Fixed (sliders with value labels, 3DE defaults, greyed rows until their switch is on, the Camera row moved to the RexJaw section). |
| L1 | Partly: the selection and the Attribute Editor content now survive F2 to F5. RexJaw keeps its own pane layout per environment; 3DE's pane layouts are user configuration, so this was left as is. |
| L2-L4 | Fixed (large centred labels, no hint text, no horizon or axis lines by default). |
| V1-V2 | Fixed (wheel up zooms out, Full Frame turns off after a zoom). |

Also new from the side-by-side of the other windows:

- 3D Orientation (F6): 3DE's Pos / Rot / Scale fields, the Locked button and the Zoom strip along the bottom of the 3D view (`view3d_orient_bar.py`). With one 3D model selected they edit the model; otherwise they show and set the scene transformation, which RexJaw now records (`orient.scene_xform`). Locked refuses every scene transformation. The axis gizmo moved to the top right so the bottom corners carry only 3DE's buttons.
- Object Browser: 3DE's wording for cameras (`[Main], 72 Frames, 1.00, Lens -> "lens#1"`), point groups (`Object, 151 points`) and lenses (`35.02 mm, 36.00 mm x 20.25 mm, "3DE4 Radial - Standard, Degree 4"`).

Playback speed (24 fps plate, frames per second measured during playback):

| Scene | Before | Now |
|---|---|---|
| s1 shot, Lineup | 15.8 | 23.8 (cold cache), 20.0 (warm) |
| LiDAR scan, Lineup | 9.2 | 22.1 |
| LiDAR scan, Manual Tracking | 18.6 | 23.0 |
| LiDAR scan, 3D Orientation | 23.2 | 23.0 |
| LiDAR scan, Overview | 20.5 | 22.8 |

The speed-ups: the LiDAR edges are drawn from an index buffer on the GPU, a lighter LiDAR proxy is drawn while playing, horizon / reference / grid lines go to the GPU in one call, far-off points are culled before distortion, the lens grid and solve overlay are cached or drawn in one call, and file checks are cached for two seconds.
