# Phase 3 hand-off: 2D tracking

Branch `team/track`. Classic image-based tracking of hand-placed points (no neural trackers, no automatic
feature detection). Written from scratch; nothing taken from other trackers or from the TrackRex project.

## What was built

| Area | Files |
| --- | --- |
| C++ kernels (`rexjaw._track`) | `cpp/modules/track/track.cpp`: cubic B-spline / Keys patch sampling, zero-mean NCC map, Gauss-Newton alignment (translation, similarity, affine, plus gain and bias), trilinear display-LUT lookup. Every loop releases the GIL. |
| Kernel wrapper + fallback | `rexjaw/core/track/kernels.py`. SciPy/OpenCV fallback with the same B-spline basis. `REXJAW_TRACK_NO_CPP=1` forces it. |
| Per-point tracker | `rexjaw/core/track/matcher.py`: pattern, marker and corner modes, prediction, template updates, stop rules, masks, re-anchoring at keys. |
| Runs | `rexjaw/core/track/engine.py`: `TrackRun` (prepare / execute / commands), `PlateSource`, `ArraySource`, `run_tracking`. |
| Tracking image | `rexjaw/core/track/image.py`: crop of the full-res frame -> one float channel, raw or through the camera's image controls. The plate is never modified. |
| Data layout and edits | `rexjaw/core/track/data.py` (settings, sets, keys, valid, delete, interpolate, `SetTrackExtra`), `weights.py`, `masks.py`. |
| Synthetic shots | `rexjaw/core/track/synthetic.py`: textured plates with known sub-pixel paths, dots, X-corners. |
| UI | `rexjaw/ui/extensions/track_main.py` (controller, actions, install), `track_tools.py`, `track_overlay.py`, `track_panels.py`, `track_zoom.py`, `track_strip.py`. |
| Tools | `tools/track_gate_report.py` (gate numbers and speed, `--4k` adds a 3840x2160 speed check). |
| Tests | `tests/test_phase3_track.py`, `tests/test_phase3_data.py`, `tests/test_phase3_ui.py`. |

## How tracking works

1. **Coarse search**: the reference pattern (template) is compared by zero-mean normalised cross-correlation
   at every position of the search box, centred on the predicted position. Both boxes are sampled in the box
   frame (rotation, and the scale and rotation tracked so far).
2. **Sub-pixel refinement**: Gauss-Newton alignment from the best peak, minimising
   `sum (gain * I(c + A u) + bias - T(u))^2`. Images are sampled with prefiltered cubic B-splines, which
   reproduce sub-pixel motion of smooth plates several times better than cubic convolution (measured: noise-free
   pan error 0.02 px with B-splines vs 0.05 px with Keys cubic).
3. **Quality**: NCC between the template and the aligned image (0..1). Markers: symmetry of the dot times its
   contrast against the reference. Corners: the pattern NCC.
4. **Marker mode**: background-subtracted, thresholded intensity centroid, iterated with sub-pixel windows;
   polarity automatic or set (bright or dark dots).
5. **Corner mode**: follows with the pattern, then the Forstner operator moves the point onto the meeting point of
   the edges (least-squares intersection of gradient lines). Falls back to the pattern result on edges or flat areas.

Frames are visited in order and decoded once (full resolution, `PlateManager.frame_blocking(cam, f, 1)`,
prefetching 8 ahead); all active points on a frame are matched in a thread pool.

Speed (this machine, C++ kernels, through the display LUT): 0.5 ms per point-frame at 560x400, 0.8 ms at 4K.

## Settings (per point, defaults for the rest)

| Setting | Values | Meaning |
| --- | --- | --- |
| Track | Pattern / Marker / Corner | method |
| Pattern / search width, height | px | full box sizes in plate pixels; the search box is the area searched |
| Box rotation | degrees | rotates both boxes (clockwise on screen) |
| Pattern change | Position only / + rotation and scale (default) / Full affine | warp model |
| Reference | Keep reference frame (default) / Update every frame / Update when quality drops | template update |
| Update below | 0..1 | quality that triggers a new reference in "update when quality drops" |
| Stop below | 0..1 (0.6) | stop rule |
| Prediction | None / Velocity (default) / Velocity + acceleration | search box centred on the predicted position |
| Track on | Image controls (as viewed, default) / Plate values | which image the tracker sees |
| Channel | Automatic / Luminance / Red / Green / Blue | automatic = the camera's image-control channel |
| Markers | Automatic / Bright dots / Dark dots | marker polarity |
| Max hidden frames | frames (100) | how long a mask or missing frames may hide the point |
| Fade in / out | frames | weight ramps at the ends of each valid run |

## Runs

* **Forwards (T)**: each selected point starts at its last valid position at or before the current frame and runs
  to the end of the playback range (In/Out).
* **Backwards (Shift+T)**: mirror image, to the start of the range.
* **Both ways (Ctrl+T)**: a forward pass from the first key to the range end and a backward pass from the last key
  to the range start. Between two keys the result moves linearly from the forward run (started at the earlier key)
  to the backward run (started at the later key), each weighted by its match quality. Before the first key only
  the backward run counts, after the last key only the forward run. With no keys, the position nearest the
  current frame is used.
* **Keys** (frames the artist placed or confirmed) are never overwritten. A run reaching a key restarts there with a
  fresh reference pattern. Tracked (non-keyed) frames in the run's way are overwritten.
* **Stop rules**: quality below "Stop below"; the pattern box leaves the frame; hidden longer than "Max hidden
  frames"; the artist presses Stop (Ctrl+. or the Stop button). Stopping keeps what was tracked so far.
* **Masks**: a point whose predicted centre is inside an active mask is not matched; the frame is written invalid at
  the predicted position and tracking resumes when the point comes out.
* **Locked points** are skipped. A run is **one undo step** (`Track N points forwards`), including quality and
  weight curves.

## Panels, tools and hotkeys

### Track menu and hotkeys (all from the team pool, editable in Window > Hotkeys)

| Action | Key |
| --- | --- |
| Track Forwards | T |
| Track Backwards | Shift+T |
| Track Both Ways (Blend) | Ctrl+T |
| Stop Tracking | Ctrl+. |
| Point Tool | Ctrl+Shift+T |
| Occlusion Mask Tool (toggle) | M |
| Manual Keyframe Mode (toggle) | Shift+K |
| Toggle Key at Frame | K |
| Toggle Valid at Frame | E |
| End Track Here (frames after the current one become invalid) | Shift+E |
| Delete Position at Frame | Ctrl+D |
| Interpolate Between Keys | (none) |
| Previous / Next Point | [ / ] |
| Pattern Zoom Window | Ctrl+M |

Hotkey actions work on the points selected in the Object Browser or the Points panel, on the active camera.

### Point tool (the viewport's default tool)

* Click on the plate: a new point in the selected group (or the selected point's group; a camera group is created
  if there is none), keyed on this frame, and selected.
* Ctrl+click on empty plate: move the selected point's key on this frame to the click.
* Click a marker: select it. Ctrl+click a marker: add it to / remove it from the selection.
* Drag the selected point's centre: move its position on this frame (it becomes a key).
* Drag a corner of the solid (pattern) box or the dashed (search) box: resize it. Drag the round knob above the
  pattern box: rotate both boxes.
* Manual keyframe mode (Shift+K): each click keys the selected point and steps one frame; frames between keys are
  interpolated (Catmull-Rom with 3+ keys, else linear).
* Shift-drag still draws the viewport's region box; Alt/middle navigation always wins.
* When another tool (for example the lens line tool) is switched off and leaves no tool, the point tool comes back.

### Mask tool (M)

Click to add polygon corners, double-click or Enter to close; drag on empty plate for a rectangle; drag a mask
corner to key the shape on the current frame; Esc cancels. New masks are active over the current In/Out range.

### Tracking panel

Run buttons (Backwards, Both ways, Forwards, Stop), progress bar and run summary; the settings above for the
selected points (defaults when nothing is selected); "Use as defaults for new points"; display options (follow the
run in the viewer, names, trails, boxes on every point, manual keyframe mode); occlusion masks list (tick to
enable, active frame range, delete).

### Points panel

Table: name (in its colour), group, tracked valid frames, solve error (`Point.error_px`), weight, mode, locked,
hidden (tick boxes edit them). Filters: name pattern (`*`/`?` wildcards, else substring), point set, error >=,
frames >= and <=. Selection is shared with the Object Browser.
Named sets: type a name, then Save (selection becomes the set), Add, Remove, Select, Delete.
Batch actions on the selection: track backwards / both / forwards, interpolate keys, delete frames in a range
(optionally keys too), set weight, set fade in/out, move to group, colour, passive on/off.

### Pattern Zoom

Enlarged tracking image (what the tracker sees) around the current point on the current frame, or on the frame
being tracked during a run, with both boxes, a cross at the sub-pixel position and the quality. Wheel zooms,
double-click fits the search box.

### Track Frames strip

One row per selected point (up to 16) across the playback range: green = valid (darker = lower quality), red =
invalid, yellow tick = key. Left-drag paints frames valid or invalid (the opposite of the first frame), one undo
step. Right- or middle-drag scrubs.

### Viewport overlay

Markers (square = key, dashed grey = invalid), names, solve error on the frame (`Point.errors[cam]`) and the
quality for selected points, pattern and search boxes and handles for selected points, motion trails (12 frames
either side), masks. All positions go through `viewport.plate_to_view`, and tool input through
`viewport.view_to_plate`, so everything lines up on the undistorted plate as well.

## Data layout (all saved with the project, all edits undoable)

| What | Where |
| --- | --- |
| 2D positions | `Point.tracks[camera_id]` (`Track2D`: frames, xy, valid, keyed). Plate pixels, first pixel centre 0.5. |
| Match quality | `Point.curves["quality:<camera_id>"]`, one key per tracked frame, 0..1; keyed frames 1.0. |
| Weight curve | `Point.curves["weight:<camera_id>"]`, step curve 0..1, baked from the fades (0 on invalid frames). Solver weight on a frame = `Point.weight * curve(frame)`, no curve = 1. Helper: `rexjaw.core.track.weights.frame_weight(point, camera_id, frame)` (0 for passive points or frames without a valid position). |
| Locked | `"track2d"` in `Point.locked` (via `session.set_locked`). |
| Settings, hidden | `Project.extra["track"]["defaults"]` and `Project.extra["track"]["points"][point_id]` (overrides, plus `"hidden"`). |
| Named sets | `Project.extra["track"]["sets"][name] = [point ids]`. |
| Occlusion masks | `Project.extra["track"]["masks"][mask_id] = {"name", "camera_id", "enabled", "first", "last", "keys": {"<frame>": [[x, y], ...]}}`. Vertices interpolate linearly between key frames and hold outside them. |

`rexjaw.core.track.data.SetTrackExtra(path, value)` changes one entry under `Project.extra["track"]` and stores only
that entry for undo. Tools that edit 2D tracks outside the tracking UI should use
`data.track_edit_cmds(project, point, camera_id, track, quality)` so the weight curve is re-baked (or call
`data.weight_cmds`).

Scripting:

```python
from rexjaw.core.track import TrackRun, PlateSource, run_tracking
run = run_tracking(session, PlateSource(plates, camera), camera.id, point_ids, "both", frame, first, last)
print(run.summary())   # one undo step
```

## Tests and gate numbers

`.venv\Scripts\python.exe -m pytest -q`: 118 passed (31 of them tracking tests).

* **Gate 1** (`test_gate1_pattern_tracks_within_tenth_pixel`): 16 points x 120 frames of a textured plate with pan,
  3 degrees roll, 4 % zoom, sub-pixel shake, blur 0.7 px and noise 1 %: **max 0.050 px, rms 0.018 px** (gate 0.1).
  Affine with boxes at 30 degrees: max 0.044 px. The fallback (no C++) and backward / both-ways runs are also held to
  0.1 px. Markers and corners: under 0.1 px with noise.
* **Gate 2** (`test_gate2_forty_points_two_hundred_frames_one_undo`): 40 points placed with the point tool, tracked
  through the Track Forwards action, worker thread and PlateManager on a 200-frame EXR sequence: all 8000 frames
  tracked, **max error 0.069 px**, about 7 s, and one undo reverts the run (redo restores it).
* `tools\track_gate_report.py --4k`: gate 2 core path 0.48 ms per point-frame; 4K 0.81 ms per point-frame,
  max 0.058 px.
* Also covered: C++ vs fallback agreement, prediction keeping a point that speeds up to 16 px/frame inside a 35 px
  search box, quality and frame-edge stops, cancel, template-update modes, keys restarting a run, masks, locked
  points, image controls, valid/key/end/delete/interpolate edits, fades and weights, sets, settings undo, mask save
  and load, hotkey conflicts, point tool handles and manual mode, mask tool, Points and Tracking panels, frame strip,
  overlay, zoom window, the undistorted-view mapping.

## Known gaps

* "Position only" (translation) tracking drifts past 0.1 px on shots that roll or zoom while the reference frame is
  kept; that is why "+ rotation and scale" is the default.
* "Update when quality drops" refreshes the reference when the match falls below a quality value; there is no
  separate drift-in-pixels check.
* Boxes are in plate pixels; anamorphic pixel aspect is not compensated in the box shape.
* Masks pause whole points (the centre test); they do not cut pixels out of a pattern that is partly covered. All
  keys of a mask must have the same number of corners (the tool keeps them so).
* Manual keyframe mode re-interpolates every non-keyed frame between the first and last key, including tracked ones.
* The weight curve is re-baked only by the tracking tools (see Data layout for others).
* The Points table rebuilds on every project change; fine for hundreds of points, may lag with thousands.
* The Track Frames strip shows up to 16 selected points; the full timeline belongs to the curves team.
* The zoom window shows the tracking image in grey, not colour.
* Edits made to a point's track while a run is going are merged at commit: the run's frames win, keys survive.

## Shared-file changes

None. Everything is in `rexjaw/core/track/`, `rexjaw/ui/extensions/track_*.py`, `cpp/modules/track/`,
`tests/test_phase3_*.py` and `tools/track_gate_report.py`. The window gets a `window.track` attribute (the
`TrackController`) from `install`, and four docks: `dock.track_settings`, `dock.track_points`, `dock.track_zoom`,
`dock.track_strip`.

## New dependencies

None beyond what main already lists: SciPy (B-spline prefilter, fallback sampling) and opencv-python-headless
(fallback NCC, synthetic shots), both already in `requirements.txt` after the Phase 2 merge.
