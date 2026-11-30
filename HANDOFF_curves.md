# Phase 4 hand-off: timeline and graph editor

Branch `team/curves`. Written from scratch; nothing taken from 3DEqualizer or from the older TrackRex graph editor.

## What was built

| Area | Files |
| --- | --- |
| Channel model (no Qt) | `rexjaw/core/curves/channels.py`: every animated value as a channel `(node id, name)`; read into `ChannelData`; `build_commands` / `commit` write back as one undo step and refuse locked and read-only channels; `set_lock`. |
| Key edits and curve maths | `rexjaw/core/curves/keys.py`: insert, delete, move, scale, snap to frame, tangent mode, tangent slope, valid/invalid, offset, scale values, average, copy/paste. Pure functions. |
| Filters | `rexjaw/core/curves/filters.py`: Gaussian smooth, Fourier low-pass, median, key reduction, bake. |
| Preview / apply plumbing | `rexjaw/core/curves/edit.py`: `compute` (preview, project untouched) and `run` (one undo step). |
| Tangent evaluation | `rexjaw/core/curves/tangents.py`, called by `Curve.evaluate` when a curve has per-key tangents. |
| Solve range | `rexjaw/core/curves/ranges.py`: `Project.extra["solve_range"]`, `solve_range(project, camera)`, `SetExtraKey` command. |
| Graph editor UI | `rexjaw/ui/curves/graph_editor.py` (panel), `channel_tree.py`, `curve_view.py`. |
| Timeline UI | `rexjaw/ui/curves/timeline.py`. |
| Extension | `rexjaw/ui/extensions/curves_panels.py`: docks, actions, `window.curves`. |
| Tests | `tests/test_phase4_curves_core.py`, `tests/test_phase4_graph_ui.py`, `tests/test_phase4_timeline.py`. |

## Channels shown and edited

| Node | Channels |
| --- | --- |
| Camera | `tx ty tz rx ry rz focal`, plus any other curve on it |
| Object group (not camera groups) | `tx ty tz rx ry rz` |
| Lens | `focal_mm`, `focus_m`, `dist:<param>` for each parameter in `Lens.distortion`, `dyn:<param>` for each `Lens.dynamic` table |
| Point | `2d:x:<camera_id>`, `2d:y:<camera_id>` per tracked camera, `weight`, `weight:<camera_id>` (tracking team's weight curve), `err:<camera_id>`, `quality:<camera_id>` |

* **2D tracks** (`2d:x` / `2d:y`) read `Point.tracks[camera]`. Edits go through the tracking team's
  `track_edit_cmds`, so the quality curve is trimmed and the weight curve re-baked in the same undo step. Track
  keys can change value but not frame. A sample moved by hand becomes keyed. Inserting a key on a new frame adds a
  sample, and the other axis is interpolated there.
* **Read-only** (`ro` in the lock column, keys not selectable): `err:` (solver), `quality:` (tracker), `dyn:`.
* **`dyn:<param>`** shows the table's value at each frame's focal and focus over the frame range of the cameras
  using the lens. In the tree's right-click menu, **Edit dynamic table...** opens the lens editor's table dialog
  (one undo step; refused when `dist:<param>` is locked), and **Bake dynamic table to animated curve** writes a
  per-frame `dist:<param>` curve. That curve then takes priority, as in `lens_params`.
* A channel with no curve yet is listed dimmed. Inserting a key creates it, with the static value (lens
  distortion through `lens_params`, the lens focal for camera `focal`, 1 for weights) and `interp="spline"`.

## Locks

* A channel is locked when its name is in `Node.locked`. A 2D track is locked as a whole with `"track2d"` (the
  tracking team's convention): locking either `2d:x` or `2d:y` sets `"track2d"`, which locks both axes for every
  camera.
* Every edit path (drag, tools, maths, paste, filters, timeline valid/invalid) ends in
  `channels.build_commands`, which skips locked and read-only channels. The tools report the skipped channels in
  the status line ("2 locked or read-only skipped").
* Locked channels are drawn dashed with dimmed keys, labelled "(locked)" in the legend, and their keys cannot be
  selected. Timeline rows of locked tracks are hatched.

## Tangent modes (design; Curve stays backward compatible)

The mode is stored per key. `Curve` gains two optional arrays:

* `tangents`: int8 per key: 0 auto, 1 linear, 2 flat, 3 smooth, 4 step, 5 broken. **auto** follows the curve's
  `interp` (linear / step / spline Catmull-Rom).
* `slopes`: (n, 2) [in, out] slopes in value units per frame, NaN = automatic. Read only by **smooth** (a shared
  custom slope) and **broken** (each side its own slope).

Both are `None` unless a tangent was edited. A curve whose keys are all auto evaluates through the old code path,
bit for bit. Segments are cubic Hermite spans. A step out side holds the value. Two linear sides give an exact
straight line. Saved in the `.npz` sidecar as `c__<id>__<ch>__t` / `__s` only when present, so old projects load
unchanged and older builds ignore the extra arrays.

* Linear / Flat / Smooth / Step clear custom slopes. Broken freezes the current slopes so each handle can then be
  dragged on its own.
* Dragging a handle of a non-broken key makes it Smooth with that slope on both sides.
* Handles are drawn for selected keys whose mode is flat, smooth, broken or auto-spline (up to 50 keys per
  channel).

## Graph Editor panel (View > Curves > Graph Editor, Ctrl+G; bottom dock, shown in the Solving layout)

**Channel tree (left)**
* **Search** filters by node or channel name.
* **Follow selection** (on by default) lists only the objects selected in the Object Browser (a group brings its
  points). Off, or with nothing selected, it lists cameras, lenses, object groups and points.
* Select channel rows (or a node row = all of its channels that have keys) to show them in the view.
* **Isolate** lists only the selected channels (Ctrl+Shift+I toggles). **Show all** clears isolation and search.
* **Lock column**: click the padlock on a channel to lock or unlock it, or on a node row to lock or unlock all of
  its channels. **Lock** / **Unlock** buttons (Ctrl+L / Ctrl+Shift+L) work on the selection. The right-click menu
  has the same entries plus the dynamic-table actions.

**Top bar**
* **View**: Curves (real values), Normalised (each curve scaled to -1..1), Stacked (one lane per channel),
  Deviation (see below).
* **Frame**: fit the view to the selected keys, or to everything (Alt+G; double-click in the view does the same).
* **Move** / **Scale**: what dragging selected keys does.
* **Key**: insert a key at the current frame on the channels shown (Alt+B).
* **Delete**: delete the selected keys.
* **To frame**: move the selected keys so the first lands on the current frame.
* **Tangents**: Linear, Flat, Smooth, Step, Broken.
* **Over ... px**: threshold for the deviation view.

**Curve view**

| Input | Action |
| --- | --- |
| Wheel | Zoom (Ctrl = frames only, Shift = values only) |
| Middle drag / Alt+left drag | Pan |
| Alt+right drag | Zoom |
| Click a key | Select it (Shift adds or removes) |
| Drag on empty space | Box select (Shift adds) |
| Drag selected keys | Move by whole frames (keys always snap to frames), or scale about the selection centre in Scale mode. Shift keeps the drag to one axis. A moved key replaces an unselected key on the same frame. |
| Drag a tangent handle | Set the slope |
| Ctrl+click | Insert a key on the nearest editable curve at the cursor |
| Click or drag the top ruler | Set the current frame |
| Right click | Menu with the key tools, copy/paste, select all, frame |

* Curve colours follow the axis (x red, y green, z blue; focal amber; others from a fixed palette). The legend is
  at the top left; in the Stacked view each lane is labelled.
* One drag is one undo step: it is drawn from a private copy and written on release.

**Deviation view**
* Plots `Point.errors[camera]` for the points whose channels are shown or selected in the tree, or else for the
  points selected in the browser.
* A dashed line marks the threshold. Samples over it are red dots, and those frames are marked by a red band along
  the bottom. `GraphEditor.over_threshold_frames()` returns those frames.

**Filter bar**
* Filter, its parameter, **Selected keys only**, **Preview** (filtered curves drawn over ghosted originals; the
  project is not touched), **Apply** (one undo step), **Cancel** (drops the preview).
* The filter works on the targets: channels with selected keys or, with no keys selected, every channel shown.

| Filter | Parameter | Notes |
| --- | --- | --- |
| Gaussian smooth | width (sigma, frames) | Gaussian-weighted local linear fit. Interior = plain Gaussian; ends follow the trend; uneven key spacing handled; a straight line passes unchanged. |
| Fourier low-pass | keep motion slower than N frames | Per-frame resample, least-squares line removed, mirrored, zero-phase 4th-order Butterworth. |
| Median | window (keys, odd) | Removes single-frame spikes. |
| Reduce keys | tolerance (channel units) | Fewest keys whose curve stays within the tolerance of every original key; ends and keys outside the range kept. Curves only. |
| Bake to per-frame keys | every N frames | Tangents reset to auto; existing key values copied exactly. Curves only. |

2D tracks are filtered per run of consecutive valid frames, so gaps never bleed and invalid samples are untouched.

**Maths row**
* **Offset** / **Scale** (about the mean) apply to the targets.
* **Average** needs exactly two channels shown; both get the mean of the two.
* **Copy**: the selected keys, or whole curves.
* **Paste**: at the current frame, onto the channels shown. One copied channel goes to all of them, N to N in
  order.
* **Paste in place**: on the frames the keys were copied from.

## Timeline panel (bottom dock, all layouts; View > Curves > Timeline toggles it)

| Row | Use |
| --- | --- |
| Frames (ruler) | Click or drag to scrub. Drag the amber In/Out markers to set the playback range; Shift+drag draws a new one (not an undo step). Yellow ticks mark the keys of the channels shown in the graph editor and the keyed frames of the selected points. |
| Solve | Solve range in `Project.extra["solve_range"]`, separate from playback. Drag an end, drag the middle to slide it, Ctrl+drag (or drag outside it) to draw a new one, double-click to clear (= whole shot, drawn faint). One undo step each. |
| Witness rows | One per other camera, placed by `frame_offset` relative to the active camera. Drag to change the offset (one undo step). |
| Point rows | Points tracked in the active camera, selected ones first and highlighted. Green = valid, red = invalid, yellow tick = key, empty = no sample. Left-drag sets frames valid; right-drag or Ctrl+left-drag sets them invalid. Only frames that have a sample change, and each drag is one undo step. Click a name to select the point (Shift toggles). |

Wheel zooms frames (over the names it scrolls rows), middle-drag pans, double-click on the ruler fits the camera
range plus witness spans.

## Hotkeys (all from the curves pool; edit in Window > Hotkeys)

| Action id | Key | What |
| --- | --- | --- |
| `curves.show_graph` | Ctrl+G | Show / raise the Graph Editor |
| `curves.frame` | Alt+G | Frame selection |
| `curves.lock` | Ctrl+L | Lock selected channels |
| `curves.unlock` | Ctrl+Shift+L | Unlock selected channels |
| `curves.isolate` | Ctrl+Shift+I | Isolate / show all |
| `curves.insert_key` | Alt+B | Key at current frame |
| `curves.bake` | Ctrl+B | Bake targets to per-frame keys |
| `curves.smooth` | Ctrl+Shift+F | Gaussian smooth with preview |
| `curves.reduce` | Ctrl+Shift+D | Reduce keys with preview |

Deleting keys has no hotkey, because Delete belongs to the main window. Use the Delete button or the right-click
menu.

## Scripting

```python
from rexjaw.core.curves import edit, filters, keys
from rexjaw.core.curves.channels import ChannelRef
refs = [ChannelRef(cam.id, "rx"), ChannelRef(cam.id, "ry")]
preview, skipped = edit.compute(session.project, refs, lambda r, d: filters.apply(d, "gaussian", {"sigma": 3}))
res = edit.run(session, refs, lambda r, d: filters.apply(d, "gaussian", {"sigma": 3}), "Smooth")  # one undo step
```

## Tests and gates

`.venv\Scripts\python.exe -m pytest -q`: **176 passed** after merging current main. 24 of those are Phase 4
tests: 15 core, 6 graph editor UI, 3 timeline.

* **Gate 1, preview then cancel leaves the curve unchanged** (`test_gate_preview_then_cancel_leaves_curve_unchanged`
  and in the panel, `test_gates_through_panel_...`):
  * Setup: a noisy 150-frame rotation curve.
  * All 5 filters previewed and cancelled.
  * Curve equal, undo depth unchanged, project not dirty.
* **Gate 2, apply then undo restores bit for bit** (`test_gate_apply_then_undo_restores_bit_for_bit`):
  * Gaussian, Fourier and median are applied to two rotation curves. Each is one undo step, and after undo the
    `frames` and `values` bytes and the interp are identical.
  * Bake on a sparse curve with tangent modes and slopes: undo restores it exactly.
  * The same check through the panel's Preview, Apply and undo.
* **Gate 3, locked channels survive every filter and edit tool** (`test_gate_locked_channel_survives_every_filter_and_tool`):
  * Setup: a locked `rz` curve and a `"track2d"`-locked track, both x and y.
  * Run through: 5 filters and 12 tools (insert, delete, move, scale, snap, tangent, slope, offset, scale values,
    average, paste, set valid/invalid), both via `edit.run` and by calling `commit()` directly with forced
    changes.
  * Locked data stays identical, the unlocked channel changes, and every locked channel is reported as skipped.
  * The panel version also forces locked keys into the selection and runs every button. The solver-side check is
    the solver team's.
* Also covered:
  * tangent evaluation (auto equals legacy, flat, step, broken), tangent save and load
  * channel discovery: tracks, errors, quality, dynamic tables
  * track write-back of one axis, `"track2d"` lock
  * key edits, curve maths, filter noise reduction, line preservation, range-limited filtering, per-run track
    filtering, reduce and bake
  * tree lock column, search and isolate; drag-move as one undo step; Ctrl+click insert; box select; handle drag;
    all view modes paint; deviation frames over threshold; hotkeys from the pool with no conflicts
  * timeline: scrub, In/Out drag, Shift range, playback range kept across edits, solve range draw/drag/clear and
    save, witness offset drag, valid/invalid paint, lock refusal, name click selects, key ticks

## Known gaps

* **Solver integration:** the solver panel has its own frame range field and does not read
  `Project.extra["solve_range"]` yet. `rexjaw.core.curves.ranges.solve_range(project, camera)` is the helper to
  default it from.
* No undo-free live update during a drag for other panels: the viewport and 3D view see a dragged key only on
  release (by design, one undo step).
* Time scaling of keys rounds to whole frames, and colliding keys merge (the later one wins).
* Average writes the mean to both channels; there is no choice of target.
* The graph editor shows one camera's error and quality channels per point; no multi-camera overlay.
* The tree rebuilds on every project change. This is fine for hundreds of points but may lag with thousands.
* Fourier and Gaussian on a sparse curve smooth the keys as samples; they do not add keys.
* With very many points, the timeline draws only the rows that fit (scroll bar on the right). There is no
  per-row height setting.
* Tangent handles are a fixed 40 px long. Handle length does not change the curve, only the slope does (no
  weighted tangents).

## Shared-file changes (all additive, all minimal)

1. `rexjaw/core/scene.py`:
   * `Curve.__init__` takes optional `tangents` and `slopes` (sorted with the keys and length-checked).
   * `copy` and `__eq__` include them, via the `_same_opt` helper.
   * `evaluate` hands off to `rexjaw.core.curves.tangents.evaluate` only when a key has a non-auto mode.
   * Existing behaviour is unchanged.
2. `rexjaw/core/project_io.py`: saves `c__<id>__<ch>__t` / `__s` arrays when present and loads them if present.
3. `rexjaw/ui/main_window.py`:
   * Change: `_sync_camera` resets the playback range only when the active camera or its first/last frame
     changes.
   * Why: previously any edit reset the artist's In/Out, so a playback range separate from the solve range could
     not hold.
   * `test_footage_panel_sets_camera_and_shows_frames` still passes.

Proposed convention addition for `docs/CONVENTIONS.md` (tech lead to decide):
* graph-editor channel names `2d:x:<cam>`, `2d:y:<cam>`, `err:<cam>`, `dyn:<param>`
* `Project.extra["solve_range"]`
* per-key `Curve.tangents` / `Curve.slopes`
