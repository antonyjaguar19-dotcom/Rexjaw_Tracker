# Hand-off: 3D viewport, split views, lineup and geometry (Phase 9)

Branch `team/view3d` (merged with `main` after Phases 2, 3, 5/6/8). Written from
scratch: no 3DEqualizer material, no Co_Tracker code. All maths goes through the
solver's `rexjaw/core/solve/transforms.py` (Euler orders, camera-to-world, pivot
chains) and the lens interface (`rexjaw.core.lens.distort/undistort`), so the
3D views draw exactly what the solver solved.

## Layout

```
rexjaw/core/geometry/          (no Qt)
  xform.py       CameraView (pinhole + lens, the solver's projection incl. lens centre),
                 camera_view(), plate_size(), group/point/mesh world matrices, trs()
  mesh.py        MeshData (vertices, triangles, polygon outline edges), primitives
  io_obj.py      OBJ read/write
  io_fbx.py      FBX binary + ASCII reader (no SDK), minimal ASCII writer
  io_abc.py      Alembic Ogawa reader (no library; PyAlembic used if installed)
  loader.py      mesh_data(project, mesh): primitive / "points:" / file (cached by mtime)
  raycast.py     ray-triangle (Moller-Trumbore), closest point on triangles, screen picking
  build.py       rough mesh from 3D points (2.5D Delaunay in the best-fit plane)
  snap.py        snap points to a mesh (closest, or along the camera ray)
  orient.py      origin / axis / ground plane / scale / free similarity, scene re-expression
  lineup.py      Mesh.lineup format, residuals, mesh pose fit (PnP start + least squares)
  plate_proj.py  geometry over the plate (vertex projection, subdivided wire edges),
                 projective plate texture coords, undistorted plate grid
rexjaw/ui/view3d/
  panes.py       ViewArea split container, Pane, Mirror2D
  camera3d.py    ViewCamera: orbit perspective, top/front/side ortho, through-camera
  scene_draw.py  draw lists (grid, axes, error-coloured points, cones, trails, meshes)
  gl_renderer.py OpenGL 3.3 core renderer (lines, round points, lit/projected meshes,
                 plate grid with the display LUT)
  widget3d.py    View3DWidget (a 3D pane), navigation, picking, overlay text, axis gizmo
  manipulator.py scene move / rotate / scale manipulator
  context.py     shared state (settings in <config>/view3d.json, mesh selection, preview)
rexjaw/ui/extensions/
  view3d_main.py      split views, pane types, display toggles, framing
  view3d_tools.py     orientation tools, scene manipulator
  view3d_geometry.py  Geometry panel, primitives, import, mesh from points, snapping
  view3d_lineup.py    plate overlay, compare tools, projection toggle, lineup mode
tests/test_phase9_*.py, tests/phase9_util.py, tests/phase9_data/ (Blender-exported cube .abc/.fbx)
tools/view3d_check.py  real-GPU check
```

## Views

The central area is a split container (`window.view_area`). Layouts: one view,
two side by side, two stacked, four. Every pane shows one of: **2D plate**,
**3D** (perspective), **Top**, **Front**, **Side**, **Through camera**. With more
than one pane each pane gets a slim header with its type list; the active pane
is marked with an orange dot. The playback bar stays below.

* `window.viewport` (the primary 2D view, with every tool and overlay of the
  other teams) always sits in the first visible 2D pane. Further 2D panes are
  mirrors: same image, colour, warp and overlays, own zoom/pan, no tools. With
  no 2D pane the viewport is parked (hidden, never destroyed).
* 3D panes: grid (1-2-5 spacing), world axes, solved points coloured by
  `Point.error_px` (green <= 0.5 px, yellow 1 px, red >= 2 px; selected orange,
  passive faded), camera cones for every solved camera (active one bright),
  motion trails for cameras and object pivots with a tick per frame (bigger
  every 10 frames, a cross at the current frame), meshes (wireframe, shaded,
  transparent, hidden), names, axis gizmo.
* Through camera: the solved camera at the current frame, the plate behind it
  **undistorted** (so the pinhole geometry lines up), 2D zoom (wheel) and pan
  (middle drag). Alt+drag leaves the camera at its pose as a perspective view.
* Navigation (3D panes): Alt+left drag orbit, middle drag (or Alt+middle) pan,
  wheel or Alt+right drag dolly. Left click selects a point (shared with the
  Object Browser) or a mesh; Shift adds. Right click: pane menu (geometry,
  orientation, lineup/projection, split, view type, show toggles, trail range,
  framing).
* Menus: View > Views (toggles, split, framing; "Split and display" submenu),
  View > Geometry over plate, Scene > Geometry, Scene > Lineup, Scene >
  orientation entries, File > Import > Geometry.

## Hotkeys (all from the Phase 9 pool; editable in Window > Hotkeys)

| Key | Action |
| --- | --- |
| 2 | Active pane: 2D plate <-> 3D |
| 3 | Next split (one, side by side, stacked, four) |
| 4 | Maximise the active pane / back to the split |
| 5 | Active pane: through camera <-> 3D |
| O / Shift+O | Frame selection / frame all (active 3D pane, else all visible 3D panes) |
| W | Scene manipulator: move -> rotate -> scale -> off |
| Shift+W | Geometry over plate: off, wireframe, shaded, transparent, projected |
| Ctrl+Shift+V | Compare: off, wipe, flicker, difference |
| Shift+F | Flicker on/off |
| Shift+P | Project the plate onto geometry in 3D panes |
| Alt+M | Lineup mode on/off |

## Orientation tools (Scene menu, 3D pane menu)

Set origin on point (selected point, or the centre of several), Set axis through
two points (+/-X, Y, Z), Ground plane from 3+ points (best fit, normal towards the
cameras, moved to y = 0), Set scale from distance (dialog), Transform scene
(numeric move / rotate / uniform scale about a point), Scene manipulator (W; the
pivot is the selected points' centre or the origin; drag an axis to move, a ring
to rotate, the centre square to move in the view plane, any handle in scale
mode for uniform scale; preview while dragging, one undo step on release).

All of them call `orient.scene_transform_commands(project, S)`, S a similarity:
cameras (curves rewritten at their keys, Euler continuity kept, interocular and
nodal pivot/offset), camera-group and mocap points, object groups (rest space
carried along: `P0' = Q P0_s`, motion translation x s, rotations untouched, so the
group's world motion is `S @ world` at every frame), survey positions, meshes,
distance / camera-plane / camera-height constraints. One undo step. Locked
channels are rewritten (it is a change of coordinates, not a solve).

## Geometry

Geometry panel (Lineup layout, right side): mesh list (double-click to rename),
Add (plane, cube, cylinder, sphere, file, mesh from selected points), Remove,
and for the selected mesh: display, colour, translate / rotate (ZXY) / scale,
attached object group, primitive sizes (`Mesh.params`: plane width/depth/divisions,
cube size_x/y/z, cylinder radius/height/segments, sphere radius/segments/rings).
New primitives are placed in front of the active camera at the median point depth.

* Import: OBJ (v/f/l, negative indices, quads kept as outlines), FBX binary and
  ASCII (6.x and 7.x; Lcl translate/rotate/scale through the model hierarchy,
  UnitScaleFactor), Alembic Ogawa (PolyMesh/SubD first sample, parent Xform
  ops). A dialog asks for the file's units; the factor goes to
  `Mesh.params["unit_scale"]`. Verified on Blender 4.2 exports.
* Mesh from points: `Mesh.source = "points:<id>,<id>,..."`; rebuilt from the
  current point positions (follows a re-solve); attached to the object group
  when all points are in one.
* Snap: "Snap points to mesh surface" (closest point) and "Snap points to mesh
  along camera ray" (keeps the point on its track in this frame; the matchmove
  way to give a point depth). Writes `Point.pos` and `solved`.

## Lineup and projection

Geometry over the plate goes through the solved camera, `rexjaw.core.lens.distort`
and `viewport.plate_to_view` (so it also matches the lens team's undistorted
view). Wireframe edges are subdivided 8x when the lens distorts, so straight
edges bend like the plate. Shaded / transparent / projected use GL inside the
viewport overlay (QPainter wireframe fallback without GL). Other cameras' cones
are drawn over the plate.

Compare: **wipe** (overlay left of a line; View > Geometry over plate > Move wipe
left/right), **flicker** (overlay on/off every 300 ms), **difference**
(|reference plate projected through the geometry - current plate| x 4 through
the display LUT: black where camera, lens and geometry agree). The reference
frame is the current frame unless "Use this frame as projection reference" is set.

Lineup mode (Alt+M): click a mesh vertex (or a spot on a face) in a 3D pane, or
click near a projected vertex in the 2D view, then click where it belongs on
the plate. With 4+ points the mesh pose is fitted at once; the point and the fit
are one undo step. Scene > Lineup > Align mesh to lineup (with or without
uniform scale), Remove last lineup point, Clear lineup. The 2D view shows each
entry's clicked spot (green cross), its projection (yellow circle) and the error (red).

### `Mesh.lineup` format (for the solver team)

```
{"vertex": 3,                 # mesh vertex index, -1 = spot on a face
 "local": [x, y, z],          # mesh-local (before translate/rotate/scale), always written
 "camera_id": "<camera id>",
 "frame": 12,                 # that camera's frame
 "xy": [812.4, 433.9],        # plate px, full res, top-left origin, DISTORTED
 "weight": 1.0, "enabled": true}
```

World position at frame f: `mesh_to_world(project, mesh, f) @ local` where
`mesh_to_world = group_to_world(group, f) @ T(translate) R_ZXY(rotate) S(scale)`
(group only when `group_id` is set). Residual: `CameraView.project(world) - xy`.
Old entries without `local` use the vertex; without `camera_id` the caller's
default camera. `lineup.residuals()` and `lineup.world_of()` are the reference.

## Tests and gate numbers

`.venv\Scripts\python.exe -m pytest -q` (whole suite green; Phase 9 adds
test_phase9_geometry, _views, _orient, _geometry_ui, _lineup: 24 tests).

| Gate | Measured |
| --- | --- |
| Object lined up on a known 3D corner projects within 1 px across the shot (30 frames, 6 corners clicked at 3 frames with 0.3 px noise, started 70 units / 25 deg off) | worst 0.182 px (lineup rms 0.313 px); with k1 = -0.08 lens distortion worst 0.179 px; on a moving object group worst 0.321 px |
| Orientation tools leave reprojection unchanged (< 1e-6 px), incl. object group with offset pivot, a child group, meshes | origin 4.1e-12, axis 1.8e-12, ground 2.7e-12, scale 1.8e-12, free similarity (s = 2.7) 2.7e-12 px; undo restores to < 1e-9 |
| Split switching and every pane type | every layout x every pane type in every slot; primary viewport hand-over and parking; hotkeys |

GPU check (`tools\view3d_check.py [out_dir]`, desktop session), all PASS:
every pane type draws; through-camera cube centre lands on its projection
(red 0.996) with the plate behind (0.463); the 2D viewport still draws its
plate after moving between panes; plate overlay cube at its projected spot;
difference compare black (0.004) for a perfect match; projected plate on the
cube equals the plate under it (diff < 0.004); plate projected on the cube in a 3D pane.

## Shared-file changes

* `rexjaw/ui/main_window.py`: the central `cl.addWidget(self.viewport, 1)` is
  replaced by `self.view_area = ViewArea(self.viewport)` (falls back to the plain
  viewport and logs if the view3d package fails to import). Nothing else.
  `window.viewport` is unchanged and remains the primary 2D view.
* No other shared file is changed. Phase 9 adds `window.view_area`,
  `window.view3d` (context), `window.view3d_orient`, `window.view3d_geometry`.

## Known gaps

* Mirror 2D panes are view-only (tools work in the primary 2D view).
* Difference compare samples the plain plate: with the lens team's undistorted
  warp active it is wrong (use the plain plate view for difference).
* Projected plate: no occlusion test (back faces / hidden parts also receive the
  plate); distortion is applied per vertex, so very large faces on strongly
  distorted lenses are approximate inside the face (edges and the wireframe are exact).
* Through-camera panes show the undistorted plate; the lens-exact view is the 2D pane.
* Alembic: Ogawa only, first sample only (no animation, no HDF5 without PyAlembic),
  no curves/points/NURBS. FBX: no animation, skin, pre/post rotation or geometric
  pivots. Units are read as stored and set in the import dialog.
* Core-profile drivers may ignore line widths > 1.
* Orientation tools rewrite camera curves at the union of their channels' keys;
  `camera_axis` constraints are left unchanged (reported in the status bar).
* Witness cameras: overlays evaluate the active camera's curves at the playback frame.
* Mesh rotation order is fixed at ZXY (Mesh has no rotation-order attribute).
* Observed, not mine: the main window opens taller than the screen in this
  merge (same on `main`), from the dock minimum sizes.
