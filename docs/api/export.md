# Exports (`rexjaw.core.export`)

Scene exports to other packages.  No Qt in this package.

    from rexjaw.core.export import ExportOptions, export_scene, FORMATS
    result = export_scene(session.project, "maya", "shot.ma", ExportOptions(units="cm"))
    print(result.files)

Every format writes from one `Snapshot` (rexjaw.core.export.scene_eval), so
camera values are identical across targets.  Writers are pure functions of
the project and the options: the same inputs give byte-identical files, which
is what lets the command line and the Export dialog be compared in tests.

## ExportOptions

What to export and how.  Every field has a sensible default.

camera_ids:   cameras to export (ids or names); empty = all cameras.
first, last:  shot frame range; None = the first camera's range.
frame_shift:  added to every frame written (e.g. 1000 to start a 1-based
              shot at 1001 in the target).
units:        target units (mm cm m in ft); "" = the format's default
              (`ExportFormat.default_units`), or the scene units.
scale:        extra scene scale multiplied into every length.
plate_path:   plate shown behind the camera; "" = the camera footage.
              Use an undistorted render here together with `overscan`.
overscan:     (x, y) size factor of that plate relative to the original
              plate; the filmback grows by the same factor so the camera
              still lines up.
resolution:   (w, h) plate size; None = read it from the footage.
stmap_path:   Nuke: undistort STMap EXR (#### allowed) for the STMap route.
ld_profile:   Nuke: JSON file mapping our lens models to the installed
              lens-distortion plugin's node class and knob names.

| Field | Default |
| --- | --- |
| `camera_ids` | `[]` |
| `first` | `None` |
| `last` | `None` |
| `frame_shift` | `0` |
| `units` | `''` |
| `scale` | `1.0` |
| `plate_path` | `''` |
| `overscan` | `(1.0, 1.0)` |
| `resolution` | `None` |
| `include_points` | `True` |
| `include_groups` | `True` |
| `include_meshes` | `True` |
| `solved_only` | `False` |
| `shot_name` | `''` |
| `stmap_path` | `''` |
| `redistort_stmap_path` | `''` |
| `ld_profile` | `''` |

## Formats

| Name | Extension | Default units | Description |
| --- | --- | --- | --- |
| `max` | `.ms` | cm | MAXScript that builds the cameras, points and object groups in 3ds Max. |
| `aftereffects` | `.jsx` | cm | ExtendScript that builds a comp with the cameras and 3D nulls in After Effects. |
| `cinema4d` | `.py` | cm | Script Manager script that builds the cameras and nulls in Cinema 4D. |
| `fusion` | `.setting` | scene | Camera3D and Locator3D nodes to paste into Fusion. |
| `lightwave` | `.lws` | m | LightWave Layout scene with the cameras and nulls. |
| `xsi` | `.py` | cm | Python script that builds the cameras and nulls in Softimage. |
| `alembic` | `.abc` | m | Alembic cache written by Blender in the background. |
| `blender` | `.py` | m | Python script that builds the camera, plate, empties and meshes inside Blender. |
| `fbx` | `.fbx` | cm | FBX 7.4 ASCII: animated camera, nulls for points and groups, primitive/OBJ meshes. |
| `flame` | `.txt` | scene | Documented ASCII camera/point channels plus an FBX for Flame Action. |
| `houdini` | `.py` | m | Python script that builds the camera, plate background, nulls and geometry in Houdini. |
| `maya` | `.ma` | cm | Camera with focal, filmback and image plane; locators; object groups; geometry. |
| `nuke` | `.nk` | scene | Camera, Read, LDPK lens-distortion node, STMap undistort/redistort, points as Axis nodes. |
| `nuke_ld` | `.nk` | scene | The LDPK plugin node of the camera's lens (undistort), nothing else. |
| `3de` | `.rjx.json` | cm | Open JSON interchange plus a script that builds the project through 3DE's public API. |
| `tracks` | `.txt` | scene | Plain text frame/x/y per point, bottom-left pixel origin. |
| `tracks_ae` | `.txt` | scene | One Position keyframe file per point, pixels top-left, comp frames from 0. |
| `tracks3de` | `.txt` | scene | All points in one file: count, then name / colour / frame count / frame x y. |
| `tracks_nuke` | `.nk` | scene | All tracked points as the tracks of one Tracker4 node (bottom-left pixels). |
| `usd` | `.usda` | cm | Plain text USD: cameras, point groups as locators, 3D models. |

## Functions

### `export_scene(project: 'Project', fmt: 'str', path: 'str | os.PathLike', options: 'ExportOptions | None' = None) -> 'ExportResult'`

Write `project` in format `fmt` to `path`.  Returns the files written.

### `save_preset(path: 'str | os.PathLike', fmt: 'str', options: 'ExportOptions') -> 'None'`

*(no docstring yet)*

### `load_preset(path: 'str | os.PathLike') -> 'tuple[str, ExportOptions]'`

*(no docstring yet)*

### `verify(project, fmt: 'str', path: 'str | Path', options=None) -> 'dict'`

Re-read an exported file and compare it with the scene.

Returns {"channel_error": max of the tx ty tz differences (scene units) and
of the rotation angle between the file's and the scene's camera rotations
(deg; compared as matrices, so equivalent Euler triples agree),
"focal_error": mm, "projection_error_px": max over points and frames,
"frames": n, "points": n}.

## Format details

### 3DS MAX script (.ms)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### After Effects script (.jsx)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### Cinema 4D script (.py)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### Fusion nodes (.setting)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### LightWave scene (.lws)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### Softimage XSI script (.py)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### Alembic (.abc)

Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.

### Blender script (.py)

Blender scene-building script (.py), run inside Blender 2.8+ (Text editor >
Run Script, or `blender --python shot_blender.py`).

The script carries its data as JSON (the DATA block) and builds a "RexJaw"
collection: the camera (keyed every frame, rotation mode = our rotation
order), a movie-clip background with the plate, empties for points (camera
group points under a static Y-up -> Z-up empty, object groups as keyed
empties) and meshes.  Blender is Z-up, so every world transform is converted
with a +90 degree rotation about X; lengths default to metres.

### FBX ASCII (.fbx)

FBX 7.4 ASCII writer, written from scratch (no FBX SDK needed).

Contents: one Camera model per camera (keyed translation/rotation, keyed focal
length), Null models for point groups and points (object groups keyed every
frame with their baked transform) and, for primitives and OBJ meshes, Mesh
geometry.  Y-up, `UnitScaleFactor` = centimetres per unit.

FBX cameras look down their +X axis.  We keep Lcl Rotation equal to our
rotation channels and put a PostRotation of (0, -90, 0) on the camera model
(RotationActive), which in FBX's transform order turns +X into our -Z.

FBX stores animation keys as 32-bit floats (KeyValueFloat); keep scenes near
the origin in sensible units (the default is cm) for sub-1e-4 precision.
On the plate this costs ~1e-3 px even on unoriented solves; `readback.verify`
compares only points that show on the plate (a point next to the camera plane
projects to 1e5 px, where any rounding becomes whole pixels).

Alembic: there is no Alembic SDK in this build and the Ogawa container is not
reasonable to write by hand, so we do not write .abc.  Convert this FBX (or the
Maya/Houdini/Blender scene) to Alembic in the host package; see the hand-off.

### Flame (ASCII + FBX)

Flame: camera and points as a documented ASCII file, plus an FBX companion.

Flame's Action imports FBX cameras and nulls, so the export also writes
<name>.fbx next to the text file (same writer as File > Export > FBX).  The
text file is our own documented format, easy to read into Flame's channel
editor or any script:

    # RexJaw camera ASCII 1
    # units cm
    # fps 24
    # resolution 1920 1080
    # pixel_aspect 1
    # filmback_mm 36 24
    camera "Camera 1" rotation_order ZXY frames 3
    # frame tx ty tz rx ry rz focal_mm hfov_deg vfov_deg
    1001 0 150 600 -2 10 0 35 54.432 37.849
    ...
    end
    group "Object Group 1" rotation_order ZXY frames 3     (object groups only)
    # frame tx ty tz rx ry rz
    ...
    end
    points 2
    # name x y z (world, first frame)
    "Point 1" 10 0 -20
    ...
    end

Lines starting with # are comments.  Names are double-quoted.  Angles in
degrees applied in the stated rotation order (camera-to-world, Y up, camera
looking down -Z).  hfov = 2 atan(filmback_w / 2 focal); vfov uses the plate
aspect and pixel aspect.

### Houdini script (.py)

Houdini scene-building script (.py), run inside Houdini (Python Shell, a
shelf tool, or `hython shot_houdini.py`).

Builds /obj/<shot> (a subnet) holding the camera (keyed every frame, rotation
order = ours, plate as background image), one subnet per point group with a
null per point, and geo nodes for meshes.  Houdini is Y-up like us; lengths
default to metres.

### Maya ASCII (.ma)

Maya ASCII (.ma) scene: camera, image plane, locators, object groups, geometry.

Layout of the written scene:

    rexjaw_scene                    (transform, no animation)
      <camera>          transform, translate/rotate keyed every frame,
                        rotateOrder = the camera's rotation order
        <camera>Shape   camera: focalLength (keyed when it changes),
                        cameraAperture = filmback in inches, filmFit horizontal,
                        lensSqueezeRatio = pixel aspect
          <camera>_plate / ...Shape   imagePlane with the plate, frame extension on
      <camera group>    transform holding one locator per point (world positions)
      <object group>    transform keyed every frame with the group's baked
                        local-to-world transform; its points are child locators
      <mesh>            primitives as poly nodes, files as references

defaultResolution carries the plate size and pixel aspect.  Keys are written in
the file's time unit (fps from the first camera), lengths in the target units.

### Nuke script (.nk)

Nuke script (.nk) with standard nodes plus a lens-distortion plugin node.

Node tree written (left to right):

    Read_plate -> <LD plugin node, undistort>            (plugin route)
    Read_plate + Read_stmap_ud -> STMap_undistort         (STMap route, always)
    Camera (Camera2, animated), one Axis2 per point (object groups as a parent
    Axis2), Scene, ScanlineRender over the undistorted plate,
    ScanlineRender + Read_stmap_rd -> STMap_redistort      (CG back to plate pixels)

The lens-distortion node uses the node class and knob names of the LDPK Nuke
plugin that studios install with LDPK.  Parameter knobs are derived from the
parameter names of our lens model (`rexjaw.core.lens.get_model(name).params`),
never hard-coded.  The class names and the context-knob names come from the
mapping table below (checked against an installed LDPK Nuke plugin, not yet
against LDPK sources; see HANDOFF_pipeline.md); a studio can override any of it
with a JSON profile (ExportOptions.ld_profile).

### Nuke lens-distortion node

Nuke script (.nk) with standard nodes plus a lens-distortion plugin node.

Node tree written (left to right):

    Read_plate -> <LD plugin node, undistort>            (plugin route)
    Read_plate + Read_stmap_ud -> STMap_undistort         (STMap route, always)
    Camera (Camera2, animated), one Axis2 per point (object groups as a parent
    Axis2), Scene, ScanlineRender over the undistorted plate,
    ScanlineRender + Read_stmap_rd -> STMap_redistort      (CG back to plate pixels)

The lens-distortion node uses the node class and knob names of the LDPK Nuke
plugin that studios install with LDPK.  Parameter knobs are derived from the
parameter names of our lens model (`rexjaw.core.lens.get_model(name).params`),
never hard-coded.  The class names and the context-knob names come from the
mapping table below (checked against an installed LDPK Nuke plugin, not yet
against LDPK sources; see HANDOFF_pipeline.md); a studio can override any of it
with a JSON profile (ExportOptions.ld_profile).

### 3DEqualizer (JSON + import script)

3DEqualizer hand-over: an open JSON interchange file plus an import script.

We never read or write 3DE's own project format.  Instead:

* `<name>.rjx.json` - RexJaw interchange, documented below, readable by any tool;
* `<name>_3de_import.py` - a script the artist runs inside 3DEqualizer4
  (Python console, or installed as a custom script) that builds cameras,
  lenses, point groups, points, 2D tracks, 3D positions and the camera path
  through 3DE's public `tde4` Python API.  It looks for the JSON next to
  itself.  The script is written from the public API documentation and is
  UNTESTED INSIDE 3DE (not available on the build machine).  Every API call
  goes through a guard that reports a missing or changed function instead of
  stopping the import.

Interchange file (format "rexjaw-interchange", version 1):

    {"format": "rexjaw-interchange", "version": 1, "units": "cm",
     "cameras": [{"id", "name", "footage" (#### pattern), "first", "last", "fps",
                  "width", "height", "pixel_aspect", "filmback_cm": [w, h],
                  "lens": {"name", "model", "focal_cm", "focus_cm", "center_offset_cm",
                           "squeeze", "distortion": {param: value},
                           "animated": {param: [[frame, value], ...]}},
                  "frames": [plate frames], "focal_cm": [per frame],
                  "position": [[x, y, z] per frame], "rotation": [3x3 per frame],
                  "euler_deg": [[rx, ry, rz] per frame], "rotation_order": "ZXY"}],
     "groups": [{"id", "name", "kind", "frames", "position", "rotation",   (object groups)
                 "points": [{"id", "name", "color", "weight", "passive", "solved",
                             "position" (group space), "survey", "survey_position",
                             "tracks": {camera_id: [[frame, x, y, status], ...]}}]}]}

2D positions in "tracks" are 3DE-style: normalised 0..1, origin bottom-left
(x = px / width, y = 1 - py / height).  status is "keyframe" or "tracked".
Matrices are camera-to-world (or group local-to-world), row-major.

### 2D Tracks, one text file per point

2D track exports for compositing trackers.

Format "tracks" - one plain text file per point, `<stem>_<point>.txt`:

    # RexJaw 2D track 1
    # point "Point 1"
    # camera "Camera 1"
    # plate 1920 1080
    # origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5
    # frame x y keyed
    1001 512.25 300.5 1
    1002 513.0 301.25 0

Bottom-left pixel origin is what Nuke's trackers and most compositors use.
Only valid frames are written; frames are shot frames plus the frame shift.

Format "tracks_ae" - After Effects keyframe data, one file per point
(`<stem>_<point>.txt`): paste it onto a layer's Position. Pixels with the
origin top-left (After Effects' own), frames counted from the first exported
frame (comp frame 0).

Format "tracks3de" - the common matchmove 2D interchange layout, one file for
all points (plain numbers, no comments):

    <number of points>
    <point name>
    <colour index, always 0>
    <number of frames>
    <frame> <x> <y>                (repeated; pixels, origin bottom-left)
    ...

### 2D Tracks, After Effects keyframe data

2D track exports for compositing trackers.

Format "tracks" - one plain text file per point, `<stem>_<point>.txt`:

    # RexJaw 2D track 1
    # point "Point 1"
    # camera "Camera 1"
    # plate 1920 1080
    # origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5
    # frame x y keyed
    1001 512.25 300.5 1
    1002 513.0 301.25 0

Bottom-left pixel origin is what Nuke's trackers and most compositors use.
Only valid frames are written; frames are shot frames plus the frame shift.

Format "tracks_ae" - After Effects keyframe data, one file per point
(`<stem>_<point>.txt`): paste it onto a layer's Position. Pixels with the
origin top-left (After Effects' own), frames counted from the first exported
frame (comp frame 0).

Format "tracks3de" - the common matchmove 2D interchange layout, one file for
all points (plain numbers, no comments):

    <number of points>
    <point name>
    <colour index, always 0>
    <number of frames>
    <frame> <x> <y>                (repeated; pixels, origin bottom-left)
    ...

### 2D Tracks, matchmove text layout

2D track exports for compositing trackers.

Format "tracks" - one plain text file per point, `<stem>_<point>.txt`:

    # RexJaw 2D track 1
    # point "Point 1"
    # camera "Camera 1"
    # plate 1920 1080
    # origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5
    # frame x y keyed
    1001 512.25 300.5 1
    1002 513.0 301.25 0

Bottom-left pixel origin is what Nuke's trackers and most compositors use.
Only valid frames are written; frames are shot frames plus the frame shift.

Format "tracks_ae" - After Effects keyframe data, one file per point
(`<stem>_<point>.txt`): paste it onto a layer's Position. Pixels with the
origin top-left (After Effects' own), frames counted from the first exported
frame (comp frame 0).

Format "tracks3de" - the common matchmove 2D interchange layout, one file for
all points (plain numbers, no comments):

    <number of points>
    <point name>
    <colour index, always 0>
    <number of frames>
    <frame> <x> <y>                (repeated; pixels, origin bottom-left)
    ...

### 2D Tracks, Nuke Tracker4 node

2D track exports for compositing trackers.

Format "tracks" - one plain text file per point, `<stem>_<point>.txt`:

    # RexJaw 2D track 1
    # point "Point 1"
    # camera "Camera 1"
    # plate 1920 1080
    # origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5
    # frame x y keyed
    1001 512.25 300.5 1
    1002 513.0 301.25 0

Bottom-left pixel origin is what Nuke's trackers and most compositors use.
Only valid frames are written; frames are shot frames plus the frame shift.

Format "tracks_ae" - After Effects keyframe data, one file per point
(`<stem>_<point>.txt`): paste it onto a layer's Position. Pixels with the
origin top-left (After Effects' own), frames counted from the first exported
frame (comp frame 0).

Format "tracks3de" - the common matchmove 2D interchange layout, one file for
all points (plain numbers, no comments):

    <number of points>
    <point name>
    <colour index, always 0>
    <number of frames>
    <frame> <x> <y>                (repeated; pixels, origin bottom-left)
    ...

### USD

USD scene (.usda, plain text USD) for any USD-reading package.

Layout::

    /<shot>                      Xform, the scene root (default prim)
        /<camera>                Camera: xformOp:transform and focalLength
                                 keyed every frame, apertures in mm
        /<group>                 Xform per point group (keyed when it moves)
            /<point>             Xform with a translate: one locator per point
        /<mesh>                  Mesh (points, faces) at its first-frame place

USD is Y-up with cameras looking down -Z like RexJaw, so matrices go over
unchanged (written row-major as USD expects). Camera apertures and focal
lengths are in millimetres, the USD convention; lengths are in the export
units with ``metersPerUnit`` set to match.

## Re-reading (`rexjaw.core.export.readback`)

Read our own exported files back, to verify exports frame by frame.

Each reader interprets the file the way its host package does (its
transform rules, film-back and field-of-view rules) and returns a `HostScene`:

    cameras[name] = HostCamera(frames, matrices (n,4,4) camera-to-world in
                    the file's units and Y-up, channels (n,6) as written,
                    focal (n,), fx/fy/cx/cy per frame in plate pixels)
    points[name]  = (n, 3) world positions per frame (Y-up, file units)

`verify(project, fmt, path, options)` exports, re-reads and compares against
the scene: camera channels (in the scene's own rotation order and units) and
the projection of every point against `scene_eval.project_world`.
These readers cover the subset of each format that our writers produce; they
are not general importers.
