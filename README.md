# RexJaw Tracker

**A matchmove workstation for VFX: 2D tracking, lens distortion, camera and object
solving, lineup and export to every major 3D package.**

RexJaw is written from scratch in Python (PySide6) with a C++17 maths core. It has
its own look: graphite panels, a teal accent, the main menus and workspace tabs
along the top and a slim transport bar along the bottom. Its menus and workflow
follow the conventions matchmove artists already know from 3DEqualizer, and a
**3DE Classic** look is kept as a template for artists who want that layout. See
[How RexJaw relates to 3DEqualizer](#how-rexjaw-relates-to-3dequalizer) for what
that means and what it does not.

![Lineup environment](docs/images/lineup.jpg)

> **Status: beta.** Windows only for now. Expect rough edges; see
> [docs/BETA_NOTES.md](docs/BETA_NOTES.md).

---

## Features

**Tracking**
- Manual tracking: pattern, marker and corner modes; forward, backward and
  both-direction tracking; one-frame steps, keyframes, splined gaps
- Autotracking with spline masks; track deformation, buffering and key editing
- Point Browser, Object Browser and Deviation Browser; point sets and groups

**Lens**
- Lens models written from the published equations: classic 3DE-style radial,
  radial with decentering, anamorphic (degree 4 and 6, with rotation and squeeze),
  fisheye
- Dynamic distortion keyed by focus distance or focal length, solved per frame
- Step-by-step lens calibration from a checkerboard (found automatically, at any size)
  or from straight edges in the shot; see [Lens calibration](#lens-calibration)
- The six models match the LD_3DE4 nodes in Nuke to about 0.0001 px; export the node
  or ST-maps. Lens library

**Solving**
- Camera, object and mocap point groups in one bundle adjustment
- Fixed, animated (zoom) and solved focal length; rolling shutter; survey,
  distance, line and plane constraints
- **Track and Solve** (Calc menu, Ctrl+Alt+C): tracks and solves together, cuts what does
  not fit one camera move, finds lost points again and repeats
- **Check Shot**: how sure the camera is on each frame, the weak frames and why
- Distant points stay in the solve and are marked as weak in depth
- Parameter Adjustment (brute force and adaptive), LSF finetuning,
  outlier search, pivot editing, network calculation

**Scene and lineup**
- Lineup environment with poses, plate grid, horizon, wipe and difference compare
- 3D Orientation with OBJ / LIDAR / Alembic models, geo lines, materials and textures
- Camera Size slider, so that the camera model fits scenes of any scale
- Curve Editor and Timeline Editor for every channel

**Export**
- Maya, Nuke, Blender, Houdini, Flame, FBX, USD, Alembic, After Effects tracks,
  3DE-compatible track and lens files
- A public Python API (`rexjaw.api.Session`) and a Python console

## Screenshots

| | |
|---|---|
| ![Track](docs/images/basic.jpg) **Track** - tracking with the browsers | ![Orient](docs/images/orientation.jpg) **Orient** - 3D orientation |
| ![Lens](docs/images/edit_distortion.jpg) **Lens** - calibration from a chart | ![Motion Curves](docs/images/motion_curves.jpg) **Motion Curves** |

## Lens calibration

The Lens environment (F3) has a guide beside the plate with two ways to measure a lens:

- **Grid Chart**: *Find Chart* lays the grid over a checkerboard. Where the chart runs
  out of the image the grid goes on outside. *Calculate Lens* solves the distortion,
  and the focal length when the chart is seen at an angle.
- **Straight Lines**: no chart needed. Click both ends of edges that are straight in
  reality; each line follows its edge. *Calculate Lens* finds the distortion that makes
  them straight and marks a line that does not fit. Lines do not show the focal length.

Both report how good the fit is, and *Show Undistorted Plate* lets you check it.

![Lens calibration from straight lines](docs/images/lens_lines.jpg)

On computer-made plates with a known 24 mm lens the chart gives the distortion to about
0.1 px and the focal length to 0.01 mm; lines on a building give the distortion to
within 1 px. `tools/make_lens_test_plates.py` makes these plates.

## Looks

| Look | What it is |
|---|---|
| **RexJaw** (default) | Graphite panels, Inter lettering (Segoe UI where Inter is not installed), rounded flat controls, teal for whatever is on, selected or current. Main menus and the workspace tabs (Track, Autotrack, Lens, Solve, Orient, Lineup, Overview) along the top; transport, frame field and time deck in one slim bar along the bottom. |
| **3DE Classic** (template) | The 3DEqualizer-style layout: mid greys, italic lettering, orange script entries, main menus and the large frame deck along the bottom. |
| **Grey card**, **Dark room** | The older plain looks. |

Switch in **Options > Preferences > Look**; the window changes at once, nothing is
restarted. Every menu, button, panel and shortcut is the same in every look.

![3DE Classic look](docs/images/classic.jpg)

## Accuracy

Six shots were rendered in Blender with known cameras and lenses, then solved end
to end from the same 2D tracks in RexJaw and in a licensed copy of 3DEqualizer4 R8.
Median errors against the true camera:

| Shot | RexJaw camera | RexJaw focal | 3DE camera | 3DE focal |
|---|---|---|---|---|
| Easy dolly | 0.21 cm | 0.003 mm | 0.71 cm | 0.021 mm |
| Motion blur | 0.06 cm | 0.001 mm | 1.03 cm | 0.004 mm |
| Rolling shutter | 0.24 cm | 0.002 mm | 1.02 cm | 0.016 mm |
| Animated distortion | 0.17 cm | 0.002 mm | 0.25 cm | 0.007 mm |

The 3DE runs were driven from scripts, so some 3DE tools (its own Parameter
Adjustment window, Calculate Zoom Curve) were replaced by script stand-ins; 3DE run
by hand may do better. Method, all six shots and the caveats are in
[docs/QC_3DE_VS_REXJAW.md](docs/QC_3DE_VS_REXJAW.md).

The same kind of test from the plate alone, with RexJaw's own tracker and no clean-up by
hand, before and after the December 2026 upgrade (camera error, and how many of 144 tracks
slid off their feature):

| Shot | Before | After | Tracks off before | Tracks off after |
|---|---|---|---|---|
| Easy dolly | 17 cm | 0.21 cm | 12 | 3 |
| Motion blur | failed | 0.26 cm | 113 | 0 |
| Rolling shutter, whip pans | failed | 0.72 cm | 123 | 4 |
| Animated distortion | 15 cm | 0.20 cm | 12 | 5 |
| Zoom | 22 cm | 0.33 cm | 6 | 1 |
| Zoom with lens change | 17 cm | 0.27 cm | 9 | 1 |

These shots are computer-made and the new tracker was developed on them, so expect less on
real footage. Numbers change from run to run (blur 0.26 to 0.66 cm). 3DE's tracker was not
measured. The plan, scripts and results are in
[docs/upgrade_2026-12](docs/upgrade_2026-12/PLAN.md).

## Getting started (Windows)

You need Windows 10 or 11 (64 bit), [Python 3.11](https://www.python.org/downloads/),
a graphics card with OpenGL 3.3, and
[Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) with
"Desktop development with C++" to build the maths core.

1. Run `setup_rexjaw.bat` once. It makes a Python environment in the folder,
   installs the packages and builds the core. Run it again after an update.
2. Start RexJaw with `run_rexjaw.bat`.

Without Build Tools RexJaw still works and gives the same numbers, but tracking,
lenses and solving are much slower; it says so when it starts.

The same by hand, and the tests:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\build_core.py
.venv\Scripts\python.exe -m rexjaw
.venv\Scripts\python.exe -m pytest -q
```

`requirements.txt` names the exact versions RexJaw is tested with.

## Project files

`shot.rjt` is JSON and holds the scene. `shot.rjt.npz` sits beside it and holds the
track arrays. Keep the two together.

How your work is kept safe:

- **Autosave** writes a recovery copy every few minutes (Options > Preferences). After a
  crash RexJaw offers it when it starts again; nothing is deleted until you say so.
- **Backups**: "Save Backups of Current Project" in the Preferences keeps older copies
  beside the project, `shot.rjt~1` being the newest. Open one with Open... and the file
  type "RexJaw backup".
- A save that fails (full disk, file in use) leaves the project on disk as it was.

## When something goes wrong

The **Log** panel shows warnings and errors; its button **Open Log Folder** opens
`%APPDATA%\RexJawTracker\logs`. There is one log per session, and a `..._crash.txt` for
each crash. Attach both to a bug report. They stay on your machine (they can contain
file names).

## Repository layout

| Path | Contents |
| --- | --- |
| `cpp/` | C++ maths core (`rexjaw._core`), bound with pybind11 |
| `rexjaw/core/` | Scene model, solver, lens models, undo, project files. No Qt |
| `rexjaw/api/` | Public Python API (`Session`). The UI uses only this |
| `rexjaw/ui/` | Qt windows and panels |
| `tests/` | pytest suite |
| `tools/` | Build, QA and comparison scripts |
| `docs/` | Design notes, QA reports, API reference ([docs/api](docs/api)) |

---

## How RexJaw relates to 3DEqualizer

RexJaw is **not a crack, patch, clone of the binary or redistribution of
3DEqualizer.** A crack modifies a program or removes its licence protection so it
runs without paying for it. RexJaw does nothing of the kind: it is a separate
program, written from scratch, that runs on a machine with no 3DEqualizer installed
and never touches 3DEqualizer's files or licensing.

What RexJaw does and does not contain:

| | |
|---|---|
| **Code** | All of RexJaw's code is original. It contains no 3DEqualizer code, libraries, binaries, licence checks or keys. |
| **Reverse engineering** | None. 3DEqualizer's program files were never decompiled, disassembled or patched. |
| **Assets** | No 3DEqualizer icons, images, fonts, help text, manuals or bundled scripts are included. RexJaw has its own name and logo. |
| **Lens maths** | Lens models are written from published mathematical descriptions. No source code from Science-D-Visions' Lens Distortion Plugin Kit (LDPK) is included; see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md). |
| **Interoperability** | RexJaw reads and writes common exchange formats (tracks, lens files, OBJ, FBX, USD, Alembic...). The optional script `rexjaw/core/tde/tde4_export_scene.py` runs inside a user's own licensed 3DEqualizer and uses only its documented Python API to export a scene. |
| **Familiar layout** | Menu names, panel names and the order of the workflow follow 3DEqualizer, so that artists trained on it feel at home; the optional 3DE Classic look also follows its layout. This is the same practice as other tools that offer familiar keymaps and layouts. The default look, the menus, panels and drawing are RexJaw's own implementation. |
| **Comparisons** | Accuracy comparisons were made with a licensed copy of 3DEqualizer4, as any user may compare two tools. |

**Trademarks.** 3DEqualizer is a trademark of Science-D-Visions. RexJaw is an
independent project and is not affiliated with, endorsed by or sponsored by
Science-D-Visions. The name 3DEqualizer is used here only to describe compatibility
and familiarity.

*This section describes how the project was built. It is not legal advice; anyone
planning a commercial release should have it reviewed by a lawyer in their own
jurisdiction.*

## Licence

No licence has been chosen yet. Until one is added, all rights are reserved by the
author.
