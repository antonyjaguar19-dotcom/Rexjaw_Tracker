# RexJaw Tracker

Matchmove workstation: 2D tracking, lens and camera solving, object and pivot
solves, lineup and export. Python (PySide6) application with a C++17 maths core.

Status: **Phase 1** (footage, colour, 2D viewport, playback). See the build plan doc for all phases.

## Checks beyond the test suite

```bat
.venv\Scripts\python.exe tools\check_viewport_gl.py   :: GPU colour matches the CPU path
.venv\Scripts\python.exe tools\bench_phase1.py        :: 300-frame 4K EXR real-time playback gate
```

## Setup (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\build_core.py
```

Building the core needs Visual Studio Build Tools with the C++ workload.

## Run

```bat
run_rexjaw.bat
```

## Test

```bat
.venv\Scripts\python.exe -m pytest -q
```

## Layout

| Path | Contents |
| --- | --- |
| `cpp/` | C++ maths core (`rexjaw._core`), bound with pybind11 |
| `rexjaw/core/` | Scene model, undo commands, project files, config, autosave. No Qt |
| `rexjaw/api/` | Public Python API (`Session`). The UI uses only this |
| `rexjaw/ui/` | Qt windows and panels |
| `tests/` | pytest suite, including each phase's gate test |
| `tools/` | Build scripts |

## Project files

`shot.rjt` is JSON and holds the scene. `shot.rjt.npz` sits beside it and holds
track arrays. Keep the two together.

## Lens distortion

Lens models are written from the published equations. No LDPK source code is
included, pending written permission from Science-D-Visions.
