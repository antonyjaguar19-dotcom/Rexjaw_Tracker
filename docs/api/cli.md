# Command line (`python -m rexjaw.cli`)

Command-line batch mode.  Needs no display: nothing here imports Qt.

    python -m rexjaw.cli <command> [options]

Commands:
    formats                         list export formats
    demo OUT.rjt                    write a solved synthetic shot (with an EXR plate)
    info PROJECT [--json]           cameras, lenses, groups, points, solve state
    solve PROJECT [--out P]         solve and save (in place unless --out)
    render-ud PROJECT --out PAT     undistorted plate frames (#### in PAT)
    render KIND PROJECT --out PAT   redistort | overlay | playblast | ud
    stmap PROJECT --out FOLDER      undistort/redistort STMap EXRs
    export PROJECT --format F --out PATH [--verify]
    run SCRIPT [PROJECT] [--save]   run a Python script with `session` in scope

Exit codes: 0 success, 1 failure, 2 bad arguments, 3 feature not available,
4 project cannot be opened, 5 verification failed, 130 cancelled (Ctrl+C).

```text
usage: python -m rexjaw.cli [-h] [-q]
                            {formats,demo,info,solve,render-ud,render,stmap,export,run} ...

RexJaw Tracker batch mode.

positional arguments:
  {formats,demo,info,solve,render-ud,render,stmap,export,run}
    formats             list export formats
    demo                write a solved synthetic shot with an EXR plate
    info                describe a project
    solve               solve cameras/objects/points and save
    render-ud           undistorted plate
    render              any plate render
    stmap               STMap EXRs
    export              export the scene
    run                 run a Python script with `session` (and `project`) defined

options:
  -h, --help            show this help message and exit
  -q, --quiet           no progress output

```

## formats

```text
usage: python -m rexjaw.cli formats [-h]

options:
  -h, --help  show this help message and exit

```

## demo

```text
usage: python -m rexjaw.cli demo [-h] [--frames FRAMES] [--size SIZE] [--lens-model LENS_MODEL]
                                 [--distortion PARAM=VALUE]
                                 out

positional arguments:
  out                   project path; the plate goes into <folder>/plate

options:
  -h, --help            show this help message and exit
  --frames FRAMES
  --size SIZE           plate WxH
  --lens-model LENS_MODEL
                        e.g. radial_standard_deg4
  --distortion PARAM=VALUE

```

## info

```text
usage: python -m rexjaw.cli info [-h] [--json] project

positional arguments:
  project

options:
  -h, --help  show this help message and exit
  --json

```

## solve

```text
usage: python -m rexjaw.cli solve [-h] [--out OUT]
                                  [--mode {free,nodal,fixed_position,nodal_offset}]
                                  [--solve-focal] [--animated-focal]
                                  [--zoom-smoothness ZOOM_SMOOTHNESS] [--rolling-shutter]
                                  [--lens-center] [--stereo] [--distortion NAMES]
                                  [--loss {huber,cauchy,none}] [--max-iterations MAX_ITERATIONS]
                                  [--no-points] [--refine] [--frames FRAMES]
                                  [--max-error MAX_ERROR] [--fail-on-warning] [-q]
                                  project

positional arguments:
  project

options:
  -h, --help            show this help message and exit
  --out OUT             save to this file instead of in place
  --mode {free,nodal,fixed_position,nodal_offset}
  --solve-focal         solve the focal length
  --animated-focal      zoom: solve the focal per frame (with --solve-focal)
  --zoom-smoothness ZOOM_SMOOTHNESS
                        animated focal smoothness weight
  --rolling-shutter     solve the rolling shutter readout
  --lens-center         solve the lens centre
  --stereo              solve stereo interocular / convergence
  --distortion NAMES    lens parameters to solve, e.g. "Distortion, Quartic Distortion"
                        (repeatable)
  --loss {huber,cauchy,none}
                        robust loss
  --max-iterations MAX_ITERATIONS
  --no-points           keep the 3D points as they are
  --refine              start from the current solve
  --frames FRAMES       FIRST-LAST shot frames
  --max-error MAX_ERROR
                        exit 5 when the average error is above this (px)
  --fail-on-warning     exit 5 when the solver reports a warning (warnings are always printed to
                        stderr)
  -q, --quiet

```

## render-ud

```text
usage: python -m rexjaw.cli render-ud [-h] --out OUT [--camera CAMERA] [--frames FRAMES] [-q]
                                      [--filter {bilinear,nearest,bicubic,lanczos}]
                                      [--no-overscan] [--float]
                                      project

positional arguments:
  project               project file (.rjt)

options:
  -h, --help            show this help message and exit
  --out OUT             output pattern with ####, e.g. out/ud.####.exr (.exr .jpg .png)
  --camera CAMERA       camera name or id (default: first)
  --frames FRAMES       FIRST-LAST plate frames (default: the camera range)
  -q, --quiet
  --filter {bilinear,nearest,bicubic,lanczos}
  --no-overscan         keep the plate size (crops)
  --float               32-bit EXR instead of half

```

## render

```text
usage: python -m rexjaw.cli render [-h] --out OUT [--camera CAMERA] [--frames FRAMES] [-q]
                                   [--filter {bilinear,nearest,bicubic,lanczos}] [--no-overscan]
                                   [--float] [--input INPUT] [--movie] [--shot SHOT]
                                   {ud,redistort,overlay,playblast} project

positional arguments:
  {ud,redistort,overlay,playblast}
  project               project file (.rjt)

options:
  -h, --help            show this help message and exit
  --out OUT             output pattern with ####, e.g. out/ud.####.exr (.exr .jpg .png)
  --camera CAMERA       camera name or id (default: first)
  --frames FRAMES       FIRST-LAST plate frames (default: the camera range)
  -q, --quiet
  --filter {bilinear,nearest,bicubic,lanczos}
  --no-overscan         keep the plate size (crops)
  --float               32-bit EXR instead of half
  --input INPUT         redistort: CG sequence (####) at the overscan size
  --movie               overlay/playblast: also write a .mov
  --shot SHOT           playblast burn-in shot name

```

## stmap

```text
usage: python -m rexjaw.cli stmap [-h] --out OUT [--camera CAMERA] [--frames FRAMES] [-q]
                                  [--base BASE] [--no-undistort] [--no-redistort] [--no-overscan]
                                  project

positional arguments:
  project          project file (.rjt)

options:
  -h, --help       show this help message and exit
  --out OUT        output folder
  --camera CAMERA  camera name or id (default: first)
  --frames FRAMES  FIRST-LAST plate frames (default: the camera range)
  -q, --quiet
  --base BASE      file name base (default: camera name)
  --no-undistort
  --no-redistort
  --no-overscan

```

## export

```text
usage: python -m rexjaw.cli export [-h] --format FORMAT --out OUT [--camera CAMERA]
                                   [--frames FRAMES] [--shift SHIFT] [--units {mm,cm,m,in,ft}]
                                   [--scale SCALE] [--plate PLATE] [--resolution RESOLUTION]
                                   [--stmap STMAP] [--ld-profile LD_PROFILE] [--solved-only]
                                   [--no-meshes] [--verify]
                                   project

positional arguments:
  project

options:
  -h, --help            show this help message and exit
  --format FORMAT       see `formats`
  --out OUT
  --camera CAMERA       camera name or id (repeatable; default all)
  --frames FRAMES       FIRST-LAST shot frames
  --shift SHIFT         add to every frame written
  --units {mm,cm,m,in,ft}
                        default: the format's units
  --scale SCALE
  --plate PLATE         plate path to reference instead of the footage
  --resolution RESOLUTION
                        WxH plate size override
  --stmap STMAP         Nuke: undistort STMap path
  --ld-profile LD_PROFILE
                        Nuke: JSON lens-node mapping
  --solved-only
  --no-meshes
  --verify              re-read the file and check it (exit 5 if off)

```

## run

```text
usage: python -m rexjaw.cli run [-h] [--save [SAVE]] script [project]

positional arguments:
  script
  project

options:
  -h, --help     show this help message and exit
  --save [SAVE]  save the project afterwards (optionally to a path)

```
