# Plate renders (`rexjaw.core.render`)

Render jobs: undistort, redistort, STMaps, wireframe+cones overlay, playblast.

    from rexjaw.core.render.jobs import RenderSettings, make_job
    job = make_job("ud", project, RenderSettings(output="out/ud.####.exr"))
    result = job.run(progress=lambda frac, text: print(frac, text), cancel=lambda: False)

Every job runs frame by frame, calls `progress(fraction, text)` after each
frame and raises `Cancelled` as soon as `cancel()` returns True, so the UI runs
jobs on a worker thread and the CLI calls `run` directly.  No Qt here.

Distortion maps come from the lens team's `rexjaw.core.lens.stmap`
(eval_grid, overscan_box, export_stmaps): the undistorted render samples the
plate where the lens put each ideal pixel, using one overscan box (the union
over the frame range, so every frame has the same size).

## Render kinds

| Kind | What |
| --- | --- |
| `ud` | Undistorted plate |
| `redistort` | Redistort CG to plate |
| `stmap` | STMaps (undistort / redistort) |
| `overlay` | Wireframe and cones overlay |
| `playblast` | Playblast with burn-in |

## RenderSettings

Options for every render kind (each kind uses the ones it needs).

output:      file pattern with #### (frame number), e.g. "render/ud.####.exr";
             for "stmap" a folder (files <base>_undistort.####.exr ...).
camera_id:   camera id or name; "" = first camera.
first, last: plate frames; None = the camera's range.
filter:      bilinear | nearest | bicubic | lanczos.
overscan:    True = automatic overscan box (whole undistorted plate);
             False = keep the plate size (crops).
half:        EXR as 16-bit half (False = 32-bit float).
input:       redistort: the CG sequence rendered at the overscan size (####).
movie:       overlay/playblast: also write a .mov next to the frames.

| Field | Default |
| --- | --- |
| `output` | `''` |
| `camera_id` | `''` |
| `first` | `None` |
| `last` | `None` |
| `filter` | `'bilinear'` |
| `overscan` | `True` |
| `half` | `True` |
| `input` | `''` |
| `stmap_base` | `''` |
| `stmap_undistort` | `True` |
| `stmap_redistort` | `True` |
| `wireframe` | `True` |
| `cones` | `True` |
| `points` | `True` |
| `cone_size` | `0.0` |
| `burn_in` | `True` |
| `shot_name` | `''` |
| `movie` | `False` |
| `fps` | `0.0` |
| `scale` | `1.0` |

## Functions

### `make_job(kind: 'str', project: 'Project', settings: 'RenderSettings') -> 'RenderJob'`

*(no docstring yet)*

### `run(self, progress: 'Callable | None' = None, cancel: 'Callable | None' = None) -> 'RenderResult'`

*(no docstring yet)*

### `sample(img: 'np.ndarray', xy: 'np.ndarray', filt: 'str' = 'bilinear') -> 'np.ndarray'`

Sample (H, W, C) img at (h', w', 2) pixel positions -> (h', w', C) float32.

### `frame_path(pattern: 'str', frame: 'int') -> 'str'`

Replace a #### (or %04d) token with the frame number.

## Sampling

Resampling and image I/O for plate renders.

Coordinates are RexJaw plate pixels: top-left origin, first pixel centre at
(0.5, 0.5).  Outside the source image, samples are black with zero alpha.

Filters: "nearest", "bilinear" (exact, NumPy, float64 weights), "bicubic" and
"lanczos" (OpenCV `remap`, whose interpolation weights are quantised to 1/32
pixel).  The distortion maps themselves come from the lens team
(`rexjaw.core.lens.stmap.eval_grid`); this module only samples images.
