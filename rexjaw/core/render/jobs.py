"""Render jobs: undistort, redistort, STMaps, wireframe+cones overlay, playblast.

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
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from rexjaw.core.render.sampling import FILTERS, frame_path, read_image, read_plate, sample, write_image
from rexjaw.core.scene import Camera, Project

KINDS = {
    "ud": "Undistorted plate",
    "redistort": "Redistort CG to plate",
    "stmap": "STMaps (undistort / redistort)",
    "overlay": "Wireframe and cones overlay",
    "playblast": "Playblast with burn-in",
}


class Cancelled(Exception):
    pass


@dataclass
class RenderSettings:
    """Options for every render kind (each kind uses the ones it needs).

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
    """

    output: str = ""
    camera_id: str = ""
    first: int | None = None
    last: int | None = None
    filter: str = "bilinear"
    overscan: bool = True
    half: bool = True
    input: str = ""
    stmap_base: str = ""
    stmap_undistort: bool = True
    stmap_redistort: bool = True
    wireframe: bool = True
    cones: bool = True
    points: bool = True
    cone_size: float = 0.0          # scene units; 0 = automatic (2% of the point spread)
    burn_in: bool = True
    shot_name: str = ""
    movie: bool = False
    fps: float = 0.0                # 0 = camera fps
    scale: float = 1.0              # overlay/playblast output size factor

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RenderSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


@dataclass
class RenderResult:
    files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    box: tuple[int, int, int, int] | None = None


def find_camera(project: Project, cid: str) -> Camera:
    for c in project.cameras:
        if not cid or c.id == cid or c.name == cid:
            return c
    raise ValueError(f"no camera {cid!r}" if cid else "the project has no camera")


class RenderJob:
    kind = ""

    def __init__(self, project: Project, settings: RenderSettings):
        if settings.filter not in FILTERS:
            raise ValueError(f"unknown filter {settings.filter!r}; choose from {FILTERS}")
        self.project = project
        self.s = settings
        self.camera = find_camera(project, settings.camera_id)
        from rexjaw.core.geometry.xform import lens_of, plate_size

        self.lens = lens_of(project, self.camera)
        self.width, self.height = plate_size(project, self.camera)
        first = settings.first if settings.first is not None else self.camera.first_frame
        last = settings.last if settings.last is not None else self.camera.last_frame
        if last < first:
            raise ValueError(f"frame range {first}-{last} is empty")
        self.frames = list(range(int(first), int(last) + 1))

    @property
    def title(self) -> str:
        return f"{KINDS[self.kind]}: {self.camera.name} {self.frames[0]}-{self.frames[-1]}"

    # lens helpers -------------------------------------------------------
    def model_params_ctx(self, frame: int):
        from rexjaw.core import lens as L

        model = L.get_model(self.lens.model if self.lens is not None else "none")
        return (model, L.lens_params(self.lens, frame, self.camera),
                L.lens_context(self.camera, self.lens, frame, self.width, self.height))

    def box(self) -> tuple[int, int, int, int]:
        """Output box of the undistorted image in ideal pixels (union over frames)."""
        if not self.s.overscan:
            return 0, 0, self.width, self.height
        from rexjaw.core.lens.stmap import overscan_box, union_box

        boxes = [overscan_box(*self.model_params_ctx(f)) for f in self._box_frames()]
        return union_box(boxes)

    def _box_frames(self):
        anim = self.lens is not None and (self.lens.dynamic or any(
            ch.startswith("dist:") or ch == "focal_mm" for ch in self.lens.curves)
            or "focal" in self.camera.curves)
        return self.frames if anim else self.frames[:1]

    def ud_source(self, frame: int, box) -> np.ndarray:
        """Plate positions (h', w', 2) for every pixel of the undistorted image."""
        from rexjaw.core.lens.stmap import eval_grid

        model, p, ctx = self.model_params_ctx(frame)
        x0, y0, x1, y1 = box
        return eval_grid(model, p, ctx, "distort", x0 + 0.5, y0 + 0.5, 1.0, 1.0, x1 - x0, y1 - y0)

    def rd_source(self, frame: int, box) -> np.ndarray:
        """Positions in the (overscan) undistorted image for every plate pixel."""
        from rexjaw.core.lens.stmap import eval_grid

        model, p, ctx = self.model_params_ctx(frame)
        src = eval_grid(model, p, ctx, "undistort", 0.5, 0.5, 1.0, 1.0, self.width, self.height)
        return src.astype(np.float64) - np.array([box[0], box[1]], np.float64)

    # running ------------------------------------------------------------
    def run(self, progress: Callable | None = None, cancel: Callable | None = None) -> RenderResult:
        res = RenderResult()
        self.prepare(res)
        n = len(self.frames)
        for i, f in enumerate(self.frames):
            if cancel is not None and cancel():
                raise Cancelled(f"cancelled after {i} of {n} frames")
            self.frame(f, res)
            if progress is not None:
                progress((i + 1) / n, f"frame {f} ({i + 1}/{n})")
        self.finish(res)
        return res

    def prepare(self, res: RenderResult) -> None:
        pass

    def frame(self, f: int, res: RenderResult) -> None:
        raise NotImplementedError

    def finish(self, res: RenderResult) -> None:
        pass

    def out(self, f: int) -> str:
        if not self.s.output:
            raise ValueError("no output path")
        return frame_path(self.s.output, f)


def _box_attrs(job, box) -> dict:
    return {"rexjaw/overscan_box": " ".join(map(str, box)),
            "rexjaw/plate_size": f"{job.width} {job.height}",
            "rexjaw/lens_model": job.lens.model if job.lens is not None else "none"}


class UndistortJob(RenderJob):
    kind = "ud"

    def prepare(self, res):
        res.box = self._box = self.box()
        self._out8 = not self.s.output.lower().endswith(".exr")
        self._display = display_transform(self.camera) if self._out8 else None
        x0, y0, x1, y1 = self._box
        res.notes.append(f"output {x1 - x0}x{y1 - y0} (plate {self.width}x{self.height}), "
                         f"overscan box {self._box}, filter {self.s.filter}")

    def render(self, f: int) -> np.ndarray:
        return sample(read_plate(self.camera, f), self.ud_source(f, self._box), self.s.filter)

    def frame(self, f, res):
        img = self.render(f)
        if self._display is not None:
            img = self._display(img)
        res.files.append(write_image(self.out(f), img, self.s.half, _box_attrs(self, self._box)))


class RedistortJob(RenderJob):
    kind = "redistort"

    def prepare(self, res):
        if not self.s.input:
            raise ValueError("redistort needs an input CG sequence (####)")
        res.box = self._box = self.box()
        x0, y0, x1, y1 = self._box
        res.notes.append(f"input is expected at {x1 - x0}x{y1 - y0} (the overscan size)")

    def frame(self, f, res):
        cg = read_image(frame_path(self.s.input, f))
        x0, y0, x1, y1 = self._box
        if cg.shape[1] != x1 - x0 or cg.shape[0] != y1 - y0:
            # Accept a CG render made at a different resolution of the same box.
            sx, sy = cg.shape[1] / (x1 - x0), cg.shape[0] / (y1 - y0)
            src = self.rd_source(f, self._box) * np.array([sx, sy])
        else:
            src = self.rd_source(f, self._box)
        res.files.append(write_image(self.out(f), sample(cg, src, self.s.filter), self.s.half))


class STMapJob(RenderJob):
    kind = "stmap"

    def run(self, progress=None, cancel=None):
        from rexjaw.core.lens.stmap import export_stmaps

        frames = self._box_frames() if len(self._box_frames()) == 1 and self.s.first is None \
            and self.s.last is None else self.frames
        fp = [(f, *self.model_params_ctx(f)[1:]) for f in frames]
        model = self.model_params_ctx(frames[0])[0]
        base = self.s.stmap_base or self.camera.name.replace(" ", "_")

        def prog(i, n):
            if progress is not None:
                progress(i / n, f"STMap {i}/{n}")
            return not (cancel is not None and cancel())

        paths, box = export_stmaps(model, fp, self.s.output, base, self.s.stmap_undistort,
                                   self.s.stmap_redistort, self.s.overscan, prog)
        if cancel is not None and cancel():
            raise Cancelled("cancelled")
        note = "static lens: one map pair (use it for every frame)" if len(frames) == 1 else \
            f"{len(frames)} frames"
        return RenderResult([str(p) for p in paths], [note, f"overscan box {box}"], box)


def display_transform(camera: Camera):
    """Input colour space -> display (OCIO), for 8-bit outputs; identity if unavailable."""
    try:
        from rexjaw.core.color import ColorManager

        cm = ColorManager()
        cs = camera.input_colorspace or cm.default_input(camera.footage or ".exr")
        disp = cm.default_display()
        lut = cm.display_lut(cs, disp, cm.default_view(disp))
    except Exception:
        return None

    def apply(img):
        out = img.copy()
        out[..., :3] = lut.apply(img[..., :3])
        return out
    return apply


# ------------------------------------------------------------- overlay / playblast


class OverlayJob(RenderJob):
    """Plate (display-referred) with mesh wireframes, cones on solved points and
    point markers, all drawn through the lens distortion.  8-bit images."""

    kind = "overlay"

    def prepare(self, res):
        from rexjaw.core.render import draw

        self._display = display_transform(self.camera)
        self._ctx = draw.OverlayContext.build(self.project, self.camera, self.s)
        self._movie = []

    def base(self, f):
        try:
            img = read_plate(self.camera, f)
        except (FileNotFoundError, ValueError, OSError):
            img = np.zeros((self.height, self.width, 4), np.float32)
            img[..., 3] = 1.0
        if self._display is not None:
            img = self._display(img)
        return np.clip(img[..., :3], 0, 1)

    def frame(self, f, res):
        from rexjaw.core.render import draw

        rgb = (self.base(f) * 255 + 0.5).astype(np.uint8)
        rgb = draw.overlay(rgb, self.project, self.camera, f, self.width, self.height, self.s, self._ctx)
        if self.kind == "playblast" and self.s.burn_in:
            rgb = draw.burn_in(rgb, self.project, self.camera, self.lens, f, self.s)
        if self.s.scale != 1.0:
            import cv2

            rgb = cv2.resize(rgb, (max(1, int(rgb.shape[1] * self.s.scale)), max(1, int(rgb.shape[0] * self.s.scale))),
                             interpolation=cv2.INTER_AREA)
        path = self.out(f)
        res.files.append(write_image(path, rgb.astype(np.float32) / 255.0))
        self._movie.append(path)

    def finish(self, res):
        if self.s.movie and self._movie:
            from rexjaw.core.render.movie import write_movie

            mov = str(Path(frame_path(self.s.output, self.frames[0])).with_suffix("")).rsplit(".", 1)[0] + ".mov"
            ok, note = write_movie(self._movie, mov, self.s.fps or self.camera.fps)
            if ok:
                res.files.append(mov)
            res.notes.append(note)


class PlayblastJob(OverlayJob):
    kind = "playblast"


JOBS = {"ud": UndistortJob, "redistort": RedistortJob, "stmap": STMapJob, "overlay": OverlayJob,
        "playblast": PlayblastJob}


def make_job(kind: str, project: Project, settings: RenderSettings) -> RenderJob:
    try:
        cls = JOBS[kind]
    except KeyError:
        raise ValueError(f"unknown render kind {kind!r}; choose from {sorted(JOBS)}") from None
    return cls(project, settings)
