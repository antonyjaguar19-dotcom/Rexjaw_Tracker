"""A solved synthetic shot with a plate on disk, for tests, demos and the CLI.

    python -m rexjaw.cli demo out_folder/shot.rjt

Built on the solver team's `rexjaw.core.solve.synthetic` (a static set plus a
door swinging on a hinge, tracked with noise); the known answer is written
into the scene as if a solve had produced it: camera curves, the door's pivot
and motion curves, solved point positions.  A procedural EXR plate sequence is
written next to the project so renders have something to work on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.api import Session
from rexjaw.core.scene import Curve


def plate_image(w: int, h: int, frame: int) -> np.ndarray:
    """Checkerboard with a frame-dependent gradient (float RGBA, linear)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    check = ((x // 16 + y // 16) % 2).astype(np.float32)
    img = np.empty((h, w, 4), np.float32)
    img[..., 0] = 0.15 + 0.6 * check * (x / w)
    img[..., 1] = 0.15 + 0.6 * check * (y / h)
    img[..., 2] = 0.2 + 0.05 * (frame % 10)
    img[..., 3] = 1.0
    return img


def solved_shot(folder: str | Path | None = None, n_frames: int = 12, width: int = 320, height: int = 180,
                first: int = 1001, lens_model: str = "", distortion: dict | None = None,
                noise: float = 0.0) -> Session:
    """Session with a solved camera, a camera group, a moving object group and a
    cube; with `folder`, also an EXR plate there and the project saved as shot.rjt."""
    from rexjaw.core.solve import synthetic as S
    from rexjaw.core.solve.transforms import compose, euler_to_matrix, invert

    hinge = np.array([-50.0, 0.0, -400.0])
    P0 = compose(np.eye(3), hinge)

    def theta(s):
        return -70.0 * max(0.0, (s - 1) / (n_frames - 1)) ** 1.2

    def motion(s):
        return P0 @ compose(euler_to_matrix([0.0, theta(s), 0.0], "ZXY")) @ invert(P0)

    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.linspace(5, 85, 3), np.linspace(-90, 90, 3))
    door = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)] @ euler_to_matrix([0, 40.0, 0]).T + hinge
    static = S.box_points(rng, 24)
    pose = S.free_move(n_frames)
    cam = S.SynthCamera("Cam", np.arange(1, n_frames + 1), pose, focal=lambda s: 30.0 + 0.5 * s,
                        W=width, H=height)
    s, truth = S.build([cam], [S.SynthGroup("camera", static, name="Set"),
                               S.SynthGroup("object", door, motion, name="Door")],
                       noise=noise, seed=3)
    camn = s.project.cameras[0]
    lens = s.project.lenses[0]
    # Shift the camera to plate frames starting at `first`.
    off = first - 1
    tr = truth["cameras"]["Cam"]
    frames = tr["frames"] + off
    edits = [(camn.id, "first_frame", int(frames[0])), (camn.id, "last_frame", int(frames[-1])),
             (camn.id, "width", width), (camn.id, "height", height)]
    s.set_attrs(edits, "Plate")
    for i, ch in enumerate(("tx", "ty", "tz")):
        s.set_curve(camn.id, ch, Curve(frames, tr["C"][:, i]))
    for i, ch in enumerate(("rx", "ry", "rz")):
        s.set_curve(camn.id, ch, Curve(frames, tr["angles"][:, i]))
    s.set_curve(camn.id, "focal", Curve(frames, tr["focal"]))
    # Retime the 2D tracks to the plate frames.
    from rexjaw.api import SetResult
    from rexjaw.core.scene import Track2D

    results = []
    for g in s.project.groups:
        for p in g.points:
            for cid, t in list(p.tracks.items()):
                s.set_track(p.id, cid, Track2D(t.frames + off, t.xy, t.valid, t.keyed))
            pos = truth["points"].get(p.id)
            if pos is not None:
                results += [SetResult(p.id, "pos", tuple(pos)), SetResult(p.id, "solved", True)]
    s.batch("Solve (synthetic truth)", results)
    door_g = next(g for g in s.project.groups if g.kind == "object")
    s.set_attr(door_g.id, "pivot_pos", tuple(hinge))
    # Group curves are in shot frames: shot = camera frame (offset 0, rate 1).
    s.set_curve(door_g.id, "ry", Curve(frames, [theta(f - off) for f in frames]))
    if lens_model:
        s.set_attr(lens.id, "model", lens_model)
        if distortion:
            s.set_data(lens.id, "distortion", dict(distortion))
    s.add_mesh("primitive:cube", name="Crate", translate=(0.0, 0.0, -500.0))
    s.project.name = "demo_shot"
    if folder is not None:
        from rexjaw.core import image_io

        folder = Path(folder)
        plates = folder / "plate"
        plates.mkdir(parents=True, exist_ok=True)
        for f in frames:
            image_io.write(str(plates / f"plate.{int(f):04d}.exr"), plate_image(width, height, int(f)))
        s.set_footage(camn.id, str(plates / f"plate.{int(frames[0]):04d}.exr"))
        s.save(folder / "shot.rjt")
    return s
