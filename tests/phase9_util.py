"""Synthetic solved shots for the Phase 9 tests (built with the solver's synthetic module)."""
import numpy as np

from rexjaw.core.scene import Curve
from rexjaw.core.solve import synthetic as syn


def write_camera_curves(cam_node, pose, frames):
    vals = np.array([np.r_[pose(f)[0], pose(f)[1]] for f in frames])
    for k, ch in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
        cam_node.curves[ch] = Curve(frames, vals[:, k])


def solved_shot(n_frames=20, n_points=25, seed=0, focal=35.0):
    """(session, truth, camera node, world points) with solved curves and points written directly."""
    pose = syn.free_move(n_frames)
    cam = syn.SynthCamera("Main", np.arange(1, n_frames + 1), pose, focal=lambda s: focal)
    pts = syn.box_points(np.random.default_rng(seed), n_points)
    s, truth = syn.build([cam], [syn.SynthGroup("camera", pts)], noise=0.0)
    node = s.project.cameras[0]
    node.width, node.height = 1920, 1080
    write_camera_curves(node, pose, list(range(1, n_frames + 1)))
    for p, X in zip(s.project.groups[0].points, pts):
        p.pos, p.solved, p.error_px = tuple(float(v) for v in X), True, 0.3
    return s, truth, node, pts
