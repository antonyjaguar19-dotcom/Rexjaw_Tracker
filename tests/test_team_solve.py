"""The new tracker, Track and Solve, and the shot check, on small drawn plates."""
import cv2
import numpy as np
import pytest

import rexjaw.core.solve.synthetic as sy
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve.confidence import check
from rexjaw.core.track import data as D
from rexjaw.core.track.motion import PictureMotion, smear
from rexjaw.core.track.sure import Pictures, SureTracker, find_shutter

W, H, N = 640, 360, 14


def _texture(seed=0, w=1600, h=900):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for size in (2.5, 8, 25, 70):                   # details of every size, like a real picture
        g = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), size)
        out += (g - g.mean()) / g.std()
    return np.clip(out * 0.1 + 0.5, 0.02, 0.98)


def _path():
    """A pan that speeds up to 60 px a frame."""
    v = 60 * np.sin(np.linspace(0.2, 3.0, N - 1))
    return np.r_[0, np.cumsum(v)]


def _plate(shutter=0.0):
    tex, x = _texture(), _path()
    lin = tex ** 2.2
    out = {}
    for f in range(N):
        here = []
        for t in (np.linspace(-0.5, 0.5, 41) * shutter if shutter else [0.0]):
            a, b, c = x[max(f - 1, 0)], x[f], x[min(f + 1, N - 1)]
            at = b + (c - a) / 2 * t + (c - 2 * b + a) / 2 * t * t if 0 < f < N - 1 else b + (c - a) * t
            M = np.float32([[1, 0, at + 200], [0, 1, 200]])
            here.append(cv2.warpAffine(lin, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP))
        out[f] = np.clip(np.mean(here, 0), 0, 1) ** (1 / 2.2)
    return out, x


def _tracker(plate):
    pic, mo = Pictures(lambda f: plate.get(f)), PictureMotion(W, H)
    mo.measure(range(N), pic.small8)
    find_shutter(pic, mo, range(N))
    return SureTracker(pic, mo)


@pytest.mark.parametrize("shutter", [0.0, 0.5])
def test_follows_a_whip_pan_with_and_without_blur(shutter):
    plate, x = _plate(shutter)
    t = _tracker(plate)
    assert abs(t.mo.shutter - shutter) < 0.15
    tr = t.track(7, (330.0, 180.0), 0, N - 1)
    got = {f: p for f, p in zip(tr.frames, tr.xy)}
    assert len(got) >= 6
    err = [np.hypot(p[0] - (330.0 - (x[f] - x[7])), p[1] - 180.0) for f, p in got.items()]
    assert max(err) < (0.35 if shutter else 0.1), err


def test_stop_keeps_the_frames_tracked_so_far():
    plate, _x = _plate()
    t = _tracker(plate)
    steps = []
    t.cancel = lambda: len(steps) >= 4
    tr = t.there_and_back(2, (330.0, 180.0), N - 1, lambda f, xy, q: steps.append(f))
    assert steps == [3, 4, 5, 6]
    assert tr.frames == [2, 3, 4, 5, 6] and tr.stopped == "stopped"


def test_smear_moves_the_picture_the_right_way():
    img = np.zeros((61, 61), np.float32)
    img[30, 30] = 1.0
    out = smear(img, np.array([[0.0, 0.0], [24.0, 0.0]])) ** 2.2        # only a bend: always to the right
    assert (out.sum(0) @ np.arange(61)) / out.sum() > 31.0


def _shot(n_points=60, drop=None):
    rng = np.random.default_rng(4)
    cam = sy.SynthCamera("Cam", np.arange(1, 31), sy.free_move(30), focal=lambda s: 35.0)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, n_points))], noise=0.1, seed=4)
    c = s.project.cameras[0]
    if drop:
        drop(s, c.id)
    s.batch("Solve", solve(s.project, SolveOptions()).commands())
    return s, c


def test_check_is_quiet_on_a_good_shot():
    s, c = _shot()
    conf = check(s.project)
    assert 0.05 < conf.noise_px < 0.2
    assert conf.cameras[c.id].weak == []


def test_check_names_the_frames_with_too_few_points():
    def drop(s, cid):
        for p in list(s.project.points())[4:]:
            s.batch("drop", D.set_valid_cmds(s.project, p, cid, range(12, 17), False))

    s, c = _shot(drop=drop)
    weak = check(s.project).cameras[c.id].weak
    assert [(w.first, w.last) for w in weak] == [(12, 16)]
    assert "points" in weak[0].why


def test_predict_matches_the_solved_tracks():
    from rexjaw.core.solve.team import predict

    s, c = _shot()
    pts = [p for p in s.project.points() if p.solved]
    P = predict(s.project, c, [5, 20], [p.pos for p in pts])
    for k, f in enumerate((5, 20)):
        for i, p in enumerate(pts):
            t = D.track_of(p, c.id)
            j = np.nonzero((t.frames == f) & t.valid)[0]
            if len(j):
                assert np.hypot(*(P[k, i] - t.xy[j[0]])) < 1.0


def test_cut_leaves_out_a_slipped_stretch_and_keeps_keyframes():
    from rexjaw.core.solve.team import TeamReport, _cut

    s, c = _shot()
    p = next(q for q in s.project.points() if q.solved and D.track_of(q, c.id).valid.sum() > 20)
    t = D.track_of(p, c.id)
    fr = [int(f) for f in t.frames[t.valid]][8:12]
    xy = [t.xy[list(t.frames).index(f)] + [9.0, 4.0] for f in fr]
    s.batch("slip", D.track_edit_cmds(s.project, p, c.id, D.merge_frames(t, fr, xy, [True] * 4, [True] + [False] * 3)))
    s.batch("Solve", solve(s.project, SolveOptions(refine=True, robust_loss="cauchy", robust_scale_px=0.3)).commands())
    rep = TeamReport()
    s.batch("cut", _cut(s.project, c.id, rep))
    t = D.track_of(s.project.find(p.id), c.id)
    ok = {int(f): bool(v) for f, v in zip(t.frames, t.valid)}
    assert ok[fr[0]] and not any(ok[f] for f in fr[1:])


def test_track_and_solve_button_from_a_bare_plate(tmp_path):
    """The panel's button on a small shot: points are picked, the camera is solved, one undo
    takes it all back."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core import image_io
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    # a textured wall and a nearer one, seen by a camera that slides sideways
    far, near = _texture(1, 1200, 700), _texture(2, 1200, 700)
    for f in range(16):
        img = far[100:460, 100 + 5 * f:740 + 5 * f].copy()
        img[180:] = near[280:460, 100 + 11 * f:740 + 11 * f]
        image_io.write(str(tmp_path / f"w.{1001 + f}.exr"), np.repeat((img ** 2.2)[..., None], 3, 2), half=False)
    QApplication.instance() or QApplication([])
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        win.footage._set_footage(str(tmp_path / "w.1001.exr"))
        panel = win.extensions["solve_panel"]["panel"]
        panel.n_points.setValue(30)
        depth = win.session.undo_stack.depth
        panel.start_shot(wait=True)
        pts = list(win.session.project.points())
        assert len(pts) >= 20 and sum(p.solved for p in pts) >= 0.7 * len(pts), panel.status.text()
        assert panel.last_result.report.average_px < 0.3
        assert win.session.undo_stack.depth == depth + 1
        win.session.undo()
        assert not list(win.session.project.points())
        assert panel.b_shot.text() == "Track and Solve"
    finally:
        win.deleteLater()
