"""Through-camera view with the lens (3DE lineup style): the raw plate is shown and
the 3D is bent onto it. Screen mapping, picking rays and the offscreen ideal-space
projection must agree with CameraView.project (pinhole + lens distort)."""
import numpy as np

from rexjaw.core.geometry import xform
from rexjaw.ui.view3d.camera3d import ViewCamera

from tests.phase9_util import solved_shot
from tests.test_phase9_lineup import _shot


def _vc(view, distort=True):
    vc = ViewCamera(kind="camera", width=1200, height=800)
    vc.shot = view
    vc.lens_distort = distort
    return vc


def _visible(view, pts):
    px, front = view.project(pts)
    ok = front & np.all((px > 0) & (px < [view.width, view.height]), 1)
    return pts[ok], px[ok]


def test_to_screen_matches_distorted_projection():
    s, cam = _shot(True)
    view = xform.camera_view(s.project, cam, 5)
    assert view.distorting
    X, px = _visible(view, np.array([p.pos for p in s.project.groups[0].points]))
    assert len(X) >= 5
    vc = _vc(view)
    assert vc.distorting
    scr, ok = vc.to_screen(X)
    assert ok.all()
    assert np.abs(scr - vc.plate_to_widget(px)).max() < 1e-6
    # without the lens toggle: plain pinhole, so the points land somewhere else
    plain, _ = _vc(view, False).to_screen(X)
    assert np.abs(plain - scr).max() > 0.5


def test_ray_inverts_to_screen():
    s, cam = _shot(True)
    view = xform.camera_view(s.project, cam, 9)
    X, _px = _visible(view, np.array([p.pos for p in s.project.groups[0].points]))
    vc = _vc(view)
    scr, _ = vc.to_screen(X)
    for (sx, sy), x in zip(scr, X):
        o, d = vc.ray(sx, sy)
        v = x - o
        miss = np.linalg.norm(v - d * np.dot(v, d))
        assert miss < 1e-3 * np.linalg.norm(v)


def test_offscreen_projection_is_ideal_rect():
    s, cam = _shot(True)
    view = xform.camera_view(s.project, cam, 3)
    X, _ = _visible(view, np.array([p.pos for p in s.project.groups[0].points]))
    ideal, _front = view.project_ideal(X)
    vc = _vc(view)
    rect = (-120.0, -60.0, view.width + 150.0, view.height + 40.0)
    vc.fbo_ideal = rect
    h = np.c_[X, np.ones(len(X))] @ vc.mvp().T
    ndc = h[:, :2] / h[:, 3:4]
    iw, ih = rect[2] - rect[0], rect[3] - rect[1]
    want = np.stack([2 * (ideal[:, 0] - rect[0]) / iw - 1, 1 - 2 * (ideal[:, 1] - rect[1]) / ih], 1)
    assert np.abs(ndc - want).max() < 1e-9


def test_no_lens_leaves_view_unchanged():
    s, _truth, cam, pts = solved_shot(10, 10)
    view = xform.camera_view(s.project, cam, 4)
    assert not view.distorting
    a, _ = _vc(view, True).to_screen(pts)
    b, _ = _vc(view, False).to_screen(pts)
    assert np.allclose(a, b, equal_nan=True)
