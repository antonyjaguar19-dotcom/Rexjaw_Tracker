"""Automatic tracking (Autotracking window, Auto...) and the autotracking masks."""
import numpy as np

from rexjaw.core.scene import Camera, PointGroup, Project
from rexjaw.core.track import autotrack as AT
from rexjaw.core.track import masks as Mk


def _texture(h=240, w=320, seed=3):
    rng = np.random.default_rng(seed)
    base = rng.random((h // 8 + 2, w // 8 + 2)).astype(np.float32)
    import cv2

    return cv2.resize(base, (w + 64, h + 64), interpolation=cv2.INTER_CUBIC)


def _frames(n=12, dx=2, dy=1):
    tex = _texture()
    out = {}
    for k in range(n):
        x0, y0 = int(round(32 - k * dx)), int(round(32 - k * dy))
        g = tex[y0:y0 + 240, x0:x0 + 320]
        out[1 + k] = np.dstack([g, g, g, np.ones_like(g)])
    return out


def _project():
    p = Project()
    cam = Camera(name="cam", first_frame=1, last_frame=12, width=320, height=240)
    g = PointGroup(name="Camera", kind="camera")
    p.cameras.append(cam)
    p.groups.append(g)
    return p, cam, g


def test_autotrack_follows_the_image():
    p, cam, g = _project()
    fr = _frames()
    st = AT.AutoSettings(points=30, min_length=8, pattern_pct=4.0, min_dist_pct=6.0)
    tracks = AT.run(p, cam, fr.get, 1, 12, st)
    assert len(tracks) >= 10
    for t in tracks:
        f = np.asarray(t.frames)
        xy = np.asarray(t.xy)
        # the window moves left and up: the image moves 2 px right and 1 px down per frame
        v = np.diff(xy, axis=0) / np.diff(f)[:, None]
        assert np.allclose(np.median(v, 0), (2.0, 1.0), atol=0.2)
    cmds, made = AT.commands(p, cam, g, tracks)
    for c in cmds:
        c.do(p)
    assert len(made) == len(tracks) and all(AT.is_auto(p, m.id) for m in made)
    assert all(m.tracks[cam.id].keyed[0] for m in made)


def test_autotrack_masks_keep_features_out():
    p, cam, g = _project()
    poly = [[0, 0], [160, 0], [160, 240], [0, 240]]          # left half
    m = Mk.new_mask(cam.id, poly, 1, 1, 12, "left")
    m["auto"] = True
    _mid, cmd = Mk.add_mask_cmd(m)
    cmd.do(p)
    tracks = AT.run(p, cam, _frames().get, 1, 12, AT.AutoSettings(points=30, min_length=5))
    assert tracks and all(t.xy[0][0] > 155 for t in tracks)
    cam.spline_mask_invert = True                            # now only inside the mask
    tracks = AT.run(p, cam, _frames().get, 1, 12, AT.AutoSettings(points=30, min_length=5))
    assert tracks and all(t.xy[0][0] < 165 for t in tracks)
    # occlusion tracking ignores autotracking masks
    assert not Mk.masks_for(p, cam.id, auto=False)


def test_mask_shape_tools():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    a = {"keys": {"1": sq.tolist()}, "first": 1, "last": 10, "spline": True, "linear": [False] * 4}
    out = Mk.outline(a, sq)
    assert len(out) > 4 and Mk.inside(out, 5, 5)
    b = {"keys": {"1": (sq + 20).tolist(), "5": (sq + 30).tolist()}, "first": 1, "last": 10}
    a2, b2 = Mk.sync_keys([a, b])
    assert set(a2["keys"]) == {"1", "5"} and set(b2["keys"]) == {"1", "5"}
    j = Mk.join(a, b)
    poly = Mk.mask_polygon(j, 1)
    assert Mk.inside(poly, 5, 5) and Mk.inside(poly, 25, 25)
    six = {"keys": {"1": [[0, 0], [5, -2], [10, 0], [10, 10], [5, 12], [0, 10]]}, "first": 1, "last": 2}
    s1, s2 = Mk.split(six)
    assert len(s1["keys"]["1"]) + len(s2["keys"]["1"]) == 8
    d = Mk.delete_cvs(six, [1])
    assert len(d["keys"]["1"]) == 5 and Mk.delete_cvs(a, [0, 1]) is None
