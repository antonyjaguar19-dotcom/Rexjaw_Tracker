"""Phase 2: STMaps, overscan, viewport warp maps.

Gate 3: STMaps reproduce the model's distort/undistort to 0.01 px.
"""
import numpy as np
import pytest

from lens_fixtures import REALISTIC, ctx_for
from rexjaw.core.lens import get_model
from rexjaw.core.lens.stmap import (
    export_stmaps,
    overscan_box,
    read_stmap,
    redistort_stmap,
    sample_bilinear,
    st_to_pixels,
    undistort_stmap,
    view_warp,
    write_stmap,
)
from rexjaw.core.scene import LENS_MODELS

MODELS = [m for m in LENS_MODELS if m != "none"]


@pytest.mark.parametrize("name", MODELS)
def test_gate3_stmaps_reproduce_the_model(name, tmp_path):
    p, _ = REALISTIC[name]
    m, ctx = get_model(name), ctx_for(name)
    # keep the test quick: a reduced plate with the same filmback and lens
    import dataclasses

    ctx = dataclasses.replace(ctx, width_px=ctx.width_px // 4, height_px=ctx.height_px // 4)
    w, h = ctx.width_px, ctx.height_px
    box = overscan_box(m, p, ctx)
    x0, y0, x1, y1 = box
    assert x0 <= 0 and y0 <= 0 and x1 >= w and y1 >= h

    und = read_stmap(write_stmap(tmp_path / "u.exr", undistort_stmap(m, p, ctx, box)))
    red = read_stmap(write_stmap(tmp_path / "r.exr", redistort_stmap(m, p, ctx, box)))
    assert und.shape == (y1 - y0, x1 - x0, 2) and red.shape == (h, w, 2)

    # at pixel centres
    gx, gy = np.meshgrid(np.arange(x1 - x0) + x0 + 0.5, np.arange(y1 - y0) + y0 + 0.5)
    ideal = np.stack([gx, gy], -1)
    want = m.distort(ideal.reshape(-1, 2), p, ctx).reshape(ideal.shape)
    got = st_to_pixels(und, w, h)
    ok = np.isfinite(want).all(-1)
    e_und = np.linalg.norm(got[ok] - want[ok], axis=-1).max()

    gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    plate = np.stack([gx, gy], -1)
    want_r = m.undistort(plate.reshape(-1, 2), p, ctx).reshape(plate.shape)
    got_r = st_to_pixels(red, x1 - x0, y1 - y0, (x0, y0))
    e_red = np.linalg.norm(got_r - want_r, axis=-1).max()
    assert e_und < 0.01 and e_red < 0.01, (e_und, e_red)

    # between pixel centres, as a compositor's bilinear STMap lookup samples
    rng = np.random.default_rng(1)
    q = np.c_[rng.uniform(x0 + 1, x1 - 1, 2000), rng.uniform(y0 + 1, y1 - 1, 2000)]
    want_q = m.distort(q, p, ctx)
    got_q = st_to_pixels(sample_bilinear(und, q[:, 0] - x0, q[:, 1] - y0), w, h)
    okq = np.isfinite(want_q).all(1)
    inner = okq & (want_q[:, 0] > 1) & (want_q[:, 0] < w - 1) & (want_q[:, 1] > 1) & (want_q[:, 1] < h - 1)
    assert np.linalg.norm(got_q[inner] - want_q[inner], axis=1).max() < 0.01


def test_stmap_orientation_and_channels(tmp_path):
    import OpenImageIO as oiio

    m = get_model("classic")
    from rexjaw.core.lens import LensContext

    ctx = LensContext(64, 32, (36.0, 18.0), 1.0)
    st = undistort_stmap(m, m.defaults(), ctx)
    # identity lens: s = x / W, t = 1 - y / H at pixel centres
    assert st[0, 0, 0] == pytest.approx(0.5 / 64) and st[0, 0, 1] == pytest.approx(1 - 0.5 / 32)
    assert st[-1, -1, 1] == pytest.approx(0.5 / 32)
    path = write_stmap(tmp_path / "id.exr", st)
    spec = oiio.ImageInput.open(str(path)).spec()
    assert list(spec.channelnames) == ["R", "G"] and spec.format == oiio.FLOAT


def test_export_sequence_uses_one_box(tmp_path):
    name = "radial_standard_deg4"
    p, _ = REALISTIC[name]
    m = get_model(name)
    import dataclasses

    ctx = dataclasses.replace(ctx_for(name), width_px=256, height_px=135)
    k = "Distortion - Degree 2"
    items = [(f, dict(p, **{k: p[k] * f}), ctx) for f in (1, 2)]
    paths, box = export_stmaps(m, items, tmp_path, "shot")
    assert sorted(x.name for x in paths) == ["shot_redistort.0001.exr", "shot_redistort.0002.exr",
                                             "shot_undistort.0001.exr", "shot_undistort.0002.exr"]
    assert box == overscan_box(m, items[1][1], ctx) or box[2] - box[0] >= overscan_box(m, items[1][1], ctx)[2]
    shapes = {read_stmap(x).shape for x in paths if "undistort" in x.name}
    assert len(shapes) == 1


def test_view_warp_matches_distort():
    name = "anamorphic_standard_deg4"
    p, _ = REALISTIC[name]
    m = get_model(name)
    import dataclasses

    ctx = dataclasses.replace(ctx_for(name), width_px=512, height_px=429)
    box = overscan_box(m, p, ctx)
    uv = view_warp(m, p, ctx, box, step=4)
    x0, y0, x1, y1 = box
    mh, mw = uv.shape[:2]
    # texel (j, i) centre in view pixels
    cx = x0 + (np.arange(mw) + 0.5) * (x1 - x0) / mw
    cy = y0 + (np.arange(mh) + 0.5) * (y1 - y0) / mh
    gx, gy = np.meshgrid(cx, cy)
    want = m.distort(np.stack([gx, gy], -1).reshape(-1, 2), p, ctx).reshape(mh, mw, 2)
    assert np.allclose(uv[..., 0] * ctx.width_px, want[..., 0], atol=1e-3)
    assert np.allclose(uv[..., 1] * ctx.height_px, want[..., 1], atol=1e-3)
