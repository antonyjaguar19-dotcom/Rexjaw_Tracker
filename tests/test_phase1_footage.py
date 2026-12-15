"""Phase 1: sequences, image reading, frame cache, colour, view maths, playback clock."""
import time

import numpy as np
import OpenImageIO as oiio
import pytest

from rexjaw.core import image_io
from rexjaw.core.color import ColorManager
from rexjaw.core.footage import detect
from rexjaw.core.frame_cache import FrameCache
from rexjaw.core.plates import PlateManager
from rexjaw.core.scene import Camera
from rexjaw.ui.view_transform import ViewTransform


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def make_image(h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([xx / w, yy / h, 0.25 + 0.5 * (xx + yy) / (w + h)], -1) ** 2.2
    rgb[10:30, 10:40] = [0.18, 0.18, 0.18]
    rgb[40:60, 60:90] = [0.9, 0.05, 0.02]
    a = np.ones((h, w, 1), np.float32)
    return np.concatenate([rgb, a], -1)


# ------------------------------------------------------------------ sequences

def make_seq(folder, name="plate", ext="exr", frames=range(1001, 1006), pad=4):
    img = make_image(16, 16)
    for f in frames:
        image_io.write(str(folder / f"{name}.{f:0{pad}d}.{ext}"), img)


def test_detect_from_frame_and_patterns(tmp_path):
    make_seq(tmp_path, frames=[1001, 1002, 1004, 1005])
    s = detect(tmp_path / "plate.1002.exr")
    assert (s.first, s.last, s.padding) == (1001, 1005, 4)
    assert s.missing() == [1003]
    assert s.pattern.endswith("plate.####.exr")
    assert s.path(1004).endswith("plate.1004.exr")
    for pat in ("plate.####.exr", "plate.%04d.exr"):
        s2 = detect(tmp_path / pat)
        assert s2.frames == [1001, 1002, 1004, 1005]


def test_detect_unpadded_and_still(tmp_path):
    for f in (8, 9, 10, 11):
        image_io.write(str(tmp_path / f"shot_{f}.png"), make_image(8, 8))
    s = detect(tmp_path / "shot_9.png")
    assert s.padding == 0 and s.frames == [8, 9, 10, 11]
    assert s.path(10).endswith("shot_10.png")
    image_io.write(str(tmp_path / "ref.jpg"), make_image(8, 8))
    st = detect(tmp_path / "ref.jpg")
    assert st.is_still and st.has(57) and st.path(3).endswith("ref.jpg")
    with pytest.raises(FileNotFoundError):
        detect(tmp_path / "nothing.0001.exr")


# ---------------------------------------------------------------- image reading

def test_read_formats_roundtrip(tmp_path):
    img = make_image()
    for ext, tol in (("exr", 2e-3), ("png", 1 / 255 + 1e-4), ("jpg", 0.06)):
        p = str(tmp_path / f"a.{ext}")
        image_io.write(p, img)
        got = image_io.read(p).astype(np.float32)
        assert got.shape == (96, 128, 4)
        err = np.abs(got[..., :3] - np.clip(img[..., :3], 0, 1)).mean()
        assert err < tol, (ext, err)


def test_16bit_png_keeps_precision(tmp_path):
    p = str(tmp_path / "deep.png")
    ramp = np.linspace(0, 1, 4096, dtype=np.float32)
    img = np.stack([ramp, ramp, ramp], -1).reshape(64, 64, 3)
    out = oiio.ImageOutput.create(p)
    assert out.open(p, oiio.ImageSpec(64, 64, 3, oiio.UINT16))
    assert out.write_image(img)
    out.close()
    got = image_io.read(p).astype(np.float32)
    assert got.shape == (64, 64, 4) and np.all(got[..., 3] == 1.0)
    # 4096 distinct levels survive (8-bit would collapse them to 256); half
    # precision near 1.0 is 1/2048, so allow that much
    assert len(np.unique(got[..., 0])) > 1500
    assert np.abs(got[..., :3] - img).max() < 1 / 1024


def test_proxy_box_filter():
    img = np.arange(4 * 4 * 4, dtype=np.float16).reshape(4, 4, 4)
    half = image_io.downsample(img, 2)
    assert half.shape == (2, 2, 4)
    assert float(half[0, 0, 0]) == pytest.approx(float(img[:2, :2, 0].astype(np.float32).mean()), rel=1e-3)


def test_exr_layers_parts_and_data_window(tmp_path):
    p = str(tmp_path / "multi.exr")
    w, h = 32, 24
    s1 = oiio.ImageSpec(w, h, 6, oiio.HALF)
    s1.channelnames = ("A", "B", "G", "R", "depth.Z", "spec.R")
    s1.attribute("name", "beauty")
    s2 = oiio.ImageSpec(w, h, 3, oiio.HALF)
    s2.channelnames = ("diffuse.B", "diffuse.G", "diffuse.R")
    s2.attribute("name", "aovs")
    out = oiio.ImageOutput.create(p)
    assert out.open(p, (s1, s2))
    d1 = np.zeros((h, w, 6), np.float32)
    d1[..., 3] = 0.75   # R
    d1[..., 2] = 0.5    # G
    d1[..., 1] = 0.25   # B
    d1[..., 0] = 1.0    # A
    d1[..., 4] = 7.0    # depth
    assert out.write_image(d1)
    assert out.open(p, s2, "AppendSubimage")
    d2 = np.zeros((h, w, 3), np.float32)
    d2[..., 2] = 0.3    # diffuse.R
    assert out.write_image(d2)
    out.close()

    info = image_io.probe(p)
    labels = [l.label for l in info.layers]
    assert "beauty / RGBA" in labels and "aovs / diffuse" in labels and "beauty / depth" in labels
    rgba = image_io.read(p, "0:").astype(np.float32)
    assert rgba[0, 0].tolist() == pytest.approx([0.75, 0.5, 0.25, 1.0], abs=1e-3)
    depth = image_io.read(p, "0:depth").astype(np.float32)
    assert depth[0, 0, :3].tolist() == pytest.approx([7, 7, 7])
    diff = image_io.read(p, "1:diffuse").astype(np.float32)
    assert diff[0, 0, 0] == pytest.approx(0.3, abs=1e-3)

    # data window smaller than display window lands at the right place
    q = str(tmp_path / "dw.exr")
    spec = oiio.ImageSpec(4, 2, 4, oiio.HALF)
    spec.x, spec.y = 3, 5
    spec.full_x, spec.full_y, spec.full_width, spec.full_height = 0, 0, 10, 10
    out = oiio.ImageOutput.create(q)
    assert out.open(q, spec)
    assert out.write_image(np.ones((2, 4, 4), np.float32))
    out.close()
    img = image_io.read(q).astype(np.float32)
    assert img.shape == (10, 10, 4)
    assert img[5, 3, 0] == 1 and img[6, 6, 0] == 1 and img[4, 3, 0] == 0 and img[5, 7, 0] == 0


# --------------------------------------------------------------------- cache

def test_cache_lru_budget_and_missing():
    calls = []

    def loader(k):
        calls.append(k)
        return None if k == "gone" else np.zeros(1000, np.uint8)

    c = FrameCache(loader, max_bytes=3000, workers=2)
    for k in ("a", "b", "c"):
        c.get_blocking(k)
    c.get("a")  # touch a, so b is the oldest
    c.get_blocking("d")
    assert c.get("b") is None and c.get("a") is not None
    assert c.bytes_used <= 3000
    assert c.get_blocking("gone") is None and c.is_missing("gone")
    c.get_blocking("gone")
    assert calls.count("gone") == 1
    c.shutdown()


def test_plate_manager_reads_through_cache(tmp_path):
    make_seq(tmp_path, frames=range(1, 4))
    pm = PlateManager(cache_mb=64, workers=2)
    cam = Camera(footage=str(tmp_path / "plate.####.exr"))
    img = pm.frame_blocking(cam, 2)
    assert img.shape == (16, 16, 4)
    assert pm.frame_blocking(cam, 9) is None and pm.is_missing(cam, 9)
    small = pm.frame_blocking(cam, 2, proxy=2)
    assert small.shape == (8, 8, 4)
    assert pm.cached_frames(cam, 1) == {2}
    pm.shutdown()


# --------------------------------------------------------------------- colour

def test_gate_linear_exr_and_srgb_files_look_the_same(tmp_path):
    """Phase 1 gate: a linear EXR and the sRGB-encoded JPEG/PNG of the same frame
    show the same display values."""
    cm = ColorManager()
    disp = cm.default_display()
    view = cm.default_view(disp)
    lin = make_image()
    exr, png, jpg = (str(tmp_path / f"f.{e}") for e in ("exr", "png", "jpg"))
    image_io.write(exr, lin)
    enc = np.concatenate([srgb_encode(lin[..., :3]), lin[..., 3:]], -1)
    image_io.write(png, enc)
    image_io.write(jpg, enc)

    def shown(path, space):
        px = image_io.read(path).astype(np.float32)[..., :3]
        return cm.display_lut(space, disp, view).apply(px)

    a = shown(exr, cm.default_input(exr))
    b = shown(png, cm.default_input(png))
    c = shown(jpg, cm.default_input(jpg))
    assert np.abs(a - b).max() < 2.5 / 255   # 8-bit rounding + LUT interpolation
    assert np.abs(a - c).mean() < 2.0 / 255  # JPEG compression on top
    # and the display values really are sRGB-encoded (Un-tone-mapped view)
    assert np.abs(a - srgb_encode(lin[..., :3])).max() < 2.0 / 255


def test_lut_is_monotonic_for_grey():
    cm = ColorManager()
    lut = cm.display_lut(cm.default_input("a.exr"), cm.default_display(), cm.default_view(cm.default_display()))
    grey = np.linspace(0, 4, 200, dtype=np.float32)[:, None].repeat(3, 1)
    y = lut.apply(grey)[:, 1]
    assert np.all(np.diff(y) >= -1e-6)


# ---------------------------------------------------------------- view maths

def test_view_transform_zoom_keeps_cursor_point():
    xf = ViewTransform(img_w=4096, img_h=2160, pixel_aspect=2.0)
    xf.resize(1600, 900)
    xf.fit()
    before = xf.widget_to_image(300, 200)
    xf.zoom_about(300, 200, 3.7)
    after = xf.widget_to_image(300, 200)
    assert before == pytest.approx(after)
    xf.pan(50, -20)
    ix, iy = xf.widget_to_image(350, 180)
    assert (ix, iy) == pytest.approx(after)
    wx, wy = xf.image_to_widget(*xf.widget_to_image(10, 20))
    assert (wx, wy) == pytest.approx((10, 20))


# ------------------------------------------------------------- playback clock

def test_playback_every_frame_never_skips():
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui.playback import PlaybackController

    app = QApplication.instance() or QApplication([])
    ctrl = PlaybackController()
    ctrl.set_range(1, 6)
    ctrl.fps = 200.0
    ctrl.realtime = False
    ctrl.loop = False
    seen = []
    ctrl.frame_changed.connect(seen.append)
    ctrl.seek(1)
    ctrl.play(1)
    t0 = time.time()
    while ctrl.playing and time.time() - t0 < 30:
        QCoreApplication.processEvents()
        time.sleep(0.001)
    assert seen == [2, 3, 4, 5, 6]
    assert app is not None
