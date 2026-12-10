"""3DE-style image buffers: 8 bit colour conversion, compressed buffers in
memory, buffer compression files, SSD mode, and the plates reading through them."""
import numpy as np
import pytest

from rexjaw.core import image_io
from rexjaw.core.imagebuffer import BufferFile, BufferSettings, ImageBuffers, bake, decode, encode, file_name
from rexjaw.core.plates import FrameKey, PlateManager
from rexjaw.core.scene import Camera


def _plate(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    img[..., 0] = xx / w
    img[..., 1] = yy / h
    img[..., 2] = 0.5 + 0.02 * rng.standard_normal((h, w)).clip(-3, 3)   # grain
    img[..., 3] = 1.0
    return img


def _seq(folder, frames=range(1, 6), h=48, w=64):
    for f in frames:
        image_io.write(str(folder / f"plate.{f:04d}.exr"), _plate(h, w, f))
    return str(folder / "plate.####.exr")


def test_bake_encode_decode_round_trip():
    img = _plate()
    rgb8 = bake(img)
    assert rgb8.dtype == np.uint8 and rgb8.shape == (48, 64, 3)
    data, flags = encode(rgb8, True, 95)
    out = decode(data, flags, rgb8.shape[:2])
    assert out.dtype == np.float16 and out.shape == (48, 64, 4) and np.all(out[..., 3] == 1)
    assert np.abs(out[..., :3].astype(np.float32) * 255 - rgb8).mean() < 2.5      # lossy, but close
    raw, rflags = encode(rgb8, False, 95)
    assert np.array_equal(np.rint(decode(raw, rflags, rgb8.shape[:2])[..., :3].astype(np.float32) * 255), rgb8)
    assert len(data) < len(raw) / 2                                              # compressed


def test_buffer_file_survives_reopen_and_checks_the_source(tmp_path):
    meta = {"pattern": "p", "layer": "", "proxy": 1, "color": "c", "shape": [4, 4]}
    bf = BufferFile(tmp_path / "a.rjbc", meta)
    bf.append(7, b"hello", 0, (1, 2))
    bf.append(8, b"world", 0, (1, 2))
    bf.append(7, b"HELLO", 0, (3, 4))          # the frame was buffered again: the last record wins
    bf.close()
    bf = BufferFile(tmp_path / "a.rjbc", meta)
    assert bf.frames() == {7, 8}
    assert bf.read(7, (3, 4)) == (b"HELLO", 0)
    assert bf.read(7, (1, 2)) is None          # source changed since: not used
    # a cut-short record (crash while writing) is dropped
    bf.close()
    with open(tmp_path / "a.rjbc", "ab") as fh:
        fh.write(b"\x09\x00\x00")
    bf = BufferFile(tmp_path / "a.rjbc", meta)
    assert bf.frames() == {7, 8}
    bf.close()
    # another plate's settings: the file starts over
    bf = BufferFile(tmp_path / "a.rjbc", dict(meta, shape=[8, 8]))
    assert bf.frames() == set()
    bf.close()


@pytest.mark.parametrize("store", ["sequence", "custom"])
def test_plate_is_decoded_once(tmp_path, store):
    """Through the buffers a frame is read from the plate once: later reads come
    from memory, and in a new session from the buffer compression file."""
    seq = tmp_path / "plate"
    seq.mkdir()
    pattern = _seq(seq)
    custom = tmp_path / "buffers"
    settings = BufferSettings(store=store, custom_dir=str(custom))

    def manager():
        pm = PlateManager(cache_mb=1, workers=2, buffers=ImageBuffers(settings, ram_mb=1024))
        pm.color_of = lambda cam: ("c0", None)
        return pm

    pm = manager()
    decodes = []
    real = pm._decode
    pm._decode = lambda k, pi: (decodes.append(k.frame), real(k, pi))[1]
    cam = Camera(footage=pattern)
    a = pm.frame_blocking(cam, 2)
    assert a.shape == (48, 64, 4) and a.dtype == np.float16
    pm.cache.clear()                                   # drop the decoded frame
    b = pm.frame_blocking(cam, 2)
    assert decodes == [2] and np.array_equal(a, b)     # back from the compressed buffers
    k = pm.key(cam, 2, 1)
    path = pm.buffers.file_path(k)
    where = seq if store == "sequence" else custom
    assert path and path.startswith(str(where)) and path.endswith(file_name(k.pattern, "", 1, "c0"))
    # Load Buffer: the whole range into the buffers, not kept decoded
    pm.buffer_frames(cam, [1, 2, 3, 4, 5], 1)
    pm._fill.shutdown(wait=True)
    pm._fill = None
    assert sorted(decodes) == [1, 2, 3, 4, 5]
    assert pm.cached_frames(cam, 1) == {1, 2, 3, 4, 5}
    pm.shutdown()
    # a new session reads the buffer compression file: nothing is decoded
    pm2 = manager()
    pm2._decode = lambda k, pi: (_ for _ in ()).throw(AssertionError("decoded again"))
    k2 = pm2.key(cam, 1, 1)
    assert pm2.buffers.file_frames(k2.pattern, "", 1, "c0") == {1, 2, 3, 4, 5}
    assert pm2.cached_frames(cam, 1) == set()                # not in memory yet
    pm2.buffer_frames(cam, [1, 2, 3, 4, 5], 1)               # Load Buffer: read from the file
    pm2._fill.shutdown(wait=True)
    pm2._fill = None
    assert pm2.cached_frames(cam, 1) == {1, 2, 3, 4, 5}
    assert np.array_equal(pm2.frame_blocking(cam, 2), a)
    pm2.shutdown()


def test_ssd_mode_keeps_only_file_positions(tmp_path):
    pattern = _seq(tmp_path, range(1, 4))
    pm = PlateManager(cache_mb=1, workers=2,
                      buffers=ImageBuffers(BufferSettings(ssd_mode=True), ram_mb=1024))
    pm.color_of = lambda cam: ("c0", None)
    cam = Camera(footage=pattern)
    a = pm.frame_blocking(cam, 1)
    assert pm.buffers.bytes_used == 0                       # nothing compressed in memory
    assert pm.cached_frames(cam, 1) == {1}
    pm.cache.clear()
    assert np.array_equal(pm.frame_blocking(cam, 1), a)     # read from the file
    pm.shutdown()


def test_memory_budget_drops_the_oldest_buffers(tmp_path):
    pattern = _seq(tmp_path, range(1, 9), h=96, w=128)
    bufs = ImageBuffers(BufferSettings(store="custom", custom_dir=str(tmp_path / "b")), ram_mb=1)
    bufs.settings.percent = 1                               # about 10 KB of buffers
    pm = PlateManager(cache_mb=1, workers=2, buffers=bufs)
    pm.cache.set_limit(1)                                   # one decoded frame
    pm.color_of = lambda cam: ("c0", None)
    cam = Camera(footage=pattern)
    for f in range(1, 9):
        pm.frame_blocking(cam, f)
    assert 0 < bufs.bytes_used <= bufs.max_bytes or len(bufs._ram) == 1
    assert len(pm.cached_frames(cam, 1)) < 8
    k = pm.key(cam, 1, 1)
    assert bufs.file_frames(k.pattern, "", 1, "c0") == set(range(1, 9))     # the file has them all
    pm.shutdown()


def test_colour_is_baked_and_keyed(tmp_path):
    """The camera's colour transform is baked into the 8 bit buffers; another
    transform is another set of buffers."""
    from rexjaw.core.color import DisplayLUT, Shaper

    n = 5
    grid = np.linspace(0, 1, n, dtype=np.float32)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    half = DisplayLUT(np.stack([r, g, b], -1) * 0.5, Shaper(False, 0.0, 1.0))      # halves every value
    pattern = _seq(tmp_path, range(1, 3))
    pm = PlateManager(cache_mb=64, workers=2,
                      buffers=ImageBuffers(BufferSettings(compress=False), ram_mb=1024))
    luts = {"plain": None, "half": half}
    which = ["plain"]
    pm.color_of = lambda cam: (which[0], luts[which[0]])
    cam = Camera(footage=pattern)
    plain = pm.frame_blocking(cam, 1).astype(np.float32)
    which[0] = "half"
    halved = pm.frame_blocking(cam, 1).astype(np.float32)
    assert pm.key(cam, 1, 1).color == "half"
    assert np.allclose(halved[..., :3], plain[..., :3] * 0.5, atol=1.5 / 255)
    pm.shutdown()


def test_clear_buffers_and_without_buffers_nothing_changes(tmp_path):
    pattern = _seq(tmp_path, range(1, 3))
    pm = PlateManager(cache_mb=64, workers=2, buffers=ImageBuffers(BufferSettings(), ram_mb=1024))
    cam = Camera(footage=pattern)
    # no colour source: plain float frames, no buffers
    assert not pm.buffering() and pm.key(cam, 1, 1) == FrameKey(pm.key(cam, 1, 1).pattern, "", 1, 1, "")
    img = pm.frame_blocking(cam, 1)
    assert img.dtype == np.float16 and pm.buffers.bytes_used == 0
    pm.color_of = lambda cam: ("c0", None)
    pm.frame_blocking(cam, 1)
    assert pm.buffers.bytes_used > 0
    path = pm.buffers.file_path(pm.key(cam, 1, 1))
    pm.clear_buffers(delete_files=True)
    assert pm.buffers.bytes_used == 0 and not (tmp_path / path).exists()
    pm.shutdown()
