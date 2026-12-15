"""Background caching of a plate after import (artist report, 2 Dec 2026)."""
import time

import numpy as np
import pytest

from rexjaw.core import image_io
from rexjaw.core.frame_cache import FrameCache


def _plate(folder, n, w=32, h=16, first=1001):
    img = np.full((h, w, 4), 0.25, np.float32)
    for f in range(first, first + n):
        image_io.write(str(folder / f"plate.{f}.exr"), img)
    return str(folder / f"plate.{first}.exr")


@pytest.fixture(params=[True, False], ids=["buffers", "decoded-only"])
def win(request):
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1, buffer_enabled=request.param), Hotkeys())
    w.show()
    yield app, w
    w.session.undo_stack.set_clean()
    w.close()


def _wait(app, cond, seconds=120.0):
    end = time.time() + seconds
    while time.time() < end and not cond():
        app.processEvents()
        time.sleep(0.01)
    return cond()


def _cached(w):
    return len(w.plates.cached_frames(w.active_camera(), 1))


def test_import_caches_the_whole_plate(win, tmp_path):
    app, w = win
    w.footage._set_footage(_plate(tmp_path, 150))
    assert _wait(app, lambda: _cached(w) == 150), f"stopped at {_cached(w)} of 150"
    assert _wait(app, lambda: "150 of 150 frames - complete" in w.footage.cache_bar.format())


def test_plate_larger_than_the_cache_settles_and_says_so(win, tmp_path):
    app, w = win
    if w.plates.buffering():
        pytest.skip("with image buffers the decoded cache is only a playback window; see below")
    w.plates.cache.set_limit(40 * 32 * 16 * 8)
    w.footage._set_footage(_plate(tmp_path, 120))
    def settled():
        return w.plates.cached_frames(w.active_camera(), 1) == set(w._wanted_frames(40))
    assert _wait(app, settled)
    w._refresh_cache_views()
    assert "Only 40 of 120 frames fit" in w.footage.cache_note.text()
    loads = []
    real = w.plates.cache.loader
    w.plates.cache.loader = lambda k: (loads.append(k), real(k))[1]
    _wait(app, lambda: False, 1.0)
    assert not loads, "the cache keeps evicting and reloading frames"


def test_reimport_of_the_same_plate_still_shows_and_fills(win, tmp_path):
    app, w = win
    path = _plate(tmp_path, 30)
    w.footage._set_footage(path)
    w.footage._set_footage(str(tmp_path / "plate.1005.exr"))
    assert _wait(app, lambda: _cached(w) == 30)


def test_clear_cache_stays_clear_until_asked(win, tmp_path):
    app, w = win
    w.footage._set_footage(_plate(tmp_path, 30))
    assert _wait(app, lambda: _cached(w) == 30)
    w.footage._clear_cache()
    _wait(app, lambda: False, 0.8)
    assert _cached(w) <= 1      # the frame on screen may load again
    w._cache_range()
    assert _wait(app, lambda: _cached(w) == 30)


def test_prefetch_keeps_wanted_frames_and_caps_the_queue():
    a = np.zeros(100, np.uint8)
    c = FrameCache(lambda k: a, 10 * 100, workers=1)
    for k in range(10):
        c.get_blocking(k)
    c.prefetch([0, 1, 2], 100)          # oldest frames, wanted again
    c.get_blocking("new")
    assert all(c.contains(k) for k in (0, 1, 2)) and not c.contains(3)

    import threading

    gate = threading.Event()
    slow = FrameCache(lambda k: gate.wait(5) and a, 10_000, workers=1)
    slow.prefetch(list(range(50)), 100, max_pending=4)
    assert len(slow._pending) == 4
    gate.set()


def test_buffers_hold_a_plate_larger_than_the_decoded_cache(tmp_path):
    """3DE-style buffers: a plate far larger than the decoded-frame cache is
    buffered whole (compressed), each frame decoded once, and it settles."""
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1, buffer_store="custom", buffer_dir=str(tmp_path / "buf")), Hotkeys())
    w.show()
    try:
        w.plates.cache.set_limit(10 * 32 * 16 * 8)               # ten decoded frames
        decodes = []
        real = w.plates._decode
        w.plates._decode = lambda k, pi: (decodes.append(k.frame), real(k, pi))[1]
        w.footage._set_footage(_plate(tmp_path, 120))
        assert _wait(app, lambda: _cached(w) == 120), f"stopped at {_cached(w)} of 120"
        assert _wait(app, lambda: "120 of 120 frames - complete" in w.footage.cache_bar.format())
        _wait(app, lambda: False, 0.5)
        assert sorted(decodes) == list(range(1001, 1121))      # every frame decoded exactly once
        assert w.viewport._lut is None                          # the colour transform is baked in
        assert "in use" in w.status_buffers.text()
        assert list((tmp_path / "buf").glob("*.rjbc"))          # the buffer compression file
    finally:
        w.session.undo_stack.set_clean()
        w.close()
