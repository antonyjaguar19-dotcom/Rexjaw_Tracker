"""Regression tests for defects found by QA (docs/QA_REPORT.md). They fail
until the defect is fixed; each names its defect id."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_B1_frame_cache_clear_with_pending_loads_does_not_deadlock():
    """B1: FrameCache.cancel_pending() cancels futures while holding its lock;
    Future.cancel() runs done-callbacks synchronously, and the main window's
    callback (_on_frame_ready -> _show_frame) calls cache.get(), which takes
    the same non-reentrant lock -> the UI thread hangs for ever (seen on
    File > Import Footage right after opening a project)."""
    # Run in a child process: a deadlocked cache would also hang this interpreter at exit.
    code = """
import threading, sys
from rexjaw.core.frame_cache import FrameCache
gate = threading.Event()
def slow_loader(key):
    gate.wait(5)
    return None
cache = FrameCache(slow_loader, 1 << 20, workers=1)
futures = [cache.request(k) for k in range(4)]       # 1 running, 3 queued
for f in futures:
    f.add_done_callback(lambda _f: cache.get(0))     # what main_window does
cache.clear()
gate.set()
print("clear returned")
"""
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        ok = "clear returned" in r.stdout
    except subprocess.TimeoutExpired:
        ok = False
    assert ok, "FrameCache.clear() deadlocked: a done-callback re-entered the cache lock"


def test_M1_solver_panel_accepts_distortion_names_with_spaces(qapp):
    """M1: the Solver panel splits the distortion field on spaces."""
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        panel = next(d for d in win.docks if d.objectName() == "dock.solve").panel
        panel.dist.setText("Distortion - Degree 2, Quartic Distortion - Degree 4")
        names = panel.options().solve_distortion
        assert names == ["Distortion - Degree 2", "Quartic Distortion - Degree 4"], names
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_M6_verify_accepts_equivalent_euler_angles(tmp_path):
    """M6: a camera whose ZXY middle angle is past 90 deg exports correctly but
    verify reports a 180 deg channel error."""
    import numpy as np

    from rexjaw.core.export import ExportOptions, export_scene
    from rexjaw.core.export.demo import solved_shot
    from rexjaw.core.export.readback import verify
    from rexjaw.core.scene import Curve

    s = solved_shot(tmp_path, n_frames=6, width=320, height=180)
    cam = s.project.cameras[0]
    fr = np.array([cam.first_frame, cam.last_frame])
    # the same orientations written as the other Euler triple: (180 - rx, ry + 180, rz + 180)
    for ch, f in (("rx", lambda v: 180.0 - v), ("ry", lambda v: v + 180.0), ("rz", lambda v: v + 180.0)):
        c = cam.curves[ch]
        s.set_curve(cam.id, ch, Curve(fr, [f(c.evaluate(x)) for x in fr]))
    res = export_scene(s.project, "maya", tmp_path / "x.ma", ExportOptions())
    v = verify(s.project, "maya", res.files[0], ExportOptions())
    assert v["projection_error_px"] < 1e-3
    assert v["channel_error"] < 1e-4, v


def test_B1b_cancel_does_not_hand_back_the_cancelled_future():
    """B1 (re-test): cancel_pending() now cancels outside the lock, but the cancelled
    future stays in _pending until after Future.cancel() has run the callbacks. The
    main window's callback re-requests the frame, gets the same (already done)
    future, add_done_callback() runs at once, and so on: File > Import Footage
    crashes with a stack overflow."""
    code = """
import threading
from rexjaw.core.frame_cache import FrameCache
gate = threading.Event()
def slow_loader(key):
    gate.wait(5)
    return None
cache = FrameCache(slow_loader, 1 << 20, workers=1)
calls = [0]
def cb(f, k):
    calls[0] += 1
    if calls[0] > 200:
        return
    if cache.get(k) is None:                       # what MainWindow._show_frame does
        cache.request(k).add_done_callback(lambda f2, k=k: cb(f2, k))
for k in range(4):
    cache.request(k).add_done_callback(lambda f, k=k: cb(f, k))
cache.clear()
gate.set()
print("calls", calls[0])
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    n = int(r.stdout.split()[-1]) if "calls" in r.stdout else 10 ** 6
    assert n < 20, f"done-callbacks ran {n} times: a cancelled future is handed back by request()"


@pytest.mark.xfail(strict=True, reason="B1 still open after fix round 2: a load finishing during cancel_pending() stays in _pending")
def test_B1c_finished_load_is_not_left_pending():
    """B1 (re-test 2): cancel_pending() pops every pending future, then calls cancel()
    outside the lock and puts back the ones that cannot be cancelled. A load that
    finishes in between (decode ends at that moment) goes back into _pending already
    done, and stays there for good (cancel() of a done future always fails, so every
    later cancel_pending() puts it back again). Once its frame leaves the cache (a
    footage change, or the LRU budget on a long plate), request() hands out that done
    future, the main window's callback runs at once, re-requests, and so on: stack
    overflow (tools/qa_b1_stress.py crashes 4 of 9 runs)."""
    code = """
import threading
from rexjaw.core.frame_cache import FrameCache
gate, running = threading.Event(), threading.Event()
def loader(key):
    running.set()
    gate.wait(5)
    return None
cache = FrameCache(loader, 1 << 20, workers=1)
f = cache.request("k")
running.wait(5)
real_cancel = f.cancel
def racy_cancel():                 # the decode ends just before cancel() is called
    gate.set()
    while not f.done():
        pass
    return real_cancel()
f.cancel = racy_cancel
cache.cancel_pending()
cache.clear()
calls = [0]
def cb(fut, k):                    # MainWindow._show_frame / _on_frame_ready
    calls[0] += 1
    if calls[0] > 200 or fut.cancelled():
        return
    if cache.get(k) is None:
        cache.request(k).add_done_callback(lambda f2, k=k: cb(f2, k))
cache.request("k").add_done_callback(lambda f2: cb(f2, "k"))
print("calls", calls[0])
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    n = int(r.stdout.split()[-1]) if "calls" in r.stdout else 10 ** 6
    assert n < 20, f"done-callbacks ran {n} times: a finished load was left in _pending and handed out again"
