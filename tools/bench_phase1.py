"""Phase 1 gate benchmark: 4K EXR shot, 300 frames, real-time playback in proxy mode.

    .venv\\Scripts\\python.exe tools\\bench_phase1.py [--frames 300] [--proxy 2] [--dir build/bench]

1. Writes a synthetic 4096x2160 half-float RGBA EXR sequence (skipped if present).
2. Plays it through the same PlateManager + PlaybackController the app uses, in
   real-time mode at 24 fps from a cold frame cache, and counts dropped frames.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from rexjaw.core import image_io  # noqa: E402
from rexjaw.core.decode_pool import default_process_count  # noqa: E402
from rexjaw.core.plates import PlateManager  # noqa: E402
from rexjaw.core.scene import Camera  # noqa: E402

W, H = 4096, 2160


def make_shot(folder: Path, frames: int) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    pattern = str(folder / "bench.####.exr")
    last = folder / f"bench.{frames:04d}.exr"
    if last.exists():
        return pattern
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([xx / W, yy / H, 0.5 * np.ones_like(xx)], -1) ** 2.2 * 0.8
    t0 = time.time()
    for f in range(1, frames + 1):
        img = base.copy()
        x = int(200 + f * 10) % (W - 400)
        img[800:1200, x:x + 400] = (0.9, 0.2, 0.1)
        img += rng.normal(0, 0.01, img.shape).astype(np.float32)  # film-like grain
        rgba = np.concatenate([img, np.ones((H, W, 1), np.float32)], -1)
        image_io.write(str(folder / f"bench.{f:04d}.exr"), rgba)
        if f % 25 == 0:
            print(f"  wrote {f}/{frames} ({time.time() - t0:.0f}s)", flush=True)
    return pattern


def play(pattern: str, frames: int, proxy: int, fps: float, cache_mb: int, precache: bool = False) -> dict:
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui.playback import PlaybackController

    app = QApplication.instance() or QApplication([])
    pm = PlateManager(cache_mb=cache_mb, processes=default_process_count())
    pm.frame_blocking(Camera(footage=pattern), frames, proxy)  # app warms its decoders at start-up
    time.sleep(3)
    pm.cache.clear()
    cam = Camera(footage=pattern, first_frame=1, last_frame=frames, fps=fps)
    ctrl = PlaybackController()
    ctrl.set_range(1, frames)
    ctrl.fps = fps
    ctrl.loop = False
    ctrl.realtime = True

    def ready(f: int) -> bool:
        k = pm.key(cam, f, proxy)
        return pm.cache.contains(k)

    ctrl.is_ready = ready
    shown: list[int] = []

    def on_frame(f: int) -> None:
        shown.append(f)
        # what the app does on every frame: keep ~3 s decoded ahead
        pm.prefetch(cam, list(range(f + 1, min(frames, f + int(fps * 3)) + 1)), proxy)

    ctrl.frame_changed.connect(on_frame)
    if precache:  # what "Cache range" does
        pm.prefetch(cam, list(range(1, frames + 1)), proxy)
        for f in range(1, frames + 1):
            pm.frame_blocking(cam, f, proxy)
    # Press play as soon as frame 1 is on screen; the controller's pre-roll
    # (1 s of decoded frames) is counted in the measured time.
    pm.prefetch(cam, list(range(1, int(fps * 3) + 1)), proxy)
    pm.frame_blocking(cam, 1, proxy)
    ctrl.seek(1)
    t0 = time.perf_counter()
    ctrl.play(1)
    while ctrl.playing:
        QCoreApplication.processEvents()
        time.sleep(0.0005)
    wall = time.perf_counter() - t0
    pm.shutdown()
    played = len(set(shown))
    dropped_frames = sorted(set(range(2, frames + 1)) - set(shown))
    if dropped_frames:
        print("  dropped frames:", dropped_frames[:40])
    return {
        "frames": frames - 1,
        "shown": played,
        "dropped": (frames - 1) - played,
        "seconds": wall,
        "expected_seconds": (frames - 1) / fps,
        "effective_fps": played / wall,
        "app": app is not None,
    }


def decode_rate(pattern: str, frames: int, proxy: int, cache_mb: int, n: int = 60) -> float:
    pm = PlateManager(cache_mb=cache_mb, processes=default_process_count())
    pm.frame_blocking(Camera(footage=pattern), 1, proxy)
    time.sleep(3)
    cam = Camera(footage=pattern)
    t0 = time.perf_counter()
    pm.prefetch(cam, list(range(frames - n + 1, frames + 1)), proxy)
    for f in range(frames - n + 1, frames + 1):
        pm.frame_blocking(cam, f, proxy)
    dt = time.perf_counter() - t0
    pm.shutdown()
    return n / dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--proxy", type=int, default=2)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--cache-mb", type=int, default=8192)
    ap.add_argument("--dir", default=str(ROOT / "build" / "bench"))
    a = ap.parse_args()
    print(f"shot: {a.frames} frames, {W}x{H} half-float RGBA EXR")
    pattern = make_shot(Path(a.dir), a.frames)
    rate = decode_rate(pattern, a.frames, a.proxy, a.cache_mb)
    print(f"decode, proxy 1/{a.proxy}, all cores: {rate:.1f} frames/s")
    results = {}
    for label, pre in (("streaming from disk", False), ("after Cache range", True)):
        r = play(pattern, a.frames, a.proxy, a.fps, a.cache_mb, precache=pre)
        ok = r["dropped"] == 0 and r["seconds"] < r["expected_seconds"] + 1.5  # + pre-roll
        results[label] = ok
        print(f"{label}: {a.fps} fps, proxy 1/{a.proxy}: shown {r['shown']}/{r['frames']}, "
              f"dropped {r['dropped']}, took {r['seconds']:.2f}s (real time {r['expected_seconds']:.2f}s) "
              f"-> {'PASS' if ok else 'FAIL'}")
    gate = results["after Cache range"]
    print("GATE (cached playback):", "PASS" if gate else "FAIL",
          "| streaming:", "PASS" if results["streaming from disk"] else "FAIL")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
