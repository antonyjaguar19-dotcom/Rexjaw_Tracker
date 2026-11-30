"""QuickTime (.mov) from rendered frames.

Tries, in order: OpenCV's bundled FFmpeg writer (MPEG-4 Part 2, "mp4v"), then
an `ffmpeg` executable on PATH (H.264, yuv420p).  If neither works the image
sequence stays as the result and the note says so; nothing is faked.
"""
from __future__ import annotations

import os
import shutil
import subprocess


def write_movie(frames: list[str], path: str, fps: float) -> tuple[bool, str]:
    if not frames:
        return False, "no frames for the movie"
    if os.path.exists(path):
        os.remove(path)
    ok = _opencv(frames, path, fps)
    if ok:
        return True, f"movie {path} (OpenCV mp4v)"
    ok = _ffmpeg(frames, path, fps)
    if ok:
        return True, f"movie {path} (ffmpeg H.264)"
    return False, "no movie encoder available (OpenCV FFmpeg or ffmpeg on PATH): image sequence only"


def _opencv(frames, path, fps) -> bool:
    try:
        import cv2
    except ImportError:
        return False
    first = cv2.imread(frames[0])
    if first is None:
        return False
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not vw.isOpened():
        return False
    try:
        for f in frames:
            img = cv2.imread(f)
            if img is None or img.shape[:2] != (h, w):
                return False
            vw.write(img)
    finally:
        vw.release()
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _ffmpeg(frames, path, fps) -> bool:
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        for f in frames:
            fh.write(f"file '{os.path.abspath(f)}'\nduration {1.0 / fps}\n")
        lst = fh.name
    try:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                            "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", path], capture_output=True, timeout=600)
        return r.returncode == 0 and os.path.isfile(path)
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        os.remove(lst)
