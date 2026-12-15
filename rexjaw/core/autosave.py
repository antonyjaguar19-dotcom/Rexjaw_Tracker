"""Autosave and crash recovery.

A lock file marks a running session. A clean exit removes it together with the
session's autosave. If a lock is found at start-up and its process is gone, the
previous session crashed and its autosave can be offered for recovery.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from rexjaw.core.config import _write_json, config_dir
from rexjaw.core.project_io import load_project, save_project, sidecar_path
from rexjaw.core.scene import Project

log = logging.getLogger("rexjaw.autosave")


def _autosave_dir() -> Path:
    d = config_dir() / "autosave"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pid_alive(pid: int, since: float | None = None) -> bool:
    """Is process `pid` running? With `since` (time of its lock file): and is it
    the one that wrote the lock? Windows gives the number of a finished process to
    the next one that starts, so a crashed session can look alive."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32")
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            if code.value != 259:          # STILL_ACTIVE
                return False
            times = [wintypes.FILETIME() for _ in range(4)]
            if since is not None and k32.GetProcessTimes(h, *(ctypes.byref(t) for t in times)):
                ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
                started = ticks / 1e7 - 11644473600.0        # 100 ns since 1601 -> Unix time
                return started <= since + 2.0
            return True
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@dataclass
class Recoverable:
    autosave: Path
    original: str  # path of the project it came from, '' if never saved
    lock: Path

    def load(self) -> Project:
        return load_project(self.autosave)

    def discard(self) -> None:
        _delete(self.autosave, sidecar_path(self.autosave), self.lock)


def _delete(*files: Path) -> None:
    for p in files:
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:             # held by a virus scanner, say: never stop the app for it
            log.warning("Could not delete %s: %s", p, exc)


class AutosaveSession:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.dir = _autosave_dir()
        # the time too: a crashed session with the same process number keeps its files
        name = f"session_{self.pid}_{time.time_ns() // 1_000_000}"
        self.lock = self.dir / f"{name}.lock"
        self.file = self.dir / f"{name}.rjt"
        self.original = ""

    def start(self) -> None:
        _write_json(self.lock, {"pid": self.pid, "original": ""})

    def write(self, project: Project, original: str = "") -> Path:
        self.original = original
        save_project(project, self.file)
        _write_json(self.lock, {"pid": self.pid, "original": original})
        return self.file

    def end(self) -> None:
        _delete(self.file, sidecar_path(self.file), self.lock)

    @staticmethod
    def find_recoverable() -> list[Recoverable]:
        """The autosaves of sessions that did not end normally, newest first."""
        out: list[tuple[float, Recoverable]] = []
        for lock in _autosave_dir().glob("session_*.lock"):
            try:
                info = json.loads(lock.read_text(encoding="utf-8"))
                pid, original = int(info.get("pid", 0)), str(info.get("original", ""))
            except (OSError, ValueError, TypeError, AttributeError):     # cut off by the crash
                pid, original = 0, ""
            try:
                written = lock.stat().st_mtime
            except OSError:
                continue                   # its session ended this moment
            if _pid_alive(pid, written):
                continue
            auto = lock.with_suffix(".rjt")
            if auto.exists():
                out.append((written, Recoverable(auto, original, lock)))
            else:
                _delete(lock)
        return [r for _t, r in sorted(out, key=lambda x: -x[0])]
