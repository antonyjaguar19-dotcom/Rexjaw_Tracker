"""Autosave and crash recovery.

A lock file marks a running session. A clean exit removes it together with the
session's autosave. If a lock is found at start-up and its process is gone, the
previous session crashed and its autosave can be offered for recovery.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from rexjaw.core.config import config_dir
from rexjaw.core.project_io import load_project, save_project, sidecar_path
from rexjaw.core.scene import Project


def _autosave_dir() -> Path:
    d = config_dir() / "autosave"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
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
        for p in (self.autosave, sidecar_path(self.autosave), self.lock):
            if p.exists():
                p.unlink()


class AutosaveSession:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.dir = _autosave_dir()
        self.lock = self.dir / f"session_{self.pid}.lock"
        self.file = self.dir / f"session_{self.pid}.rjt"
        self.original = ""

    def start(self) -> None:
        self.lock.write_text(json.dumps({"pid": self.pid, "original": ""}), encoding="utf-8")

    def write(self, project: Project, original: str = "") -> Path:
        self.original = original
        save_project(project, self.file)
        self.lock.write_text(json.dumps({"pid": self.pid, "original": original}), encoding="utf-8")
        return self.file

    def end(self) -> None:
        for p in (self.file, sidecar_path(self.file), self.lock):
            if p.exists():
                p.unlink()

    @staticmethod
    def find_recoverable() -> list[Recoverable]:
        out = []
        for lock in _autosave_dir().glob("session_*.lock"):
            try:
                info = json.loads(lock.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            pid = int(info.get("pid", 0))
            if pid == os.getpid() or _pid_alive(pid):
                continue
            auto = lock.with_suffix(".rjt")
            if auto.exists():
                out.append(Recoverable(auto, str(info.get("original", "")), lock))
            else:
                lock.unlink(missing_ok=True)
        return out
