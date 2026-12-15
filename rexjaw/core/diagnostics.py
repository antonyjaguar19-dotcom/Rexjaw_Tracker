"""What RexJaw writes down about itself, so that a problem on an artist's machine
can be found afterwards. No Qt.

    <config>/logs/rexjaw_<date>_<time>_<process>.log     everything the Log window
        shows, Qt's own messages, and every unexpected error with its traceback
    <config>/logs/rexjaw_<date>_<time>_<process>.crash   the Python stacks at a hard
        crash (faulthandler); gone again when RexJaw ends normally

Each session has its own pair, so two RexJaws never write to one file. The
newest KEEP sessions stay.
"""
from __future__ import annotations

import faulthandler
import logging
import os
import platform
import sys
import threading
import time
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from rexjaw.core.config import config_dir

log = logging.getLogger("rexjaw")

KEEP = 12                    # sessions
MAX_BYTES = 4_000_000        # per log file, two files per session at most
NATIVE_MODULES = ("_core", "_lens", "_track", "_solve")
BUILD_HINT = r".venv\Scripts\python.exe tools\build_core.py"


def logs_dir() -> Path:
    d = config_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


class SessionLog:
    """The log and crash file of this run."""

    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder) if folder is not None else logs_dir()
        stem = f"rexjaw_{time.strftime('%Y-%m-%d_%H%M%S')}_{os.getpid()}"
        self.path = self.folder / f"{stem}.log"
        self.crash_path = self.folder / f"{stem}.crash"
        self.handler = RotatingFileHandler(self.path, maxBytes=MAX_BYTES, backupCount=1, encoding="utf-8",
                                           delay=True)
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root = logging.getLogger()
        root.addHandler(self.handler)
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
        self._crash = open(self.crash_path, "w", encoding="utf-8")       # noqa: SIM115 - open for the whole run
        faulthandler.enable(file=self._crash, all_threads=True)

    def close(self) -> None:
        """The session ended normally: no crash file."""
        if self._crash.closed:
            return
        faulthandler.disable()
        self._crash.close()
        try:
            self.crash_path.unlink(missing_ok=True)
        except OSError:
            pass
        logging.getLogger().removeHandler(self.handler)
        self.handler.close()


def start(folder: Path | None = None) -> SessionLog | None:
    """Open this session's files; None (and a message) when the disk refuses."""
    try:
        s = SessionLog(folder)
        _prune(s.folder)
        return s
    except OSError as exc:
        log.warning("No log file: %s", exc)
        return None


def _prune(folder: Path) -> None:
    for suffix in ("log", "log.1", "txt"):
        files = sorted(folder.glob(f"rexjaw_*.{suffix}"), key=lambda p: p.name, reverse=True)
        for p in files[KEEP:]:
            try:
                p.unlink()
            except OSError:
                pass                    # open in a running RexJaw


def crash_reports(folder: Path | None = None) -> list[Path]:
    """The reports of sessions that crashed since the last call, newest first.
    Each is told once: it is renamed to <session>_crash.txt, with the log beside it."""
    from rexjaw.core.autosave import _pid_alive

    out = []
    folder = Path(folder) if folder is not None else logs_dir()
    for p in sorted(folder.glob("rexjaw_*.crash"), key=lambda p: p.name, reverse=True):
        try:
            pid = int(p.stem.rsplit("_", 1)[1])
            if _pid_alive(pid, p.stat().st_mtime):
                continue
            if p.stat().st_size == 0:   # ended from outside (Task Manager, power cut): nothing to tell
                p.unlink()
                continue
            report = p.with_name(f"{p.stem}_crash.txt")
            os.replace(p, report)
            out.append(report)
        except (OSError, ValueError, IndexError):
            continue                    # held by a running RexJaw, or not ours
    return out


# ------------------------------------------------------------ unexpected errors

class ErrorHooks:
    """Write unexpected errors to the log and tell the artist.

    Qt goes on after an error in a button or a paint event, so without this the
    only sign is a line on a console nobody looks at. An error that repeats (a
    paint event runs many times a second) is written in full once, then counted
    at 10, 100, 1000 ... times."""

    def __init__(self, tell: Callable[[str], None] | None = None):
        self.tell = tell
        self.counts: dict[tuple, int] = {}
        self._lock = threading.Lock()
        self._old: tuple | None = None

    def install(self) -> None:
        self._old = (sys.excepthook, threading.excepthook, sys.unraisablehook)
        sys.excepthook = self.handle
        threading.excepthook = lambda a: self.handle(a.exc_type, a.exc_value, a.exc_traceback,
                                                     where=f" in thread {a.thread.name if a.thread else '?'}")
        sys.unraisablehook = self._unraisable

    def uninstall(self) -> None:
        if self._old is not None:
            sys.excepthook, threading.excepthook, sys.unraisablehook = self._old
            self._old = None

    def handle(self, kind, value, tb, where: str = "") -> None:
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, tb)
            return
        if issubclass(kind, SystemExit):
            return
        last = tb
        while last is not None and last.tb_next is not None:
            last = last.tb_next
        key = (kind, last.tb_frame.f_code.co_filename, last.tb_lineno) if last is not None else (kind, "", 0)
        with self._lock:
            n = self.counts[key] = self.counts.get(key, 0) + 1
        if n == 1:
            log.critical("Unexpected error%s\n%s", where, "".join(traceback.format_exception(kind, value, tb)).rstrip())
        elif str(n).strip("0") == "1":
            log.critical("Unexpected error, %d times now: %s: %s", n, kind.__name__, value)
        else:
            return
        if self.tell is not None:
            try:
                self.tell(f"{kind.__name__}: {value}")
            except Exception:           # the window may be closing
                pass

    def _unraisable(self, a) -> None:
        # raised where Python cannot pass it on (a destructor): worth knowing, nothing to tell the artist
        text = "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)).rstrip()
        log.warning("Ignored error%s\n%s", f" in {a.object!r}" if a.object is not None else "", text)


# ------------------------------------------------------------ this installation

def missing_native() -> list[str]:
    """The compiled modules that are not there (RexJaw then calculates in NumPy:
    the same results, much slower)."""
    import importlib

    out = []
    for name in NATIVE_MODULES:
        try:
            importlib.import_module(f"rexjaw.{name}")
        except ImportError:
            out.append(name)
    return out


def system_report() -> str:
    """One line per fact, for the top of the log."""
    from importlib import metadata

    from rexjaw import __version__
    from rexjaw.core.resources import total_ram_mb

    def version(package: str) -> str:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "missing"

    packages = ("PySide6", "numpy", "scipy", "OpenImageIO", "opencolorio", "opencv-python-headless", "PyOpenGL")
    missing = missing_native()
    return "\n".join((
        f"RexJaw Tracker {__version__}, Python {platform.python_version()}, {platform.platform()}",
        f"{os.cpu_count()} processors, {total_ram_mb() or '?'} MB of memory",
        ", ".join(f"{p} {version(p)}" for p in packages),
        "C++ core: " + (f"missing {', '.join(missing)}" if missing else "complete"),
    ))
