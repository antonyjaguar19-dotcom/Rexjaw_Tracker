"""Shared UI helpers for the pipeline extensions: background jobs and settings.

`BackgroundJob` runs a callable(progress, cancel) on a QThread and reports
progress, so long renders never block the UI.  `remember` / `recall` keep the
last-used dialog settings in the user's config folder.
"""
from __future__ import annotations

import json

from PySide6.QtCore import QObject, QThread, Signal

from rexjaw.core.config import config_dir


class _Worker(QObject):
    progress = Signal(float, str)
    finished = Signal(object, object)       # result, error

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancelled = False

    def run(self):
        try:
            res = self.fn(lambda f, t: self.progress.emit(float(f), str(t)), lambda: self.cancelled)
            self.finished.emit(res, None)
        except Exception as exc:  # reported by the owner
            self.finished.emit(None, exc)


class BackgroundJob(QObject):
    """Run fn(progress, cancel) in a worker thread. Signals: progress(frac, text), done(result, error)."""

    progress = Signal(float, str)
    done = Signal(object, object)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.worker = _Worker(fn)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress)
        self.worker.finished.connect(self._finished)
        self.running = False

    def start(self) -> None:
        self.running = True
        self.thread.start()

    def cancel(self) -> None:
        self.worker.cancelled = True

    def _finished(self, res, err) -> None:
        self.thread.quit()
        self.thread.wait()
        self.running = False
        self.done.emit(res, err)

    def wait(self, timeout_s: float = 600.0) -> None:
        """Block (processing events) until done: for scripts and tests."""
        import time

        from PySide6.QtWidgets import QApplication

        t0 = time.time()
        while self.running and time.time() - t0 < timeout_s:
            self.thread.wait(20)
            QApplication.processEvents()


def _settings_file():
    return config_dir() / "pipeline.json"


def recall(key: str) -> dict:
    try:
        return dict(json.loads(_settings_file().read_text(encoding="utf-8")).get(key, {}))
    except (OSError, ValueError, AttributeError):
        return {}


def remember(key: str, value: dict) -> None:
    try:
        data = json.loads(_settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data[key] = value
    try:
        _settings_file().write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def default_dir(window) -> str:
    p = window.session.path
    return str(p.parent) if p else str(config_dir())
