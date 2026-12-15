"""RexJaw writes down what goes wrong: a log per session, every unexpected error,
the stacks of a hard crash; and it starts, or says why it cannot."""
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rexjaw.core import diagnostics as D

ROOT = Path(__file__).resolve().parents[1]


def _python(code: str, cfg: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, REXJAW_CONFIG_DIR=str(cfg), QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", code, *args], env=env, cwd=ROOT, capture_output=True, text=True,
                          timeout=180)


# ------------------------------------------------------------------ the files

def test_a_session_writes_its_log_and_no_crash_file(tmp_path):
    s = D.start(tmp_path)
    try:
        assert s.crash_path.exists()
        logging.getLogger("rexjaw.test").warning("hello there")
    finally:
        s.close()
    assert "WARNING rexjaw.test: hello there" in s.path.read_text(encoding="utf-8")
    assert [p.suffix for p in tmp_path.iterdir()] == [".log"]
    s.close()                                              # twice is fine


def test_only_the_newest_sessions_are_kept(tmp_path):
    for i in range(30):
        (tmp_path / f"rexjaw_2026-01-{i + 1:02d}_120000_{i}.log").write_text("x")
    D.start(tmp_path).close()
    left = sorted(p.name for p in tmp_path.glob("*.log"))
    assert len(left) == D.KEEP and left[0] >= "rexjaw_2026-01-19"


def test_no_log_file_is_no_reason_not_to_start(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    assert D.start(blocked / "logs") is None


def test_a_hard_crash_leaves_a_report_that_is_told_once(tmp_path):
    r = _python("import sys; from pathlib import Path; from rexjaw.core import diagnostics as D\n"
                "s = D.start(Path(sys.argv[1]))\n"
                "def the_guilty_function():\n"
                "    import faulthandler; faulthandler._sigsegv()\n"
                "the_guilty_function()", tmp_path / "cfg", str(tmp_path))
    assert r.returncode != 0
    (report,) = D.crash_reports(tmp_path)
    assert "the_guilty_function" in report.read_text(encoding="utf-8")
    assert D.crash_reports(tmp_path) == [] and report.exists()


def test_a_session_ended_from_outside_is_no_crash(tmp_path):
    r = _python("import os, sys; from pathlib import Path; from rexjaw.core import diagnostics as D\n"
                "D.start(Path(sys.argv[1])); os._exit(1)", tmp_path / "cfg", str(tmp_path))
    assert r.returncode == 1 and list(tmp_path.glob("*.crash"))
    assert D.crash_reports(tmp_path) == [] and not list(tmp_path.glob("*.crash"))


# ---------------------------------------------------------- unexpected errors

@pytest.fixture
def hooks():
    told = []
    h = D.ErrorHooks(told.append)
    h.told = told
    h.install()
    yield h
    h.uninstall()


def test_a_repeating_error_is_counted_not_repeated(hooks, caplog):
    def broken_paint():
        raise ValueError("no such colour")

    for _ in range(120):
        try:
            broken_paint()
        except ValueError:
            sys.excepthook(*sys.exc_info())
    texts = [r.getMessage() for r in caplog.records]
    assert len(texts) == 3 and "broken_paint" in texts[0]
    assert "10 times" in texts[1] and "100 times" in texts[2]
    assert hooks.told[0] == "ValueError: no such colour" and len(hooks.told) == 3


def test_errors_of_threads_are_written_too(hooks, caplog):
    t = threading.Thread(target=lambda: 1 / 0, name="solver")
    t.start()
    t.join()
    assert "thread solver" in caplog.text and "ZeroDivisionError" in caplog.text
    assert hooks.told == ["ZeroDivisionError: division by zero"]


def test_the_hooks_go_away_again():
    old = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    h = D.ErrorHooks()
    h.install()
    assert sys.excepthook != old[0]
    h.uninstall()
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == old


def test_a_notice_that_fails_does_no_harm(caplog):
    def gone(_text):
        raise RuntimeError("already deleted")

    D.ErrorHooks(gone).handle(KeyError, KeyError("x"), None)
    assert "Unexpected error" in caplog.text


# ---------------------------------------------------------- the whole program

_RUN = """
import sys
from PySide6.QtCore import QTimer
import rexjaw.app as A
from rexjaw.ui.main_window import MainWindow
show = MainWindow.show
def patched(self):
    show(self)
    QTimer.singleShot(200, lambda: {act})
    QTimer.singleShot(1200, self.close)
MainWindow.show = patched
raise SystemExit(A.main(["rexjaw"]))
"""


def _logs(cfg: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in (cfg / "logs").glob("*.log"))


def test_rexjaw_starts_and_ends_cleanly(tmp_path):
    pytest.importorskip("PySide6")
    r = _python(_RUN.format(act="None"), tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    text = _logs(tmp_path)
    assert "RexJaw Tracker" in text and "C++ core" in text
    assert "CRITICAL" not in text
    assert not list((tmp_path / "logs").glob("*.crash")) and not list((tmp_path / "autosave").iterdir())


def test_an_error_in_a_button_is_seen_and_logged(tmp_path):
    pytest.importorskip("PySide6")
    act = "(print('BEFORE', flush=True), self.reg['view.fit'].triggered.connect(lambda: 1 / 0), " \
          "self.reg['view.fit'].trigger(), QTimer.singleShot(100, lambda: " \
          "print('SHOWN', self.statusBar().currentMessage(), flush=True)))"
    r = _python(_RUN.format(act=act), tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "SHOWN Something went wrong: ZeroDivisionError" in r.stdout
    assert "Unexpected error" in _logs(tmp_path) and "ZeroDivisionError" in _logs(tmp_path)


def test_a_missing_package_is_explained(tmp_path):
    r = _python("import runpy, sys\n"
                "class Block:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name == 'scipy': raise ModuleNotFoundError(\"No module named 'scipy'\", name='scipy')\n"
                "sys.meta_path.insert(0, Block()); sys.argv = ['rexjaw']\n"
                "runpy.run_module('rexjaw', run_name='__main__')", tmp_path)
    assert r.returncode == 3
    assert "could not start" in r.stderr and "scipy" in r.stderr and "setup_rexjaw.bat" in r.stderr


def test_a_window_that_cannot_be_built_is_explained(tmp_path):
    pytest.importorskip("PySide6")
    r = _python("import rexjaw.app as A\n"
                "def broken(_prefs): raise RuntimeError('no such panel')\n"
                "A.MainWindow = broken\n"
                "raise SystemExit(A.main(['rexjaw']))", tmp_path)
    assert r.returncode == 1
    assert "could not start" in r.stderr and "no such panel" in r.stderr
    assert "no such panel" in _logs(tmp_path)


def test_a_missing_core_is_mentioned(tmp_path):
    pytest.importorskip("PySide6")
    act = "print('SHOWN', self.statusBar().currentMessage(), flush=True)"
    block = ("import sys\n"
             "class Block:\n"
             "    def find_spec(self, name, path=None, target=None):\n"
             "        if name == 'rexjaw._track': raise ImportError(name)\n"
             "sys.meta_path.insert(0, Block())\n")
    r = _python(block + _RUN.format(act=act), tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "The C++ core is not built" in r.stdout and "_track" in _logs(tmp_path)
