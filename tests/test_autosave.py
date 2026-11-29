"""Autosave files appear while working and are offered back after a crash."""
import json

from rexjaw.api import Session
from rexjaw.core.autosave import AutosaveSession


def test_crashed_session_is_recoverable():
    s = Session()
    s.add_camera(name="Hero")
    auto = AutosaveSession()
    auto.start()
    auto.write(s.project, original="C:/shots/a.rjt")
    # Pretend the session belonged to a process that has since died.
    dead_pid = 999_999
    lock = auto.lock.with_name(f"session_{dead_pid}.lock")
    auto.file.rename(auto.file.with_name(f"session_{dead_pid}.rjt"))
    lock.write_text(json.dumps({"pid": dead_pid, "original": "C:/shots/a.rjt"}))
    auto.lock.unlink()

    found = AutosaveSession.find_recoverable()
    assert len(found) == 1
    rec = found[0]
    assert rec.original == "C:/shots/a.rjt"
    assert rec.load().cameras[0].name == "Hero"
    rec.discard()
    assert AutosaveSession.find_recoverable() == []


def test_clean_exit_leaves_nothing():
    auto = AutosaveSession()
    auto.start()
    auto.write(Session().project)
    auto.end()
    assert not auto.file.exists() and not auto.lock.exists()
