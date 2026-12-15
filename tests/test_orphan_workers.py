"""Helper processes do not outlive the app."""
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = """
import sys, time
from rexjaw.core.decode_pool import DecodePool, _noop
if __name__ == "__main__":
    p = DecodePool(1)
    print(p._pool.submit(_noop).result(), flush=True)
    time.sleep(60)
"""


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_worker_ends_when_the_app_is_killed(tmp_path):
    f = tmp_path / "app.py"
    f.write_text(CODE)
    app = subprocess.Popen([sys.executable, str(f)], stdout=subprocess.PIPE, text=True,
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    pid = int(app.stdout.readline())
    assert _alive(pid)
    app.kill()
    app.wait()
    end = time.time() + 60
    while _alive(pid) and time.time() < end:
        time.sleep(0.2)
    assert not _alive(pid)
