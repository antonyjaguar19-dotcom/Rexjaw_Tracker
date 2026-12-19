"""Live page of the upgrade experiment.

    python docs/upgrade_2026-12/dashboard/server.py [--port 8766]

Open http://127.0.0.1:8766. The page reads /api/state every second and a half:
the phases, the results, the running job, the log, and whether the working build
is still exactly as it was. Only listens on this computer.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lab  # noqa: E402

GUARD = {"files": 0, "changed": [], "time": ""}


def watch_guard() -> None:
    while True:
        try:
            GUARD.update(lab.check_guard())
        except OSError:
            pass
        time.sleep(60)


def tail_log(n: int = 60) -> list:
    try:
        lines = (lab.STATE / "log.jsonl").read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []
    out = []
    for s in reversed(lines):
        try:
            out.append(json.loads(s))
        except ValueError:
            pass
    return out


def state() -> dict:
    job = lab.load("job.json", {})
    job["age"] = time.time() - job.get("time", 0)
    shots = []
    if lab.PREVIEW.exists():
        shots = [{"name": p.stem, "v": int(p.stat().st_mtime)} for p in sorted(lab.PREVIEW.glob("*.jpg"))]
    return {"plan": lab.load("plan.json", {}), "results": lab.load("results.json", {"shots": {}, "history": []}),
            "job": job, "log": tail_log(), "guard": GUARD, "previews": shots}


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.send(json.dumps(state()).encode(), "application/json")
            elif path.startswith("/preview/"):
                name = Path(path).name
                p = lab.PREVIEW / name
                if p.suffix == ".jpg" and p.exists():
                    self.send(p.read_bytes(), "image/jpeg")
                else:
                    self.send(b"", "text/plain", 404)
            else:
                self.send(b"not found", "text/plain", 404)
        except (ConnectionError, OSError):
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    threading.Thread(target=watch_guard, daemon=True).start()
    print(f"RexJaw experiment dashboard: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Page).serve_forever()


if __name__ == "__main__":
    main()
