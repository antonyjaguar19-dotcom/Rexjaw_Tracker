"""Live dashboard for the 3DE parity work (RexJaw vs 3DEqualizer4).

    python tools/dashboard/server.py [--port 8765] [--state E:/QC_3DE_vs_RexJaw/dashboard]

Open http://127.0.0.1:8765. The page shows:

- the to-do list (tasks.json in the state folder), with live status and owner;
- Claude's status (claude_status.json, written by ``status.py``);
- Agy's status, read from the screen of the running agy.exe console
  (``agy_console.py``): working, idle or not running, with the last screen lines;
- the activity log (log.jsonl);
- a message box: a message to Agy is typed into its console, a message to Claude
  is appended to inbox_claude.jsonl, which the Claude session watches.

Only listens on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
BUSY_MARKS = ("esc to interrupt", "esc to cancel", "thinking", "working", "running", "generating",
              "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class State:
    def __init__(self, folder: Path):
        self.dir = folder
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.agy = {"status": "unknown", "pid": None, "screen": "", "updated": ""}
        for name, default in (("tasks.json", []), ("claude_status.json",
                                                   {"status": "idle", "doing": "", "updated": now()})):
            p = self.dir / name
            if not p.exists():
                p.write_text(json.dumps(default, indent=2), encoding="utf-8")

    def read_json(self, name: str, default):
        try:
            return json.loads((self.dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    def tail_jsonl(self, name: str, n: int = 200) -> list:
        p = self.dir / name
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def append(self, name: str, rec: dict) -> None:
        with self.lock, open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log(self, who: str, text: str) -> None:
        self.append("log.jsonl", {"time": now(), "who": who, "text": text})

    def set_task(self, tid: str, **fields) -> bool:
        with self.lock:
            tasks = self.read_json("tasks.json", [])
            for t in tasks:
                if str(t.get("id")) == str(tid):
                    t.update(fields)
                    t["updated"] = now()
                    (self.dir / "tasks.json").write_text(json.dumps(tasks, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
                    return True
        return False

    # ---------------------------------------------------------------- agy

    def poll_agy(self) -> None:
        while True:
            try:
                pid = subprocess.run([PY, str(HERE / "agy_console.py"), "find"], capture_output=True,
                                     text=True, timeout=20).stdout.strip()
                if not pid:
                    self.agy = {"status": "offline", "pid": None, "screen": "", "updated": now()}
                else:
                    scr = subprocess.run([PY, str(HERE / "agy_console.py"), "read", pid], capture_output=True,
                                         timeout=20, encoding="utf-8", errors="replace").stdout
                    lines = [ln for ln in scr.splitlines() if ln.strip()]
                    low = "\n".join(lines[-12:]).lower()
                    busy = any(m in low for m in BUSY_MARKS)
                    self.agy = {"status": "working" if busy else "idle", "pid": int(pid),
                                "screen": "\n".join(lines[-40:]), "updated": now()}
            except Exception as e:  # keep polling whatever happens
                self.agy = {"status": "unknown", "pid": None, "screen": f"poll error: {e}", "updated": now()}
            time.sleep(3)

    def send_agy(self, text: str) -> str:
        pid = self.agy.get("pid")
        if not pid:
            return "Agy is not running"
        tmp = self.dir / "_agy_msg.txt"
        tmp.write_text(text, encoding="utf-8")
        r = subprocess.run([PY, str(HERE / "agy_console.py"), "send", str(pid), str(tmp)],
                           capture_output=True, text=True, timeout=60)
        return "sent" if r.returncode == 0 else f"failed: {r.stderr.strip()[-300:]}"

    def snapshot(self) -> dict:
        tasks = self.read_json("tasks.json", [])
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t.get("status", "todo")] = counts.get(t.get("status", "todo"), 0) + 1
        return {"time": now(), "tasks": tasks, "counts": counts,
                "claude": self.read_json("claude_status.json", {}), "agy": self.agy,
                "log": self.tail_jsonl("log.jsonl", 300), "inbox": self.tail_jsonl("inbox_claude.jsonl", 50),
                "sent_agy": self.tail_jsonl("sent_agy.jsonl", 50),
                "questions": self.read_json("questions.json", []),
                "page": int((HERE / "index.html").stat().st_mtime)}

    def answer(self, qid: str, text: str) -> str:
        """Record the user's answer to a question and pass it to whoever asked."""
        qs = self.read_json("questions.json", [])
        q = next((x for x in qs if x.get("id") == qid), None)
        if q is None:
            return "no such question"
        q.update(status="answered", answer=text, answered=now())
        tmp = self.dir / "questions.json.tmp"
        tmp.write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "questions.json")
        msg = f"Answer to {qid}" + (f" (task {q['task']})" if q.get("task") else "") + \
              f": {q.get('question', '')} -> {text}"
        self.log("you", msg)
        # Claude always hears about answers (it checks the work); Agy too when Agy asked
        self.append("inbox_claude.jsonl", {"time": now(), "text": msg, "question": qid})
        if q.get("from") == "agy":
            res = self.send_agy(msg + ". Carry on with that task.")
            self.append("sent_agy.jsonl", {"time": now(), "text": msg, "result": res})
            return f"recorded, sent to Agy: {res}"
        return "recorded, sent to Claude"


def make_handler(state: State):
    page = (HERE / "index.html").read_bytes

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/api/state"):
                return self._json(state.snapshot())
            if self.path in ("/", "/index.html"):
                data = page()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"error": "bad json"}, 400)
            if self.path == "/api/send":
                to, text = body.get("to"), str(body.get("text", "")).strip()
                if not text:
                    return self._json({"error": "empty"}, 400)
                if to == "agy":
                    res = state.send_agy(text)
                    state.append("sent_agy.jsonl", {"time": now(), "text": text, "result": res})
                    state.log("you", f"to Agy: {text}  [{res}]")
                    return self._json({"result": res})
                if to == "claude":
                    state.append("inbox_claude.jsonl", {"time": now(), "text": text})
                    state.log("you", f"to Claude: {text}")
                    return self._json({"result": "queued for Claude"})
                return self._json({"error": "to must be agy or claude"}, 400)
            if self.path == "/api/answer":
                qid, text = body.get("id"), str(body.get("answer", "")).strip()
                if not qid or not text:
                    return self._json({"error": "id and answer needed"}, 400)
                return self._json({"result": state.answer(qid, text)})
            if self.path == "/api/task":
                ok = state.set_task(body.get("id"), **{k: v for k, v in body.items() if k in ("status", "owner",
                                                                                          "note")})
                if ok:
                    state.log("you", f"task {body.get('id')}: {body.get('status') or body.get('owner')}")
                return self._json({"ok": ok})
            self.send_error(404)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--state", default="E:/QC_3DE_vs_RexJaw/dashboard")
    a = ap.parse_args()
    state = State(Path(a.state))
    threading.Thread(target=state.poll_agy, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(state))
    print(f"dashboard on http://127.0.0.1:{a.port}  state {a.state}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
