"""The state behind the dashboard: phases, results, the running job and the log.

    python experiment/lab.py task 2.3 done "note"      todo | doing | done | failed
    python experiment/lab.py now "Writing the blur matcher"
    python experiment/lab.py log "text"
    python experiment/lab.py guard                     fingerprint the working build (once)

The benchmark uses the functions directly (result, job, preview).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / "state"
PREVIEW = STATE / "preview"


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load(name: str, default):
    try:
        return json.loads((STATE / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(name: str, data) -> None:
    STATE.mkdir(exist_ok=True)
    tmp = STATE / f"{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    for _ in range(40):                       # the page may be reading the file
        try:
            tmp.replace(STATE / name)
            return
        except PermissionError:
            time.sleep(0.025)
    tmp.unlink(missing_ok=True)


def log(text: str, kind: str = "info") -> None:
    STATE.mkdir(exist_ok=True)
    with open(STATE / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": stamp(), "kind": kind, "text": text}, ensure_ascii=False) + "\n")


def now(text: str) -> None:
    p = load("plan.json", {})
    p["now"], p["updated"] = text, stamp()
    save("plan.json", p)


def task(tid: str, status: str, note: str = "") -> None:
    p = load("plan.json", {})
    for ph in p["phases"]:
        for t in ph["tasks"]:
            if t["id"] == tid:
                t["status"] = status
                if note:
                    t["note"] = note
                st = [x["status"] for x in ph["tasks"]]
                if ph.get("status") != "failed":
                    ph["status"] = ("done" if all(s == "done" for s in st) else
                                    "todo" if all(s == "todo" for s in st) else "doing")
                p["updated"] = stamp()
                save("plan.json", p)
                log(f"{tid} {t['text']}: {status}" + (f" ({note})" if note else ""),
                    {"done": "good", "failed": "bad"}.get(status, "info"))
                return
    raise SystemExit(f"no task {tid}")


def gate(phase: int, status: str, note: str) -> None:
    """The gate of a phase: todo | met | missed."""
    p = load("plan.json", {})
    for ph in p["phases"]:
        if ph["id"] == phase:
            ph["gate_status"], ph["gate_note"] = status, note
    p["updated"] = stamp()
    save("plan.json", p)
    log(f"Gate of phase {phase} {status}: {note}", {"met": "good", "missed": "bad"}.get(status, "info"))


def result(shot: str, who: str, label: str = "", **numbers) -> None:
    """Latest numbers of `who` (working | tde | exp) on a shot; exp also keeps a history."""
    r = load("results.json", {"shots": {}, "history": []})
    r["shots"].setdefault(shot, {}).setdefault(who, {}).update(numbers)
    if who == "exp":
        r["history"].append(dict(time=stamp(), shot=shot, label=label, **numbers))
    save("results.json", r)


def job(title: str = "", done: float = 0.0, total: float = 0.0, detail: str = "") -> None:
    save("job.json", {"title": title, "done": done, "total": total, "detail": detail, "time": time.time()})


def working_files() -> dict[str, str]:
    out = {}
    for top in ("rexjaw", "cpp", "tests", "tools", "integrations"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(ROOT).as_posix()] = hashlib.sha1(p.read_bytes()).hexdigest()
    return out


def check_guard() -> dict:
    want = load("guard.json", {})
    if not want or not (HERE / "build").exists():      # merged on 19 December 2026: nothing left to guard
        return {"files": 0, "changed": [], "time": stamp()}
    have = working_files()
    ch = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    return {"files": len(want), "changed": ch[:20], "time": stamp()}


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or [""]
    if cmd == "task":
        task(*a)
    elif cmd == "gate":
        gate(int(a[0]), *a[1:])
    elif cmd == "now":
        now(a[0])
    elif cmd == "log":
        log(*a)
    elif cmd == "guard":
        if load("guard.json", {}) and a != ["--again"]:
            sys.exit("there is a fingerprint already; 'check' compares with it, 'guard --again' replaces it")
        save("guard.json", working_files())
        print(len(load("guard.json", {})), "files")
    elif cmd == "check":
        print(check_guard())
    else:
        print(__doc__)
