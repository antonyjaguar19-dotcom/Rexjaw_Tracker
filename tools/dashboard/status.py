"""Update the dashboard's state files from a shell (used by Claude and by Agy).

    python tools/dashboard/status.py claude working "Auditing Object Browser menus"
    python tools/dashboard/status.py claude idle
    python tools/dashboard/status.py log agy "Fixed OB-3: right-click menu order"
    python tools/dashboard/status.py task OB-3 done agy "note text"
        statuses: todo, doing, done (fixed, waiting for Claude's check), verified, blocked
    python tools/dashboard/status.py add tasks.json     merge a list of tasks from a JSON file
    python tools/dashboard/status.py ask agy MAIN-8 "Build the Maya live bridge?" "Yes|No, skip it"
        put a question in the dashboard's Questions list (options optional, split by |);
        a task set to "blocked" with a note also becomes a question
    python tools/dashboard/status.py questions          list open questions and new answers
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

STATE = Path("E:/QC_3DE_vs_RexJaw/dashboard")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(who: str, text: str) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now(), "who": who, "text": text}, ensure_ascii=False) + "\n")


def load_tasks() -> list:
    p = STATE / "tasks.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def save_tasks(tasks: list) -> None:
    tmp = STATE / "tasks.json.tmp"
    tmp.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE / "tasks.json")


def load_questions() -> list:
    p = STATE / "questions.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def save_questions(qs: list) -> None:
    tmp = STATE / "questions.json.tmp"
    tmp.write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE / "questions.json")


def ask(who: str, task: str, question: str, options: str = "") -> str:
    qs = load_questions()
    for q in qs:   # the same open question is not asked twice
        if q.get("status") == "open" and q.get("task") == task and q.get("question") == question:
            return q["id"]
    qid = f"Q{len(qs) + 1}"
    qs.append({"id": qid, "from": who, "task": task, "question": question,
               "options": [o.strip() for o in options.split("|") if o.strip()],
               "status": "open", "asked": now()})
    save_questions(qs)
    log(who, f"asks {qid}" + (f" ({task})" if task else "") + f": {question}")
    return qid


def main(a: list[str]) -> None:
    if a[0] == "claude":
        st = {"status": a[1], "doing": " ".join(a[2:]), "updated": now()}
        (STATE / "claude_status.json").write_text(json.dumps(st), encoding="utf-8")
        if st["doing"]:
            log("claude", st["doing"])
    elif a[0] == "log":
        log(a[1], " ".join(a[2:]))
    elif a[0] == "task":
        tasks = load_tasks()
        for t in tasks:
            if t["id"] == a[1]:
                t["status"] = a[2]
                if len(a) > 3:
                    t["owner"] = a[3]
                if len(a) > 4:
                    t["note"] = " ".join(a[4:])
                t["updated"] = now()
                save_tasks(tasks)
                if a[2] == "blocked" and len(a) > 4:
                    ask(a[3], a[1], " ".join(a[4:]))
                log(a[3] if len(a) > 3 else "?", f"{a[1]} -> {a[2]}" + (f": {' '.join(a[4:])}" if len(a) > 4 else ""))
                return
        raise SystemExit(f"no task {a[1]}")
    elif a[0] == "ask":
        print(ask(a[1], a[2], a[3], a[4] if len(a) > 4 else ""))
    elif a[0] == "questions":
        for q in load_questions():
            if q.get("status") == "open":
                print(f"{q['id']} [{q.get('from')}] {q.get('task', '')}: {q['question']}  (waiting)")
            else:
                print(f"{q['id']} [{q.get('from')}] {q.get('task', '')}: {q['question']}  -> {q.get('answer')}")
    elif a[0] == "add":
        new = json.loads(Path(a[1]).read_text(encoding="utf-8"))
        tasks = load_tasks()
        have = {t["id"]: t for t in tasks}
        for t in new:
            t.setdefault("status", "todo")
            t.setdefault("owner", "agy")
            t.setdefault("updated", now())
            if t["id"] in have:
                have[t["id"]].update({k: v for k, v in t.items() if k not in ("status", "updated")})
            else:
                tasks.append(t)
        save_tasks(tasks)
        log("claude", f"added {len(new)} tasks")


if __name__ == "__main__":
    main(sys.argv[1:])
