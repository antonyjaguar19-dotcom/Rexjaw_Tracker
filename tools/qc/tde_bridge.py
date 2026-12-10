"""Send a Python script to the running 3DEqualizer (started with
scripts/bridge3de.py) and wait for it to finish."""
from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(r"E:\QC_3DE_vs_RexJaw")
IN = ROOT / "bridge" / "in"
OUT = ROOT / "bridge" / "out"
_n = [0]


def run(code: str, name: str = "", timeout: float = 3600.0) -> str:
    _n[0] += 1
    name = name or "job"
    stem = f"{int(time.time() * 1000)}_{_n[0]:03d}_{name}"
    log = OUT / f"{stem}.log"
    if log.exists():
        log.unlink()
    tmp = IN / f"{stem}.tmp"
    tmp.write_text(code, encoding="utf-8")
    os.replace(tmp, IN / f"{stem}.py")
    t0 = time.time()
    while not log.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"3DE did not finish {stem} in {timeout:.0f} s")
        time.sleep(0.3)
    time.sleep(0.1)
    text = log.read_text(encoding="utf-8", errors="replace")
    if text.startswith("ERROR"):
        raise RuntimeError(f"3DE script {name} failed:\n{text}")
    return text
