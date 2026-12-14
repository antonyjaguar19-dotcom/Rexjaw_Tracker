"""Capture open menus of a running 3DEqualizer4 window (Windows only).

    python tools/parity/cap3de.py jobs.json out_dir

jobs.json: [{"name": "ob_config", "press": [x, y], "path": [[x, y], ...],
             "button": "left"|"right"}, ...]
For each job: screenshot, press the mouse button at "press" and keep it held
(3DE's menus follow a held button), glide through "path" (to open submenus),
screenshot again, glide away and release outside any menu, press Esc. The
part of the screen that changed is cropped and saved as out_dir/<name>.png.

Screen coordinates are physical pixels (the process is DPI aware).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import sys
import time

u = ctypes.windll.user32
u.SetProcessDPIAware()
DOWN = {"left": 2, "right": 8}
UP = {"left": 4, "right": 16}


def glide(x, y, n=12):
    pt = wt.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    for i in range(1, n + 1):
        tx, ty = pt.x + (x - pt.x) * i / n, pt.y + (y - pt.y) * i / n
        cur = wt.POINT()
        u.GetCursorPos(ctypes.byref(cur))
        u.mouse_event(1, int(round(tx - cur.x)), int(round(ty - cur.y)), 0, 0)
        time.sleep(0.015)
    u.SetCursorPos(int(x), int(y))
    u.mouse_event(1, 1, 0, 0, 0)
    u.mouse_event(1, -1, 0, 0, 0)


def key(vk):
    u.keybd_event(vk, 0, 0, 0)
    time.sleep(0.03)
    u.keybd_event(vk, 0, 2, 0)
    time.sleep(0.1)


def main():
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    scr = app.primaryScreen()

    def grab():
        img = scr.grabWindow(0).toImage().convertToFormat(QImage.Format_RGB888)
        w, h = img.width(), img.height()
        arr = np.frombuffer(img.constBits(), np.uint8, img.bytesPerLine() * h).reshape(h, img.bytesPerLine())
        return img, arr[:, : w * 3].reshape(h, w, 3).copy()

    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    rest = jobs[0].get("rest", [1280, 1400]) if jobs else [1280, 1400]
    for job in jobs:
        btn = job.get("button", "left")
        u.SetCursorPos(*rest)
        time.sleep(0.25)
        for cx, cy in job.get("pre_click", []):
            glide(cx, cy, 6)
            u.mouse_event(2, 0, 0, 0, 0)
            time.sleep(0.05)
            u.mouse_event(4, 0, 0, 0, 0)
            time.sleep(0.4)
        u.SetCursorPos(*rest)
        time.sleep(0.2)
        _, before = grab()
        x, y = job["press"]
        glide(x, y, 6)
        u.mouse_event(DOWN[btn], 0, 0, 0, 0)
        time.sleep(0.6)
        for px, py in job.get("path", []):
            glide(px, py)
            time.sleep(0.6)
        img, after = grab()
        # release somewhere harmless: back on the menu title (closes it) then Esc
        glide(*job.get("release", rest), 8)
        u.mouse_event(UP[btn], 0, 0, 0, 0)
        time.sleep(0.25)
        key(27)
        key(27)
        diff = np.abs(after.astype(np.int16) - before.astype(np.int16)).sum(2) > 30
        ys, xs = np.nonzero(diff)
        if len(xs) == 0:
            print(job["name"], "no change", flush=True)
            continue
        x0, x1 = max(0, xs.min() - 6), min(after.shape[1], xs.max() + 6)
        y0, y1 = max(0, ys.min() - 6), min(after.shape[0], ys.max() + 6)
        img.copy(int(x0), int(y0), int(x1 - x0), int(y1 - y0)).save(f"{out}/{job['name']}.png")
        print(job["name"], x0, y0, x1, y1, flush=True)
    import os

    os._exit(0)


if __name__ == "__main__":
    main()
