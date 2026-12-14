"""Crawl 3DEqualizer4's menus on screen: every menu and submenu below a list of
starting points, saved as images plus a JSON tree (text is read afterwards with
``ocr.ps1``).

    python tools/parity/crawl3de.py starts.json out_dir

starts.json: [{"name": "ob_edit", "press": [x, y], "button": "left"|"right",
               "pre_click": [[x, y]]}, ...]

3DE's menus follow a held mouse button, so each menu is opened by pressing at
the start point and gliding along a path of item positions while the button
stays down. Inside an open menu the text rows are found from the image; the
crawler hovers each row and calls it a submenu row when a new panel appears
beside the menu. Each submenu is then crawled the same way (depth <= 3).
Everything is released over the menu title (or the right-click spot) and
closed with Esc, so no entry is ever chosen.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import sys
import time

import numpy as np

u = ctypes.windll.user32
u.SetProcessDPIAware()
DOWN = {"left": 2, "right": 8}
UP = {"left": 4, "right": 16}
REST = (1280, 1420)


def glide(x, y, n=10):
    pt = wt.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    for i in range(1, n + 1):
        tx, ty = pt.x + (x - pt.x) * i / n, pt.y + (y - pt.y) * i / n
        cur = wt.POINT()
        u.GetCursorPos(ctypes.byref(cur))
        u.mouse_event(1, int(round(tx - cur.x)), int(round(ty - cur.y)), 0, 0)
        time.sleep(0.01)
    u.SetCursorPos(int(x), int(y))
    u.mouse_event(1, 1, 0, 0, 0)
    u.mouse_event(1, -1, 0, 0, 0)


def esc():
    for _ in range(2):
        u.keybd_event(27, 0, 0, 0)
        time.sleep(0.03)
        u.keybd_event(27, 0, 2, 0)
        time.sleep(0.08)


class Crawler:
    def __init__(self, out):
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        self.app = QApplication.instance() or QApplication([])
        self.scr = self.app.primaryScreen()
        self.QImage = QImage
        self.out = out
        self.n = 0

    def grab(self):
        img = self.scr.grabWindow(0).toImage().convertToFormat(self.QImage.Format_RGB888)
        w, h = img.width(), img.height()
        a = np.frombuffer(img.constBits(), np.uint8, img.bytesPerLine() * h).reshape(h, img.bytesPerLine())
        return img, a[:, : w * 3].reshape(h, w, 3).astype(np.int16)

    @staticmethod
    def component(mask, pts):
        """Bounding box of the changed area that holds one of the points (gaps closed)."""
        import cv2

        m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for x, y in pts:
            x, y = int(x), int(y)
            if 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x] > 0:
                k = lab[y, x]
                sx, sy, sw, sh, area = stats[k]
                if sw >= 40 and sh >= 14:
                    best = [int(sx), int(sy), int(sx + sw), int(sy + sh)]
                    break
        return best

    @staticmethod
    def bbox(mask):
        ys, xs = np.nonzero(mask)
        if len(xs) < 30:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    def open(self, start, path):
        """Press at the start, glide the path; returns (before, after) images."""
        btn = start.get("button", "left")
        for cx, cy in start.get("pre_click", []):
            glide(cx, cy, 6)
            u.mouse_event(2, 0, 0, 0, 0)
            time.sleep(0.05)
            u.mouse_event(4, 0, 0, 0, 0)
            time.sleep(0.35)
        u.SetCursorPos(*REST)
        time.sleep(0.25)
        _, before = self.grab()
        glide(*start["press"], 6)
        u.mouse_event(DOWN[btn], 0, 0, 0, 0)
        time.sleep(0.55)
        for p in path:
            glide(p[0], p[1])
            time.sleep(0.5)
        return before

    def close(self, start):
        glide(*start["press"], 8)
        u.mouse_event(UP[start.get("button", "left")], 0, 0, 0, 0)
        time.sleep(0.2)
        esc()
        u.SetCursorPos(*REST)
        time.sleep(0.2)

    @staticmethod
    def rows(gray, box):
        x0, y0, x1, y1 = box
        sub = gray[y0:y1, x0 + 4:x1 - 4]
        prof = (sub > 140).sum(1)
        rows, run = [], None
        for i, v in enumerate(prof):
            if v > 2 and run is None:
                run = i
            elif v <= 2 and run is not None:
                if i - run >= 6:
                    rows.append(y0 + (run + i) // 2)
                run = None
        if run is not None and len(prof) - run >= 6:
            rows.append(y0 + (run + len(prof)) // 2)
        return rows

    def crawl(self, start, path=(), parent=None, depth=0, name=None):
        name = name or start["name"]
        before = self.open(start, list(path))
        img, after = self.grab()
        diff = np.abs(after - before).sum(2) > 40
        if parent is None:
            px, py = start["press"]
            pts = [(px + dx, py + dy) for dy in (22, 30, 15, 40) for dx in (10, 30, 0, 60)]
            box = self.component(diff, pts)
        else:
            ry = path[-1][1]
            mask = diff.copy()
            mask[parent[1]:parent[3], parent[0]:parent[2]] = False      # the parent menu itself
            pts = [(parent[2] + dx, ry + dy) for dx in (12, 25, 40) for dy in (0, -8, 8, -20, 20)]
            pts += [(parent[0] - dx, ry + dy) for dx in (12, 25, 40) for dy in (0, -8, 8)]
            box = self.component(mask, pts)
        node = {"name": name, "path": [list(p) for p in path], "box": box, "children": []}
        if box is None:
            self.close(start)
            node["error"] = "no menu"
            return node
        img.copy(box[0], box[1], box[2] - box[0], box[3] - box[1]).save(os.path.join(self.out, name + ".png"))
        gray = after.max(2)
        rows = self.rows(gray, box)
        node["rows"] = rows
        subs = []
        if depth < 3:
            for ry in rows:
                glide(box[0] + 30, ry, 4)
                time.sleep(0.4)
                _, now = self.grab()
                d = np.abs(now - after).sum(2) > 40
                d[box[1]:box[3], box[0]:box[2]] = False                 # the menu's own highlight
                pts = [(box[2] + dx, ry + dy) for dx in (12, 25, 40) for dy in (0, -8, 8, -20, 20)]
                pts += [(box[0] - dx, ry + dy) for dx in (12, 25, 40) for dy in (0, -8, 8)]
                sb = self.component(d, pts)
                if sb is not None and (sb[2] - sb[0]) * (sb[3] - sb[1]) > 2500:
                    subs.append(ry)
        self.close(start)
        node["submenu_rows"] = subs
        for k, ry in enumerate(subs):
            node["children"].append(self.crawl(start, list(path) + [[box[0] + 30, ry]], box, depth + 1,
                                               f"{name}__{k}"))
        return node


def main():
    starts = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    c = Crawler(out)
    tree = []
    for s in starts:
        t0 = time.time()
        try:
            tree.append(c.crawl(s))
        except Exception as e:  # noqa: BLE001
            tree.append({"name": s["name"], "error": repr(e)})
            esc()
        print(s["name"], f"{time.time() - t0:.0f}s", flush=True)
        json.dump(tree, open(os.path.join(out, "tree.json"), "w"), indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()
