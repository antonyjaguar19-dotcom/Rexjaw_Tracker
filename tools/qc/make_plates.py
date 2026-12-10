"""Turn the overscan renders of a shot into the final plates and pick seeds.

    python tools/qc/make_plates.py SHOT_DIR

plates/####.png  1920 x 1080, lens distortion of the frame applied
seeds.json       the same seed points for both trackers: frame, x, y (pixels,
                 origin top-left, y down) plus their true 3D position
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ldmodel as L  # noqa: E402
from gtlib import GT  # noqa: E402
from shots import H, OVERSCAN, W  # noqa: E402

SEED_FRAMES = (0.0, 0.33, 0.66, 1.0)
PER_FRAME = 36


def main() -> None:
    d = Path(sys.argv[1])
    gt = GT(d)
    out = d / "plates"
    out.mkdir(exist_ok=True)
    xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    ow, oh = round(W * OVERSCAN), round(H * OVERSCAN)
    for f in gt.frames:
        src = cv2.imread(str(d / "undist" / f"{f:04d}.png"), cv2.IMREAD_COLOR)
        lens = gt.lens(f)
        ux, uy = L.undistort_px(xs, ys, lens["c2"], lens["c4"])
        mx = (ux + (ow - W) / 2 - 0.5).astype(np.float32)
        my = (uy + (oh - H) / 2 - 0.5).astype(np.float32)
        plate = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(out / f"{f:04d}.png"), plate)
    # seeds: corners spread over the image at a few frames, kept only on scene geometry
    seeds = []
    for t in SEED_FRAMES:
        f = gt.frames[round(t * (len(gt.frames) - 1))]
        g = cv2.cvtColor(cv2.imread(str(out / f"{f:04d}.png")), cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(g)
        mask[70:H - 70, 70:W - 70] = 255
        for s in seeds:
            if s["frame"] == f:
                cv2.circle(mask, (int(s["x"]), int(s["y"])), 80, 0, -1)
        pts = cv2.goodFeaturesToTrack(g, PER_FRAME * 3, 0.05, 70, mask=mask, blockSize=9)
        pts = cv2.cornerSubPix(g, pts, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
        n = 0
        for (x, y) in pts.reshape(-1, 2):
            o, dr = gt.ray(f, float(x) + 0.5, float(y) + 0.5)
            X = gt.raycast(o, dr)
            if X is None:
                continue
            seeds.append(dict(id=f"p{len(seeds):03d}", frame=f, x=float(x) + 0.5, y=float(y) + 0.5,
                              world=[float(v) for v in X]))
            n += 1
            if n >= PER_FRAME:
                break
    (d / "seeds.json").write_text(json.dumps(seeds, indent=1))
    print(d.name, "plates", len(gt.frames), "seeds", len(seeds))


if __name__ == "__main__":
    main()
