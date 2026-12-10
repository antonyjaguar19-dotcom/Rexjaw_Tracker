"""High-contrast random textures for the QC scene (blobs and squares on noise),
so both trackers have plenty of corners. Deterministic (fixed seeds).

    python tools/qc/make_textures.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def texture(seed: int, size: int = 4096, blobs: int = 9000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = rng.random((size // 64, size // 64)).astype(np.float32)
    img = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    img = 0.35 + 0.3 * (img - img.min()) / (np.ptp(img) + 1e-6)
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tint = rng.uniform(0.75, 1.0, 3)
    img = (img * tint).astype(np.uint8)
    for _ in range(blobs):
        x, y = rng.integers(0, size, 2)
        v = int(rng.choice([rng.integers(0, 50), rng.integers(200, 256)]))
        col = (v, v, v) if rng.random() < 0.7 else tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.6:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(4, 28)), col, -1, cv2.LINE_AA)
        else:
            s = int(rng.integers(6, 40))
            cv2.rectangle(img, (int(x), int(y)), (int(x) + s, int(y) + int(rng.integers(6, 40))), col, -1)
    return img


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("ground", "wall", "box_a", "box_b", "box_c")):
        cv2.imwrite(str(out / f"{name}.png"), texture(100 + i, 4096 if name in ("ground", "wall") else 2048,
                                                       9000 if name in ("ground", "wall") else 2500))
    print("textures in", out)


if __name__ == "__main__":
    main()
