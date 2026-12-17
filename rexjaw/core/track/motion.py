"""How the whole picture moves from frame to frame (dense inverse search flow, OpenCV).

The tracker starts every search where the picture went, so a feature that jumps 100 px on a
whip pan is as easy to find as one that hardly moves. The same field gives the direction
and length of the motion blur at any place, and how a small patch is turned, scaled and
sheared from one frame to the next.

Plate pixels come in and go out (first pixel centre at 0.5). Fields are kept at a quarter
of the plate's size. Nothing here is trained: it is image matching only. No Qt.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SURE_MISS = 0.5            # flow that explains less than this much of the picture is tried again
WORK_WIDTH = 1920          # larger plates are measured at this width
KEEP = 4                   # the field is kept at 1/KEEP of the working size
JAC_STEP = 14.0            # plate pixels between the samples of a patch's stretch
GAMMA = 2.2                # tracking pictures are linear light to the power 1 / GAMMA
SHUTTERS = np.arange(0.0, 1.01, 0.1)


def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    F = dis.calc(a, b, None)
    miss = _miss(a, b, F)
    if miss > SURE_MISS:
        # a picture of small details only, on a fast pan: start from the shift of the whole picture
        wide = a.shape[1] // 4 * 4, a.shape[0] // 4 * 4
        lo = [cv2.resize(g[:wide[1], :wide[0]], (wide[0] // 4, wide[1] // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
              for g in (a, b)]
        (x, y), _ = cv2.phaseCorrelate(lo[0], lo[1], cv2.createHanningWindow((lo[0].shape[1], lo[0].shape[0]), cv2.CV_32F))
        start = np.empty_like(F)
        start[...] = (4 * x, 4 * y)
        again = dis.calc(a, b, start)
        if _miss(a, b, again) < miss:
            F = again
    return F


def _miss(a: np.ndarray, b: np.ndarray, F: np.ndarray) -> float:
    """How badly ``b``, moved back along the flow, looks like ``a``: 0 the same, 1 nothing alike."""
    s = 4
    h, w = a.shape[0] // s, a.shape[1] // s
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) * s
    f = F[::s, ::s][:h, :w]
    mx, my = x + f[..., 0], y + f[..., 1]
    inside = (mx >= 0) & (my >= 0) & (mx < a.shape[1] - 1) & (my < a.shape[0] - 1)
    if inside.sum() < 100:
        return 1.0
    p = a[::s, ::s][:h, :w][inside].astype(np.float32)
    q = cv2.remap(b, mx, my, cv2.INTER_LINEAR)[inside].astype(np.float32)
    return float(np.abs(p - q).mean() / max(np.abs(p - np.median(p)).mean(), 1.0))


class PictureMotion:
    """Motion fields of a range of frames. ``gray(frame)`` hands out uint8 pictures."""

    def __init__(self, width: int, height: int):
        self.w, self.h = int(width), int(height)
        self.scale = min(1.0, WORK_WIDTH / self.w)          # plate -> working size
        self.ahead: dict[int, np.ndarray] = {}              # frame -> field to frame + 1
        self.back: dict[int, np.ndarray] = {}               # frame -> field to frame - 1
        self.shutter = 0.0                                  # exposure as a share of a frame

    # ------------------------------------------------------------- measuring
    def _small(self, g: np.ndarray) -> np.ndarray:
        if self.scale >= 1.0:
            return g
        size = (round(self.w * self.scale), round(self.h * self.scale))
        return cv2.resize(g, size, interpolation=cv2.INTER_AREA)

    def _store(self, F: np.ndarray) -> np.ndarray:
        size = (max(2, F.shape[1] // KEEP), max(2, F.shape[0] // KEEP))
        F = cv2.resize(F, size, interpolation=cv2.INTER_AREA)
        return cv2.medianBlur(F[..., 0].copy(), 3)[..., None] if F.shape[2] == 1 else \
            np.dstack([cv2.medianBlur(F[..., k].copy(), 3) for k in (0, 1)]) / np.float32(self.scale)

    def measure(self, frames, gray, progress=None, cancel=None, workers: int = 6) -> None:
        """Both fields of every neighbouring pair in ``frames``."""
        frames = sorted(int(f) for f in frames)
        pairs = [(a, b) for a, b in zip(frames[:-1], frames[1:]) if b == a + 1 and a not in self.ahead]

        def one(pair):
            if cancel is not None and cancel():
                return
            a, b = pair
            A, B = gray(a), gray(b)
            if A is None or B is None:
                return
            A, B = self._small(A), self._small(B)
            self.ahead[a] = self._store(_flow(A, B))
            self.back[b] = self._store(_flow(B, A))

        with ThreadPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(one, pairs)):
                if progress is not None:
                    progress(k + 1, len(pairs))

    # --------------------------------------------------------------- reading
    def has(self, frame: int, step: int) -> bool:
        return int(frame) in (self.ahead if step > 0 else self.back)

    def at(self, frame: int, step: int, xy) -> np.ndarray:
        """(n, 2) how far plate positions ``xy`` of ``frame`` move to frame + step (+1 or -1)."""
        F = (self.ahead if step > 0 else self.back)[int(frame)]
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        sx, sy = F.shape[1] / self.w, F.shape[0] / self.h
        mx = (xy[:, 0] * sx - 0.5).astype(np.float32).reshape(-1, 1)
        my = (xy[:, 1] * sy - 0.5).astype(np.float32).reshape(-1, 1)
        return cv2.remap(F, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2).astype(float)

    def stretch(self, frame: int, step: int, xy) -> np.ndarray:
        """2x2 matrix: how a small patch at ``xy`` is turned and scaled on the way."""
        x, y = float(xy[0]), float(xy[1])
        s = JAC_STEP
        p = self.at(frame, step, [(x - s, y), (x + s, y), (x, y - s), (x, y + s)])
        J = np.eye(2) + np.stack([(p[1] - p[0]) / (2 * s), (p[3] - p[2]) / (2 * s)], 1)
        # at the edge of an object the samples lie on two things: no stretch then
        return J if np.abs(J - np.eye(2)).max() < 0.25 else np.eye(2)

    def speed(self, frame: int, xy) -> np.ndarray:
        """Plate pixels per frame the picture moves at ``xy`` in the middle of the exposure."""
        v, n = np.zeros(2), 0
        if self.has(frame, 1):
            v, n = v + self.at(frame, 1, xy)[0], n + 1
        if self.has(frame, -1):
            v, n = v - self.at(frame, -1, xy)[0], n + 1
        return v / max(n, 1)

    def blur(self, frame: int, xy) -> np.ndarray:
        """The streak motion blur leaves at ``xy``, plate pixels: row 0 its length and
        direction, row 1 its bend. At the share t (-0.5..0.5) of the exposure the picture
        is at t * row 0 + t * t * row 1 from where it is in the exposure's middle."""
        bend = np.zeros(2)
        if self.shutter > 0 and self.has(frame, 1) and self.has(frame, -1):
            bend = 0.5 * (self.at(frame, 1, xy)[0] + self.at(frame, -1, xy)[0]) * self.shutter ** 2
        return np.stack([self.shutter * self.speed(frame, xy), bend])


def line_kernel(v) -> np.ndarray | None:
    """Blur along a streak ``v`` (see PictureMotion.blur), whose middle of the exposure is the
    kernel's centre; None when it is too short to matter."""
    v = np.asarray(v, float).reshape(-1, 2)
    v, bend = v[0], (v[1] if len(v) > 1 else np.zeros(2))
    length = float(np.hypot(*v)) + 0.5 * float(np.hypot(*bend))
    if length < 0.7:
        return None
    r = int(np.ceil(0.5 * np.hypot(*v) + 0.25 * np.hypot(*bend))) + 1
    K = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    n = max(8, int(np.ceil(length * 4)))
    t = (np.arange(n) + 0.5) / n - 0.5
    x, y = r + t * v[0] + t * t * bend[0], r + t * v[1] + t * t * bend[1]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - ix, y - iy
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(K, (iy + dy, ix + dx), w)
    return K / K.sum()


def smear(img: np.ndarray, v) -> np.ndarray:
    """The picture as it would look moving along ``v`` during the exposure."""
    K = line_kernel(v)
    # filter2D correlates: turn the kernel round so that the picture moves along the streak
    if K is None:
        return img
    # light adds up in linear values; the tracking picture is gamma encoded
    lin = np.power(np.maximum(img, 0.0), GAMMA)
    lin = cv2.filter2D(lin, -1, K[::-1, ::-1].copy(), borderType=cv2.BORDER_REPLICATE)
    return np.power(np.maximum(lin, 0.0), 1.0 / GAMMA)
