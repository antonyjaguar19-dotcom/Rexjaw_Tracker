"""One point's tracker: follows a pattern, a marker dot or a corner frame by frame.

Plate pixels come in and go out (first pixel centre at 0.5); inside, array
coordinates are used (plate - 0.5), matching rexjaw.core.track.kernels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.track import kernels
from rexjaw.core.track.data import TrackSettings
from rexjaw.core.track.image import FrameView, ImageRecipe

TRACKED, OCCLUDED, KEYED = "tracked", "occluded", "keyed"

# Jump stop rule: a match that lands much further from the predicted position
# than the run's recent matches did has usually slipped to a look-alike
# feature (a neighbouring dot of a regular texture, a feature turning away).
# The motion of a real feature changes smoothly, so its prediction residual
# stays near its recent values even on fast or shaky moves.
JUMP_FACTOR = 5.0       # stop when the residual exceeds this x the recent median ...
JUMP_MIN_PX = 3.0       # ... and this many pixels
JUMP_HISTORY = 8        # recent residuals kept
JUMP_MIN_STEPS = 3      # residuals needed before the rule applies


@dataclass
class Step:
    frame: int
    x: float          # plate pixels
    y: float
    quality: float
    status: str       # tracked | occluded | keyed
    newkey: bool = False   # made a keyframe while tracking (Create Keyframes While Tracking)


@dataclass
class Crop:
    img: np.ndarray     # cubic B-spline coefficients of the tracking image
    ox: int
    oy: int

    def local(self, c) -> np.ndarray:
        return np.array([c[0] - self.ox, c[1] - self.oy])


def box_matrix(angle_deg: float) -> np.ndarray:
    """2x2 matrix of an unscaled box rotated clockwise on screen (y down)."""
    a = math.radians(angle_deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def box_corners(cx: float, cy: float, w: float, h: float, angle_deg: float,
                A: np.ndarray | None = None) -> np.ndarray:
    """Four corners (plate pixels) of a w x h box at (cx, cy)."""
    M = box_matrix(angle_deg) if A is None else np.asarray(A).reshape(2, 2)
    u = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return u @ M.T + [cx, cy]


@dataclass
class PointTracker:
    point_id: str
    settings: TrackSettings
    recipe: ImageRecipe
    frame_w: int
    frame_h: int
    direction: int = 1
    anchors: dict[int, tuple[float, float]] = field(default_factory=dict)  # keyed plate xy
    masks: object = None          # MaskSet or None
    steps: list[Step] = field(default_factory=list)
    stopped: str = ""             # why the tracker stopped ("" while running)
    template_updates: int = 0
    neighbor_step: object = None  # (2,) motion of the neighbouring points onto this frame, or None
    recipe_at: object = None      # fn(frame) -> ImageRecipe when the image controls are animated

    def __post_init__(self) -> None:
        s = self.settings
        self.tw = max(5, int(round(s.pattern_w)))
        self.th = max(5, int(round(s.pattern_h)))
        self.sw = max(self.tw + 2, int(round(s.search_w)))
        self.sh = max(self.th + 2, int(round(s.search_h)))
        self.A = box_matrix(s.angle)
        self.c = np.zeros(2)
        self.hist: list[np.ndarray] = []
        self.T: np.ndarray | None = None
        self.ref_contrast = 1.0
        self.sign = 1.0
        self.hidden_for = 0
        self.resid: list[float] = []   # recent |match - prediction| (jump rule)

    # ------------------------------------------------------------ geometry

    def _radius(self, w: float, h: float) -> float:
        sv = float(np.linalg.norm(self.A, 2))
        return 0.5 * math.hypot(w, h) * sv

    def _crop(self, view: FrameView, c: np.ndarray) -> Crop:
        r = self._radius(self.sw, self.sh) + 8.0
        x0, y0 = int(math.floor(c[0] - r)), int(math.floor(c[1] - r))
        x1, y1 = int(math.ceil(c[0] + r)) + 1, int(math.ceil(c[1] + r)) + 1
        return Crop(kernels.prefilter(view.crop(x0, y0, x1, y1, self.recipe)), x0, y0)

    def _inside(self, c: np.ndarray) -> bool:
        r = self._radius(self.tw, self.th)
        return r <= c[0] <= self.frame_w - 1 - r and r <= c[1] <= self.frame_h - 1 - r

    # ---------------------------------------------------------------- start

    def start(self, frame: int, view: FrameView, x: float, y: float) -> None:
        """Take the reference pattern at plate position (x, y) on this frame."""
        self.c = np.array([x - 0.5, y - 0.5])
        self.hist = [self.c.copy()]
        crop = self._crop(view, self.c)
        self._take_template(crop)
        if self.settings.mode == "marker":
            self._init_marker(crop)
        self.steps.append(Step(frame, x, y, 1.0, KEYED))

    def _take_template(self, crop: Crop) -> None:
        self.T = kernels.sample_patch(crop.img, crop.local(self.c), self.A, self.tw, self.th)
        self.template_updates += 1

    # ---------------------------------------------------------------- steps

    def _predict(self) -> np.ndarray:
        h = self.hist
        if self.neighbor_step is not None:
            # Extrapolate Tracking Position: Using Neighboring Points
            return h[-1] + np.asarray(self.neighbor_step, float)
        mode = self.settings.predict
        if mode == "none" or len(h) < 2:
            return h[-1].copy()
        v = h[-1] - h[-2]
        if mode == "acceleration" and len(h) >= 3:
            a = v - (h[-2] - h[-3])
            return h[-1] + v + 0.5 * a
        return h[-1] + v

    def step(self, frame: int, view: FrameView | None) -> Step | None:
        """Track onto the next frame. Returns the step, or None when stopped."""
        if self.stopped:
            return None
        if self.recipe_at is not None:
            self.recipe = self.recipe_at(frame)
        s = self.settings
        pred = self._predict()
        key = self.anchors.get(frame)
        if key is not None:
            self.c = np.array([key[0] - 0.5, key[1] - 0.5])
            self._push(self.c)
            if view is not None:
                crop = self._crop(view, self.c)
                self._take_template(crop)
                if s.mode == "marker":
                    self._init_marker(crop)
            st = Step(frame, key[0], key[1], 1.0, KEYED)
            self.steps.append(st)
            return st
        if not self._inside(pred):
            self.stopped = "left the frame"
            return None
        covered = self.masks is not None and self.masks.covered(frame, pred[0] + 0.5, pred[1] + 0.5)
        if view is None or covered:
            self.hidden_for += 1
            self.resid.clear()     # the prediction is blind across a gap
            if self.hidden_for > s.max_occlusion:
                self.stopped = "hidden too long" if covered else "missing frames"
                return None
            self._push(pred)
            self.c = pred
            if view is None:
                return None
            st = Step(frame, pred[0] + 0.5, pred[1] + 0.5, 0.0, OCCLUDED)
            self.steps.append(st)
            return st
        crop = self._crop(view, pred)
        if s.mode == "marker":
            c, q = self._match_marker(crop, pred)
        elif s.mode == "corner":
            c, q = self._match_corner(crop, pred)
        else:
            c, q = self._match_pattern(crop, pred)
        if c is None or (q < s.min_quality and getattr(s, "stop_low", True)):
            self.stopped = f"quality {max(q, 0):.2f} below {s.min_quality:.2f}"
            return None
        if not self._inside(c):
            self.stopped = "left the frame"
            return None
        r = float(math.hypot(*(np.asarray(c) - pred)))
        if len(self.resid) >= JUMP_MIN_STEPS:
            limit = max(JUMP_MIN_PX, JUMP_FACTOR * float(np.median(self.resid)))
            if r > limit:
                self.stopped = f"jumped {r:.1f} px from the predicted position (limit {limit:.1f} px)"
                return None
        self.resid.append(r)
        if len(self.resid) > JUMP_HISTORY:
            self.resid.pop(0)
        self.hidden_for = 0
        self.c = c
        self._push(c)
        if s.template == "every" or (s.template == "drift" and q < s.refresh_quality):
            self._take_template(self._crop(view, c))
        st = Step(frame, c[0] + 0.5, c[1] + 0.5, float(q), TRACKED)
        if getattr(s, "keys_while", False):        # Create Keyframes While Tracking
            from rexjaw.core.track.data import KEY_EVERY

            self.since_key = getattr(self, "since_key", 0) + 1
            if self.since_key >= KEY_EVERY:
                st.newkey, self.since_key = True, 0
        self.steps.append(st)
        return st

    def _push(self, c: np.ndarray) -> None:
        self.hist.append(np.array(c, float))
        if len(self.hist) > 4:
            self.hist.pop(0)

    # -------------------------------------------------------------- pattern

    def _coarse(self, crop: Crop, pred: np.ndarray) -> tuple[np.ndarray, float]:
        S = kernels.sample_patch(crop.img, crop.local(pred), self.A, self.sw, self.sh)
        M = kernels.ncc_map(S, self.T)
        px, py, v = kernels.subpixel_peak(M)
        du = px - 0.5 * (M.shape[1] - 1)
        dv = py - 0.5 * (M.shape[0] - 1)
        return pred + self.A @ np.array([du, dv]), v

    def _refine(self, crop: Crop, c: np.ndarray, model: str) -> tuple[np.ndarray | None, np.ndarray, float]:
        shift = max(3.0, 0.3 * min(self.tw, self.th))
        r = kernels.lk_refine(crop.img, self.T, crop.local(c), self.A, model, max_shift=shift)
        if r["diverged"] and model != "translation":
            r = kernels.lk_refine(crop.img, self.T, crop.local(c), self.A, "translation", max_shift=shift)
        if r["diverged"]:
            return None, self.A, 0.0
        out = np.array(r["c"]) + [crop.ox, crop.oy]
        return out, np.array(r["A"]).reshape(2, 2), max(0.0, float(r["ncc"]))

    def _match_pattern(self, crop: Crop, pred: np.ndarray):
        c0, v = self._coarse(crop, pred)
        model = self.settings.effective_deform() if hasattr(self.settings, "effective_deform") \
            else self.settings.deform
        c, A, q = self._refine(crop, c0, model)
        if c is None:
            return None, max(0.0, v) * 0.5
        for _ in range(int(getattr(self.settings, "deep", 0))):     # Deep Tracking: refine again
            self.A = A
            c2, A2, q2 = self._refine(crop, c, model)
            if c2 is None or q2 < q:
                break
            c, A, q = c2, A2, q2
        self.A = A
        return c, q

    # --------------------------------------------------------------- marker

    def _init_marker(self, crop: Crop) -> None:
        P = kernels.sample_patch(crop.img, crop.local(self.c), np.eye(2), self.tw, self.th)
        bg = float(np.median(_ring(P)))
        pol = self.settings.polarity
        if pol == "auto":
            core = P[self.th // 3: self.th - self.th // 3, self.tw // 3: self.tw - self.tw // 3]
            self.sign = 1.0 if core.mean() >= bg else -1.0
        else:
            self.sign = 1.0 if pol == "bright" else -1.0
        self.ref_contrast = max(1e-6, float((self.sign * (P - bg)).max()))
        c, _q, _k = self._centroid(crop, self.c)
        if c is not None:
            self.c = c
            self.hist[-1] = c.copy()

    def _centroid(self, crop: Crop, c: np.ndarray):
        u = np.arange(self.tw) - 0.5 * (self.tw - 1)
        v = np.arange(self.th) - 0.5 * (self.th - 1)
        uu, vv = np.meshgrid(u, v)
        c = np.array(c, float)
        contrast = 0.0
        for _ in range(12):
            P = kernels.sample_patch(crop.img, crop.local(c), np.eye(2), self.tw, self.th).astype(np.float64)
            bg = float(np.median(_ring(P)))
            w = self.sign * (P - bg)
            contrast = float(w.max())
            if contrast <= 0:
                return None, 0.0, 0.0
            w = np.clip(w - 0.25 * contrast, 0.0, None)
            sw = w.sum()
            if sw <= 0:
                return None, 0.0, 0.0
            d = np.array([(w * uu).sum() / sw, (w * vv).sum() / sw])
            d = np.clip(d, -0.25 * self.tw, 0.25 * self.tw)
            c = c + d
            if math.hypot(*d) < 1e-4:
                break
        P = kernels.sample_patch(crop.img, crop.local(c), np.eye(2), self.tw, self.th).astype(np.float64)
        sym = _ncc(P, P[::-1, ::-1])
        return c, max(0.0, sym), contrast

    def _match_marker(self, crop: Crop, pred: np.ndarray):
        c0, _v = self._coarse(crop, pred)
        c, sym, contrast = self._centroid(crop, c0)
        if c is None:
            return None, 0.0
        q = sym * min(1.0, contrast / (0.5 * self.ref_contrast))
        return c, q

    # --------------------------------------------------------------- corner

    def _match_corner(self, crop: Crop, pred: np.ndarray):
        c0, v = self._coarse(crop, pred)
        c, _A, q = self._refine(crop, c0, "translation")
        if c is None:
            return None, max(0.0, v) * 0.5
        n = self.tw + 2
        m = self.th + 2
        u = np.arange(self.tw) - 0.5 * (self.tw - 1)
        vv_ = np.arange(self.th) - 0.5 * (self.th - 1)
        uu, vv = np.meshgrid(u, vv_)
        sig = 0.3 * min(self.tw, self.th)
        gw = np.exp(-(uu ** 2 + vv ** 2) / (2 * sig * sig))
        good = True
        for _ in range(8):
            P = kernels.sample_patch(crop.img, crop.local(c), np.eye(2), n, m).astype(np.float64)
            gx = 0.5 * (P[1:-1, 2:] - P[1:-1, :-2])
            gy = 0.5 * (P[2:, 1:-1] - P[:-2, 1:-1])
            a, b, d = (gw * gx * gx).sum(), (gw * gx * gy).sum(), (gw * gy * gy).sum()
            N = np.array([[a, b], [b, d]])
            ev = np.linalg.eigvalsh(N)
            if ev[1] <= 0 or ev[0] / ev[1] < 0.02:
                good = False   # an edge or flat area: keep the pattern match
                break
            rhs = np.array([(gw * (gx * gx * uu + gx * gy * vv)).sum(),
                            (gw * (gx * gy * uu + gy * gy * vv)).sum()])
            off = np.linalg.solve(N, rhs)
            off = np.clip(off, -0.25 * self.tw, 0.25 * self.tw)
            c = c + off
            if math.hypot(*off) < 1e-4:
                break
        return c, q if good else q * 0.75

    # ---------------------------------------------------------------- state

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.c[0] + 0.5), float(self.c[1] + 0.5)


def _ring(P: np.ndarray) -> np.ndarray:
    return np.concatenate([P[0], P[-1], P[1:-1, 0], P[1:-1, -1]])


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-15 else 0.0
