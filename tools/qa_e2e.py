"""End-to-end QA runs of the synthetic shots through the real MainWindow (offscreen).

    python tools/qa_e2e.py [shot ...] [--shots build/qa/shots] [--out build/qa/e2e] [--points 36]

For each shot rendered by tools/synth/shots.py this drives the same code paths
as an artist: the Footage panel loads the plate, the Attribute editor values
set the filmback / lens, the track controller places points on markers
(clicked with 0.25 px noise) and tracks them both ways, the Solver panel
solves, the Scene menu orientation tools orient, the lineup controller lines
a cube up on a box, the Export and Render dialogs write every format, UD
plates and STMaps, and `python -m rexjaw.cli` runs in batch mode on the saved
project. Every number is compared with the shot's independent truth.json.
Writes <out>/<shot>/result.json and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "qa"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_qa_"))     # not the artist's settings
PY = sys.executable

from tools.synth import synth as S  # noqa: E402

# Shot -> how an artist would set it up (camera motion mode, solve toggles, lens).
SETUP = {
    "nodal_pan": dict(mode="nodal", focal=True),
    "handheld_blur": dict(mode="free", focal=True),
    "zoom": dict(mode="free", zoom=True),
    "distortion": dict(mode="free", focal=True, lens_model="classic", dist=["Distortion", "Quartic Distortion"]),
    "rolling_shutter": dict(mode="free", focal=True, rs=True),
    "moving_object": dict(mode="free", focal=True, object="mover"),
    "two_camera": dict(mode="free", focal=True),
    # variants (shot folder = the name before "+")
    "zoom+focal": dict(mode="free", focal=True, zoom=True),
    "two_camera+meta": dict(mode="free", focal=True, witness_factor=0.92),
}
START_FOCAL_FACTOR = 0.8          # the artist's starting focal is 20 % off


# ===================================================================== maths


def umeyama(A, B, scale=True):
    """s, R, t with B ~ s R A + t (least squares)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, D, Vt = np.linalg.svd(b.T @ a / len(A))
    E = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = float(np.trace(np.diag(D) @ E) / (a ** 2).sum(1).mean()) if scale else 1.0
    return s, R, mb - s * R @ ma


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(v.max()), 4)}


# ================================================================== harness


class E2E:
    def __init__(self, shot_dir: Path, out_dir: Path, n_points: int, seed: int = 7):
        from PySide6.QtWidgets import QApplication

        import qa_harness as H
        from rexjaw.core.config import Hotkeys, Prefs
        from rexjaw.ui.main_window import MainWindow

        self.H = H
        self.app = QApplication.instance()
        if self.app is None:
            from rexjaw.ui.viewport import set_default_gl_format

            set_default_gl_format()
            self.app = QApplication([])
            from rexjaw.ui import theme

            theme.apply(self.app)
        self.shot_dir, self.out = shot_dir, out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.truth = json.loads((shot_dir / "truth.json").read_text())
        self.name = self.truth["shot"]
        self.variant = out_dir.name
        self.setup = SETUP.get(self.variant, SETUP[self.name])
        self.n_points = n_points
        self.rng = np.random.default_rng(seed)
        self.trap = H.ErrorTrap(H.OFFSCREEN_IGNORE).install()
        self.dialogs = H.Dialogs(out_dir / "dialogs").install()
        self.dialogs.exercise = False
        self.win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
        self.win.show()
        H.settle(50)
        self.s = self.win.session
        self.res: dict = {"shot": self.name, "description": self.truth["description"], "steps": {},
                          "defects": [], "errors": []}
        self.feat: dict[str, str] = {}      # point id -> truth feature id
        self.cams: dict[str, object] = {}   # truth camera name -> Camera

    # ------------------------------------------------------------ utilities
    def dock(self, name):
        d = next(d for d in self.win.docks if d.objectName() == name)
        return getattr(d, "panel", None) or d.widget()

    def errors(self, step):
        errs = self.trap.take()
        try:
            new, _ = self.H.log_panel_errors(self.win, 0)
        except Exception:
            new = []
        errs = errs + [e for e in new if e not in errs]
        if errs:
            self.res["errors"].append({"step": step, "errors": errs[:10]})
        return errs

    def defect(self, area, sev, text):
        self.res["defects"].append({"area": area, "severity": sev, "text": text})
        print(f"   DEFECT [{sev}/{area}] {text}", flush=True)

    def step(self, name, fn):
        t0 = time.perf_counter()
        print(f" - {name}", flush=True)
        try:
            out = fn() or {}
            out["ok"] = out.get("ok", True)
        except Exception as exc:
            out = {"ok": False, "exception": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]}
            print(out["trace"], flush=True)
        out["seconds"] = round(time.perf_counter() - t0, 2)
        errs = self.errors(name)
        if errs:
            out["log_errors"] = errs[:5]
        self.res["steps"][name] = out
        print(f"   {json.dumps({k: v for k, v in out.items() if k != 'trace'}, default=str)[:900]}", flush=True)
        return out

    def tcam(self, cname):
        return self.truth["cameras"][cname]

    def rig(self, cname):
        """The synth CameraRig (for truth projection of arbitrary world points)."""
        from tools.synth import shots

        shot = getattr(shots, self.name)(frames=len(self.tcam("main")["frames"]), scale=self._scale())
        return {c.name: c for c in shot.cameras}[cname], shot

    def _scale(self):
        return self.tcam("main")["width"] / 960.0

    # ------------------------------------------------------------ steps
    def load(self):
        from rexjaw.core.geometry.xform import lens_of

        w, s = self.win, self.s
        out = {}
        for i, (cname, tc) in enumerate(self.truth["cameras"].items()):
            if i == 0:
                cam_id = None
            else:
                w.reg["create.camera"].trigger()
                self.H.settle()
                cam_id = s.project.cameras[-1].id
                w.footage.set_camera(cam_id)
            ext = "exr" if i == 0 else "jpg"           # main from EXR, witness from JPEG
            first = self.shot_dir / tc["files"][ext].replace("####", f"{tc['first_frame']:04d}")
            w.footage._set_footage(str(first))
            self.H.settle(30)
            cam = s.project.cameras[i]
            self.cams[cname] = cam
            lens = lens_of(s.project, cam)
            if lens is None or (i > 0 and lens.id == lens_of(s.project, s.project.cameras[0]).id):
                lens = s.add_lens(name=f"{cname} lens")
                s.set_attr(cam.id, "lens_id", lens.id)
            # what the artist knows: filmback, a rough focal, the witness offset
            s.set_attr(cam.id, "filmback", tuple(tc["filmback_mm"]))
            fac = self.setup.get("witness_factor", START_FOCAL_FACTOR) if i > 0 else START_FOCAL_FACTOR
            s.set_attr(lens.id, "focal_mm", round(tc["frames"][str(tc["first_frame"])]["focal_mm"] * fac, 1))
            if tc["frame_offset"]:
                s.set_attr(cam.id, "frame_offset", tc["frame_offset"])
            if self.setup.get("rs"):
                s.set_attr(cam.id, "rolling_shutter", True)
            if self.setup.get("lens_model") and i == 0:
                s.set_attr(lens.id, "model", self.setup["lens_model"])
            cam = s.project.find(cam.id)
            self.cams[cname] = cam
            out[cname] = {"frames": [cam.first_frame, cam.last_frame], "size": [cam.width, cam.height],
                          "footage": Path(cam.footage).name, "fps": cam.fps}
            exp = (tc["first_frame"], tc["last_frame"], tc["width"], tc["height"])
            got = (cam.first_frame, cam.last_frame, cam.width, cam.height)
            if got != exp:
                self.defect("shared core", "major", f"{cname}: footage loaded as frames/size {got}, expected {exp}")
                out["ok"] = False
        w.set_active_camera(s.project.cameras[0].id)
        self.H.settle(30)
        return out

    def pick_features(self, cname):
        tc = self.tcam(cname)
        f0, f1 = tc["first_frame"], tc["last_frame"]
        n = f1 - f0 + 1
        seed = (f0 + f1) // 2
        obj = self.setup.get("object")
        cands = []
        for fid, tr in tc["tracks"].items():
            fr = tr["frames"]
            if seed not in fr or len(fr) < 0.6 * n:
                continue
            xy = np.array(tr["xy"])[fr.index(seed)]
            cands.append((fid, xy, len(fr), fid.startswith(obj + ":") if obj else False))
        out = []
        groups = [[c for c in cands if c[3]], [c for c in cands if not c[3]]] if obj else [cands]
        for gi, grp in enumerate(groups):
            want = (12 if obj and gi == 0 else self.n_points)
            # spread over the frame: greedy farthest point from the longest tracks
            grp.sort(key=lambda c: -c[2])
            chosen = []
            for c in grp:
                if len(chosen) >= want:
                    break
                if all(np.linalg.norm(c[1] - d[1]) > 28 * self._scale() for d in chosen):
                    chosen.append(c)
            out += chosen
        return seed, out

    def place_and_track(self):
        w, s, tr = self.win, self.s, self.win.track
        out = {}
        obj = self.setup.get("object")
        obj_group = None
        w.reg["create.group_camera"].trigger()     # the environment's camera group
        self.H.settle()
        if obj:
            w.reg["create.group_object"].trigger()
            self.H.settle()
            obj_group = s.project.groups[-1]
        by_fid: dict[str, str] = {}
        for ci, cname in enumerate(self.truth["cameras"]):
            cam = self.cams[cname]
            w.set_active_camera(cam.id)
            seed, feats = self.pick_features(cname)
            if ci > 0:   # witness: key the points the main camera already has, where visible
                feats = [f for f in feats if f[0] in by_fid] + [f for f in feats if f[0] not in by_fid][:6]
            w.playback.seek(seed)
            self.H.settle(20)
            ids = []
            for fid, xy, _n, on_obj in feats:
                click = xy + self.rng.normal(0, 0.25, 2)
                if fid in by_fid:
                    w.browser.select([by_fid[fid]])
                    self.H.settle()
                    p = tr.place(float(click[0]), float(click[1]))
                else:
                    # Select a point of the target group, not the group itself: selecting a
                    # camera group makes its camera active (main_window._selection_to_camera).
                    grp = obj_group if on_obj else next(g for g in s.project.groups if g.kind == "camera")
                    grp = s.project.find(grp.id)
                    w.browser.select([grp.points[-1].id] if grp.points else [grp.id])
                    if w.active_camera().id != cam.id:
                        w.set_active_camera(cam.id)
                    self.H.settle()
                    p = tr.place(float(click[0]), float(click[1]), new_point=True)
                by_fid[fid] = p.id
                self.feat[p.id] = fid
                ids.append(p.id)
            pts = [s.project.find(i) for i in ids]
            # Blurring: 3DE's default (5x5) is meant for full-size plates; on the half-size
            # QA plates it smears the small dots, so the run tracks unblurred like an artist would
            tr.set_settings(pts, pattern_w=41.0 * self._scale(), pattern_h=41.0 * self._scale(),
                            search_w=101.0 * self._scale(), search_h=101.0 * self._scale(),
                            blur="none" if self._scale() < 1.0 else "medium")
            w.browser.select(ids)
            self.H.settle()
            t0 = time.perf_counter()
            msgs = []
            orig_msg = tr.message
            tr.message = lambda text, ms=5000: (msgs.append(text), orig_msg(text, ms))
            run = tr.track("both", ids)
            done = tr.wait(1800)
            tr.message = orig_msg
            secs = time.perf_counter() - t0
            if run is None or not done:
                self.defect("track", "blocker", f"{cname}: tracking did not start or finish")
            out[cname] = {"points": len(ids), "seed_frame": seed, "seconds": round(secs, 1),
                          "frames_per_s": round(len(ids) * (cam.last_frame - cam.first_frame + 1) / max(secs, 1e-6), 1),
                          "messages": msgs[:5], "playback": [w.playback.first, w.playback.last],
                          "accuracy_px": self.track_accuracy(cname, ids)}
        return out

    def track_accuracy(self, cname, ids):
        cam = self.cams[cname]
        tc = self.tcam(cname)
        errs, lost, false = [], 0, 0
        per_point = []
        for pid in ids:
            p = self.s.project.find(pid)
            t = p.tracks.get(cam.id)
            tt = tc["tracks"].get(self.feat[pid])
            if t is None or tt is None:
                continue
            truth = dict(zip(tt["frames"], map(np.array, tt["xy"])))
            got = {int(f): xy for f, xy, v in zip(t.frames, t.xy, t.valid) if v}
            e = [float(np.linalg.norm(got[f] - truth[f])) for f in got if f in truth]
            false += sum(1 for f in got if f not in truth)
            lost += sum(1 for f in truth if f not in got)
            errs += e
            per_point.append(float(np.median(e)) if e else np.nan)
        all_truth = sum(len(tc["tracks"][self.feat[p]]["frames"]) for p in ids if self.feat[p] in tc["tracks"])
        return {"error": stats(errs), "point_median": stats(per_point), "truth_frames_missed": lost,
                "truth_frames": all_truth, "frames_tracked_where_hidden": false,
                "points_over_1px_median": int(np.sum(np.array(per_point) > 1.0))}

    def solve(self, refine=False):
        panel = self.dock("dock.solve")
        st = self.setup
        i = panel.mode.findData(st["mode"])
        panel.mode.setCurrentIndex(i)
        panel.c_focal.setChecked(bool(st.get("focal")))
        panel.c_zoom.setChecked(bool(st.get("zoom")))
        panel.c_rs.setChecked(bool(st.get("rs")))
        panel.dist.setText(", ".join(st.get("dist", [])))
        t0 = time.perf_counter()
        panel.start(refine=refine, wait=True)
        self.H.settle(50)
        r = panel.last_result.report if panel.last_result is not None else None
        out = {"seconds": round(time.perf_counter() - t0, 1), "status": panel.status.text()[:300]}
        if r is None:
            self.defect("solve", "blocker", f"solve produced no result: {panel.status.text()}")
            out["ok"] = False
            return out
        out.update({"average_px": round(r.average_px, 4), "worst_px": round(r.worst_px, 4),
                    "params": r.params_solved, "messages": r.messages[:12],
                    "focal_mm": {k: round(v, 4) for k, v in r.focal_mm.items()},
                    "extra": {k: (round(v, 5) if isinstance(v, float) else str(v)) for k, v in r.extra.items()}})
        if st.get("dist"):
            bad = [m for m in r.messages if "no parameter" in m]
            if bad:
                out["dist_name_problem"] = bad
        return out

    # --------------------------------------------------------- truth compare
    def static_points(self):
        from rexjaw.core.geometry import xform

        p = self.s.project
        out = {}
        for g in p.groups:
            if g.kind not in ("camera",):
                continue
            for pt in g.points:
                if pt.solved and pt.id in self.feat:
                    out[pt.id] = xform.point_world(p, pt, p.cameras[0].first_frame)
        return out

    def truth_points(self):
        return {q["id"]: np.array(q["pos"]) for q in self.truth["points"]}

    def compare_cameras(self, label):
        from rexjaw.core.geometry import xform

        p = self.s.project
        tp = self.truth_points()
        sp = self.static_points()
        common = [pid for pid in sp if self.feat[pid] in tp]
        nodal = self.setup["mode"] == "nodal"
        out = {"points_compared": len(common)}
        if not nodal and len(common) < 4:
            out["ok"] = False
            return out
        if not nodal:
            A = np.array([sp[i] for i in common])
            B = np.array([tp[self.feat[i]] for i in common])
            keep = np.ones(len(A), bool)
            for _ in range(3):   # robust: refit without points far off (bad tracks)
                s_, R_, t_ = umeyama(A[keep], B[keep])
                perr = np.linalg.norm((s_ * (R_ @ A.T)).T + t_ - B, axis=1)
                keep = perr <= max(3 * np.median(perr), 1e-9)
            out["points_outliers"] = int((~keep).sum())
            out["similarity_scale"] = round(s_, 5)
            out["points_cm"] = stats(perr)
        for cname, cam in self.cams.items():
            cam = p.find(cam.id)
            tc = self.tcam(cname)
            lens = xform.lens_of(p, cam)
            pos, ang, foc, fr_ = [], [], [], []
            Rs, Rt = [], []
            for fs, d in tc["frames"].items():
                f = int(fs)
                M = _cam2world(cam, f)
                Rs.append(M[:3, :3])
                Rt.append(np.array(d["R_cam2world"]))
                foc.append(xform.focal_mm(cam, lens, f) - d["focal_mm"])
                fr_.append(f)
                if not nodal:
                    C = s_ * R_ @ M[:3, 3] + t_
                    pos.append(np.linalg.norm(C - np.array(d["t"])))
                    ang.append(rot_angle_deg((R_ @ M[:3, :3]).T @ np.array(d["R_cam2world"])))
            if nodal:   # rotation-only alignment
                Hm = sum(rt @ rs.T for rs, rt in zip(Rs, Rt))
                U, _, Vt = np.linalg.svd(Hm)
                Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
                ang = [rot_angle_deg((Ra @ rs).T @ rt) for rs, rt in zip(Rs, Rt)]
            truth_f = np.array([d["focal_mm"] for d in tc["frames"].values()])
            out[cname] = {"position_cm": stats(pos) if pos else None, "rotation_deg": stats(ang),
                          "focal_abs_err_mm": stats(np.abs(foc)),
                          "focal_rel_err_pct": stats(100 * np.abs(foc) / truth_f),
                          "rs_readout": getattr(cam, "rs_readout", None),
                          "truth_rs_readout": tc["rolling_shutter"]["readout_frames"]}
            if not nodal:
                travel = np.ptp(np.array([d["t"] for d in tc["frames"].values()]), axis=0)
                out[cname]["truth_travel_cm"] = [round(float(x), 1) for x in travel]
        if self.setup.get("object"):
            out["object"] = self.compare_object(R_ if not nodal else np.eye(3))
        if self.setup.get("lens_model"):
            out["lens_map"] = self.compare_lens()
        return out

    def compare_object(self, R_align):
        from rexjaw.core.geometry import xform

        p = self.s.project
        g = next((g for g in p.groups if g.kind == "object"), None)
        if g is None:
            return {"ok": False, "note": "no object group"}
        to = self.truth["objects"][self.setup["object"]]["frames"]
        cam = self.cams["main"]
        frames = list(range(cam.first_frame, cam.last_frame + 1))
        f0 = frames[0]
        G0 = xform.group_to_world(p, g, f0)[:3, :3]
        G0 = G0 / np.cbrt(np.linalg.det(G0))
        T0 = np.array(to[str(f0)]["R_obj2world"])
        errs = []
        for f in frames:
            G = xform.group_to_world(p, g, f)[:3, :3]
            G = G / np.cbrt(np.linalg.det(G))
            rel_s = R_align @ (G @ G0.T) @ R_align.T
            rel_t = np.array(to[str(f)]["R_obj2world"]) @ T0.T
            errs.append(rot_angle_deg(rel_s.T @ rel_t))
        total = rot_angle_deg(np.array(to[str(frames[-1])]["R_obj2world"]) @ T0.T)
        solved_pts = sum(pt.solved for pt in g.points)
        return {"relative_rotation_err_deg": stats(errs), "truth_total_rotation_deg": round(total, 2),
                "solved_points": f"{solved_pts}/{len(g.points)}"}

    def compare_lens(self):
        from rexjaw.core import lens as L
        from rexjaw.core.geometry import xform

        p = self.s.project
        cam = p.find(self.cams["main"].id)
        lens = xform.lens_of(p, cam)
        tc = self.tcam("main")
        W, Hh = tc["width"], tc["height"]
        tl = S.Lens(tc["lens"]["k1"], tc["lens"]["k2"])
        gx, gy = np.meshgrid(np.linspace(0.5, W - 0.5, 33), np.linspace(0.5, Hh - 0.5, 19))
        ideal = np.stack([gx.ravel(), gy.ravel()], -1)
        truth_plate = S.distort_px(ideal, W, Hh, tl)
        f = cam.first_frame
        app_plate = L.distort(cam, lens, f, ideal, W, Hh)
        # the solve's ideal space differs from the truth's only by focal (pixel scale about the centre)
        d = np.linalg.norm(app_plate - truth_plate, axis=1)
        none_plate = ideal
        return {"model": lens.model, "params": {k: round(v, 6) for k, v in lens.distortion.items()},
                "map_err_px": stats(d), "uncorrected_err_px": stats(np.linalg.norm(none_plate - truth_plate, axis=1))}

    # --------------------------------------------------------------- orient
    def orient(self):
        from rexjaw.core.geometry import xform

        if self.setup["mode"] == "nodal":
            return {"skipped": "nodal: no parallax, no 3D structure to orient"}
        p = self.s.project
        tp = self.truth_points()
        sp = self.static_points()
        ground = [pid for pid in sp if tp.get(self.feat[pid]) is not None and abs(tp[self.feat[pid]][1]) < 1e-6
                  and self.feat[pid].startswith("ground:")]
        if len(ground) < 3:
            return {"ok": False, "note": f"only {len(ground)} solved ground points"}
        self.win.set_active_camera(self.cams["main"].id)
        # an artist picks well-solved ground points (solve error under 1 px)
        ground = [i for i in ground if p.find(i).error_px < 1.0] or ground
        o = self.win.view3d_orient
        ctx = o.ctx
        # ground plane from all ground points
        self.win.browser.select(ground)
        self.H.settle()
        o.ground()
        self.H.settle()
        # origin on the ground point nearest the scene centre, X axis towards the farthest one
        P = {i: tp[self.feat[i]] for i in ground}
        a = min(ground, key=lambda i: np.linalg.norm(P[i]))
        b = max(ground, key=lambda i: np.linalg.norm(P[i] - P[a]))
        self.win.browser.select([a])
        self.H.settle()
        o.set_origin()
        self.win.browser.select([a, b])
        self.H.settle()
        order = ctx.selected_point_ids()
        o.set_axis("x")
        dist = float(np.linalg.norm(P[b] - P[a]))
        o.scale(distance=dist)
        self.H.settle()
        # invariants of the new frame: a at the origin, a->b along +X, |ab| = the truth distance,
        # ground points at y = 0; and the structure at true scale (rigid fit to truth, no scale)
        sp2 = self.static_points()
        pa2, pb2 = sp2[order[0]], sp2[order[1]]
        d = pb2 - pa2
        ids = [i for i in sp2 if self.feat[i] in tp]
        A = np.array([sp2[i] for i in ids])
        B = np.array([tp[self.feat[i]] for i in ids])
        keep = np.ones(len(A), bool)
        for _ in range(3):
            _s, R_, t_ = umeyama(A[keep], B[keep], scale=False)
            err = np.linalg.norm((R_ @ A.T).T + t_ - B, axis=1)
            keep = err <= max(3 * np.median(err), 1e-9)
        gy = [abs(sp2[i][1]) for i in ground]
        tilt = math.degrees(math.acos(min(1.0, abs(R_[1, 1]))))   # residual tilt of the up axis vs truth
        out_ = {"origin_point_cm": [round(float(x), 4) for x in pa2],
                "axis_point_offaxis_cm": round(float(np.hypot(d[1], d[2])), 4), "axis_dir_x_positive": bool(d[0] > 0),
                "axis_length_cm": round(float(np.linalg.norm(d)), 3), "truth_length_cm": round(dist, 3),
                "up_axis_tilt_vs_truth_deg": round(tilt, 4),
                "points_vs_truth_rigid_cm": stats(err), "rigid_fit_outliers": int((~keep).sum())}
        undo_depth = self.s.undo_stack.depth
        out_.update({"ground_points": len(ground), "ground_abs_y_cm": stats(gy), "undo_depth": undo_depth})
        return out_

    # --------------------------------------------------------------- lineup
    def lineup(self):
        from rexjaw.core import lens as L
        from rexjaw.core.geometry import xform
        from rexjaw.ui.view3d.context import get_context

        if self.setup["mode"] == "nodal":
            return {"skipped": "nodal: no 3D structure"}
        w = self.win
        w.set_active_camera(self.cams["main"].id)
        ctx = get_context(w)
        lu = ctx.lineup
        w.reg["view3d.add_cube"].trigger()
        self.H.settle(20)
        mesh = self.s.project.meshes[-1]
        md = ctx.mesh_data(mesh)
        V = np.asarray(md.vertices)
        rig, shot = self.rig("main")
        boxA = next(o for o in shot.scene.objects if o.name == "boxA")
        half = 70.0
        cam = self.s.project.find(self.cams["main"].id)
        tc = self.tcam("main")
        frames = [cam.first_frame + 3, (cam.first_frame + cam.last_frame) // 2, cam.last_frame - 3]
        corners = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

        def truth_px(sign, f):
            pose = boxA.pose(f)
            Xw = pose.R @ (half * np.array(sign, float)) + pose.C
            ideal, plate, z = rig.project(Xw[None], f + rig.frame_offset)
            return plate[0], z[0]

        lu.set_active(True)
        placed = 0
        for f in frames:
            w.playback.seek(f)
            self.H.settle(10)
            vis = []
            for sgn in corners:
                xy, z = truth_px(sgn, f)
                if z > 0 and 5 < xy[0] < tc["width"] - 5 and 5 < xy[1] < tc["height"] - 5:
                    vis.append((sgn, xy))
            # an artist clicks the 4 corners nearest the camera-facing side
            for sgn, xy in vis[:5]:
                k = int(np.argmin(np.linalg.norm(V - 50.0 * np.array(sgn, float), axis=1)))
                ctx.mesh_selection = [mesh.id]
                lu.start_pick(mesh, V[k], k)
                lu.place(np.asarray(xy) + self.rng.normal(0, 0.3, 2), auto_align=True)
                placed += 1
        ctx.mesh_selection = [mesh.id]
        lu.align(solve_scale=True)
        lu.set_active(False)
        self.H.settle(10)
        mesh = self.s.project.find(mesh.id)
        lens = xform.lens_of(self.s.project, cam)
        errs = []
        for f in range(cam.first_frame, cam.last_frame + 1):
            Mw = xform.mesh_to_world(self.s.project, mesh, f)
            view = xform.camera_view(self.s.project, cam, f)
            for sgn in corners:
                xy_t, z = truth_px(sgn, f)
                if z <= 0:
                    continue
                k = int(np.argmin(np.linalg.norm(V - 50.0 * np.array(sgn, float), axis=1)))
                Xw = xform.apply(Mw, V[k][None])
                px, front = view.project(Xw)          # distorted plate pixels
                if front[0]:
                    errs.append(float(np.linalg.norm(px[0] - xy_t)))
        sc = np.array(mesh.scale)
        return {"lineup_points": placed, "corner_reprojection_px": stats(errs),
                "mesh_scale": [round(float(x), 4) for x in sc], "expected_scale_x_solve_scale": 1.4}

    # --------------------------------------------------------------- export
    def export(self):
        from rexjaw.core.export import readback
        from rexjaw.ui.extensions.pipeline_export import ExportDialog

        out = {}
        exp = self.out / "export"
        targets = {"maya": "scene.ma", "nuke": "scene.nk", "blender": "scene.py", "fbx": "scene.fbx",
                   "3de": "scene.rjx.json", "tracks": "tracks/points.txt", "tracks3de": "tracks3de.txt",
                   "houdini": "houdini.py", "flame": "flame.txt"}
        for fmt, rel in targets.items():
            dlg = ExportDialog(self.win, fmt)
            dlg.path.setText(str(exp / rel))
            dlg.verify.setChecked(True)
            res = dlg.do_export()
            info = {"report": dlg.report.text()[:600]}
            if res is None:
                info["ok"] = False
                self.defect("pipeline", "major", f"export {fmt} failed: {dlg.report.text()[:200]}")
            else:
                info["files"] = [Path(f).name for f in res.files][:8]
                info["n_files"] = len(res.files)
                if fmt in ("maya", "nuke", "fbx", "blender"):
                    v = readback.verify(self.s.project, fmt, res.files[0], dlg.options())
                    info["verify"] = {k: (float(f"{x:.3g}") if isinstance(x, float) else x) for k, x in v.items()
                                      if not isinstance(x, (list, dict))}
                    if v["channel_error"] > (1e-3 if fmt == "fbx" else 1e-4) or v["projection_error_px"] > 0.5:
                        self.defect("pipeline", "major", f"{fmt} export does not re-read: {info['verify']}")
            dlg.close()
            dlg.deleteLater()
            out[fmt] = info
        out["independent"] = self.independent_checks(exp)
        return out

    def independent_checks(self, exp):
        """Re-read some exports with our own parsers (not the app's readback)."""
        from rexjaw.core.geometry import xform

        p = self.s.project
        cam = p.find(self.cams["main"].id)
        lens = xform.lens_of(p, cam)
        f = (cam.first_frame + cam.last_frame) // 2
        M = _cam2world(cam, f)
        out = {}
        # Maya: focal length and translate keys of the camera at frame f
        ma = (exp / "scene.ma").read_text(errors="replace")
        units_scale = 1.0
        mfl = re.findall(r'setAttr "\w*\.fl" ([-\d.e]+)', ma)
        out["maya_focal_attr"] = mfl[:2]
        curves = {}
        for m in re.finditer(r'createNode animCurveT[LAU] -n "([^"]+)";(.*?)(?=createNode|\Z)', ma, re.S):
            ks = re.search(r'setAttr -s \d+ "\.ktv\[0:\d+\]"\s+([^;]+);', m.group(2))
            if ks:
                vals = list(map(float, ks.group(1).split()))
                curves[m.group(1)] = dict(zip(map(int, vals[0::2]), vals[1::2]))
        tx = next((c for n, c in curves.items() if re.search(r"translateX|_tx$|tx", n) and f in c), None)
        if tx is not None:
            out["maya_tx_at_mid"] = tx[f]
            out["project_tx_at_mid"] = float(M[0, 3])
        else:
            out["maya_tx_at_mid"] = f"not found among {list(curves)[:8]}"
        # 2D tracks (bottom-left origin per the format description)
        t3 = [ln.strip() for ln in (exp / "tracks3de.txt").read_text().splitlines() if ln.strip()]
        n = int(t3[0])
        i, worst, cnt = 1, 0.0, 0
        names = {pt.name: pt for g in p.groups for pt in g.points}
        H_ = cam.height
        for _ in range(n):
            name, k = t3[i], int(t3[i + 2])
            i += 3
            pt = names.get(name)
            tr = pt.tracks.get(cam.id) if pt is not None else None
            for _j in range(k):
                fr, x, y = t3[i].split()
                fr, x, y = int(fr), float(x), float(y)
                i += 1
                if tr is not None:
                    idx = np.nonzero(np.asarray(tr.frames) == fr)[0]
                    if len(idx):
                        q = tr.xy[idx[0]]
                        worst = max(worst, abs(q[0] - x), abs((H_ - q[1]) - y))
                        cnt += 1
        out["tracks3de_points"] = n
        out["tracks3de_samples_checked"] = cnt
        out["tracks3de_max_diff_px_vs_bottom_left_origin"] = worst
        # 3DE JSON: focal of the main camera's lens
        js = json.loads((exp / "scene.rjx.json").read_text())
        out["3de_json_keys"] = sorted(js)[:12]
        out["lens_focal_project"] = xform.focal_mm(cam, lens, f)
        return out

    # --------------------------------------------------------------- render
    def render(self):
        from rexjaw.ui.extensions.pipeline_render import RenderDialog

        import OpenImageIO as oiio

        out = {}
        cam = self.s.project.find(self.cams["main"].id)
        f = (cam.first_frame + cam.last_frame) // 2
        rdir = self.out / "render"
        for kind, pat in (("ud", "ud/ud.####.exr"), ("stmap", "stmap")):
            dlg = RenderDialog(self.win, kind)
            dlg.camera.setCurrentIndex(max(0, dlg.camera.findData(cam.id)))
            dlg.output.setText(str(rdir / pat))
            dlg.first.setValue(f - 1)
            dlg.last.setValue(f + 1)
            dlg.start(wait=True)
            self.H.settle(20)
            info = {"status": dlg.status.text()[:300]}
            if dlg.error is not None or dlg.result is None:
                info["ok"] = False
                self.defect("pipeline", "major", f"render {kind} failed: {dlg.status.text()[:200]}")
            else:
                info["files"] = [Path(x).name for x in dlg.result.files][:6]
                info["box"] = list(dlg.result.box) if dlg.result.box is not None else None
            dlg.close()
            dlg.deleteLater()
            out[kind] = info
        # UD plate vs a truth undistortion of the same plate frame (independent resampling)
        if out["ud"].get("files"):
            udp = rdir / "ud" / f"ud.{f:04d}.exr"
            inp = oiio.ImageInput.open(str(udp))
            spec = inp.spec()
            ud = inp.read_image(format=oiio.FLOAT)[..., :3]
            inp.close()
            box = [int(float(x)) for x in str(spec.getattribute("rexjaw/overscan_box") or "").split()] or None
            tc = self.tcam("main")
            plate = _read(self.shot_dir / tc["files"]["exr"].replace("####", f"{f:04d}"))
            out["ud"]["size"] = [spec.width, spec.height]
            out["ud"]["box_attr"] = box
            if box:
                x0, y0 = box[0], box[1]
                yy, xx = np.mgrid[0:spec.height, 0:spec.width]
                ideal = np.stack([xx.ravel() + x0 + 0.5, yy.ravel() + y0 + 0.5], -1)
                # map through the SOLVED focal scale vs truth: the UD plate is in the solve's ideal space,
                # which equals the truth ideal space up to the focal ratio about the centre
                src = S.distort_px(ideal, tc["width"], tc["height"], S.Lens(tc["lens"]["k1"], tc["lens"]["k2"]))
                ref = _bilinear(plate, src).reshape(spec.height, spec.width, 3)
                inside = ((src[:, 0] > 2) & (src[:, 0] < tc["width"] - 2) & (src[:, 1] > 2)
                          & (src[:, 1] < tc["height"] - 2)).reshape(spec.height, spec.width)
                diff = np.abs(ud - ref).mean(-1)[inside]
                out["ud"]["mean_abs_diff_vs_truth_undistort"] = round(float(diff.mean()), 5)
                out["ud"]["p99_abs_diff"] = round(float(np.percentile(diff, 99)), 5)
                out["ud"]["plate_mean"] = round(float(plate.mean()), 4)
        return out

    # ------------------------------------------------------------------ cli
    def cli(self):
        proj = self.out / "shot.rjt"
        self.s.save(proj)
        cdir = self.out / "cli"
        cdir.mkdir(exist_ok=True)
        cam = self.s.project.cameras[0]
        f = (cam.first_frame + cam.last_frame) // 2
        st = self.setup
        script = cdir / "count.py"
        script.write_text("n = sum(len(g.points) for g in session.project.groups)\nprint('QA_POINTS', n)\n")
        cmds = {
            "formats": ["formats"],
            "info": ["info", str(proj), "--json"],
            "solve": ["solve", str(proj), "--out", str(cdir / "resolved.rjt"), "--mode", st["mode"],
                      *(["--solve-focal"] if st.get("focal") else []), "-q"],
            "export_maya_verify": ["export", str(proj), "--format", "maya", "--out", str(cdir / "cli.ma"), "--verify"],
            "export_nuke_verify": ["export", str(proj), "--format", "nuke", "--out", str(cdir / "cli.nk"), "--verify"],
            "export_fbx_verify": ["export", str(proj), "--format", "fbx", "--out", str(cdir / "cli.fbx"), "--verify"],
            "export_blender_verify": ["export", str(proj), "--format", "blender", "--out", str(cdir / "cli.py"),
                                      "--verify"],
            "render_ud": ["render-ud", str(proj), "--out", str(cdir / "ud" / "ud.####.exr"), "--frames", f"{f}-{f}",
                          "-q"],
            "render_overlay": ["render", "overlay", str(proj), "--out", str(cdir / "ov" / "ov.####.jpg"),
                               "--frames", f"{f}-{f}", "-q"],
            "stmap": ["stmap", str(proj), "--out", str(cdir / "stmap"), "--frames", f"{f}-{f}", "-q"],
            "run": ["run", str(script), str(proj)],
            "bad_args": ["export", str(proj), "--format", "nope", "--out", str(cdir / "x")],
            "missing_project": ["info", str(cdir / "missing.rjt")],
        }
        expect = {"bad_args": 2, "missing_project": 4}
        out = {}
        for k, args in cmds.items():
            t0 = time.perf_counter()
            r = subprocess.run([PY, "-m", "rexjaw.cli", *args], cwd=str(ROOT), capture_output=True, text=True,
                               timeout=1800)
            want = expect.get(k, 0)
            out[k] = {"exit": r.returncode, "expected": want, "seconds": round(time.perf_counter() - t0, 1),
                      "tail": (r.stdout + r.stderr).strip().splitlines()[-3:]}
            if r.returncode != want:
                self.defect("pipeline", "major", f"CLI {k}: exit {r.returncode} (expected {want}): "
                            f"{(r.stdout + r.stderr).strip()[-300:]}")
        # the CLI and the dialog must write identical files (same project, same options)
        from rexjaw.ui.extensions.pipeline_export import ExportDialog

        dlg = ExportDialog(self.win, "maya")
        dlg.path.setText(str(cdir / "cli.ma").replace("cli.ma", "dialog_copy/cli.ma"))
        dlg.do_export()
        dlg.close()
        a, b = cdir / "dialog_copy" / "cli.ma", cdir / "cli.ma"
        if a.exists() and b.exists():
            norm = lambda t: [ln for ln in t.splitlines() if not ln.startswith(("//Name:", "// End of"))]
            same = norm(a.read_text()) == norm(b.read_text())
            out["maya_dialog_equals_cli"] = same
            if not same:
                diff = [x for x, y in zip(norm(a.read_text()), norm(b.read_text())) if x != y][:3]
                self.defect("pipeline", "minor", f"Maya export from the dialog and from the CLI differ: {diff}")
        if (cdir / "resolved.rjt").exists():
            from rexjaw.api import Session

            s2 = Session()
            s2.open(cdir / "resolved.rjt")
            out["cli_resolve_cameras_solved"] = [c.name for c in s2.project.cameras if "tx" in c.curves]
        return out

    def close(self):
        try:
            self.s.undo_stack.set_clean()
            self.win.close()
        except RuntimeError:
            pass
        self.dialogs.uninstall()
        self.trap.uninstall()
        self.H.settle(20)


def _cam2world(cam, f):
    from rexjaw.core.solve import transforms as T

    return np.asarray(T.camera_to_world(cam, f), float)


def _read(path):
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    img = inp.read_image(format=oiio.FLOAT)[..., :3]
    inp.close()
    return img


def _bilinear(img, xy):
    """Sample img at plate pixel coords (centre of the first pixel = 0.5)."""
    h, w = img.shape[:2]
    x = np.clip(xy[:, 0] - 0.5, 0, w - 1.001)
    y = np.clip(xy[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def run_shot(shot_dir: Path, out_root: Path, n_points: int, skip=(), variant: str = "") -> dict:
    e = E2E(shot_dir, out_root / (variant or shot_dir.name), n_points)
    print(f"== {e.name}: {e.truth['description']}", flush=True)
    t0 = time.perf_counter()
    try:
        for name, fn in (("load", e.load), ("track", e.place_and_track), ("solve", e.solve),
                         ("compare", lambda: e.compare_cameras("solve")), ("orient", e.orient),
                         ("lineup", e.lineup), ("export", e.export), ("render", e.render), ("cli", e.cli)):
            if name in skip:
                continue
            r = e.step(name, fn)
            if name in ("load", "track", "solve") and not r.get("ok", True):
                break
    finally:
        e.res["seconds"] = round(time.perf_counter() - t0, 1)
        (e.out / "result.json").write_text(json.dumps(e.res, indent=1, default=str), encoding="utf-8")
        e.close()
    return e.res


def main(argv=None) -> int:
    from tools.synth.shots import SHOTS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=SHOTS)
    ap.add_argument("--shots", default=str(ROOT / "build" / "qa" / "shots"))
    ap.add_argument("--out", default=str(ROOT / "build" / "qa" / "e2e"))
    ap.add_argument("--points", type=int, default=36)
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args(argv)
    summary = {}
    for n in a.names:
        summary[n] = run_shot(Path(a.shots) / n.split("+")[0], Path(a.out), a.points, set(a.skip), n)
    Path(a.out, "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    bad = sum(len(r["defects"]) + len(r["errors"]) for r in summary.values())
    print(f"done: {len(summary)} shots, {bad} defects/errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
