"""QA synthetic shots (tools/synth, QA's generator) turned into solver projects.

The ground truth (cameras, focal, tracks, 3D points, object motion) comes from
QA's ``truth.json``; the shots are generated once (truth only, no images) into
``build/qa/truth`` and reused. Points are picked the way ``tools/qa_e2e.py``
picks them (long tracks spread over the frame), the artist's start focal is
20 % low, and the tracks are the truth plus 0.3 px noise (the QA tracker
measured a 0.26-0.34 px median error).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRUTH_DIR = ROOT / "build" / "qa" / "truth"


def truth(name: str) -> dict:
    path = TRUTH_DIR / name / "truth.json"
    if not path.exists():
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.synth.synth import generate

        generate(name, TRUTH_DIR, render=False, log=lambda *a, **k: None)
    return json.loads(path.read_text(encoding="utf-8"))


def pick(tc: dict, n: int, obj: str | None = None, n_obj: int = 12, spacing: float = 28.0):
    """QA's pick_features: long tracks seen at the middle frame, greedy spread."""
    f0, f1 = tc["first_frame"], tc["last_frame"]
    seed = (f0 + f1) // 2
    cands = []
    for fid, tr in tc["tracks"].items():
        fr = tr["frames"]
        if seed not in fr or len(fr) < 0.6 * (f1 - f0 + 1):
            continue
        cands.append((fid, np.array(tr["xy"])[fr.index(seed)], len(fr), bool(obj) and fid.startswith(obj + ":")))
    groups = [[c for c in cands if c[3]], [c for c in cands if not c[3]]] if obj else [cands]
    out = []
    for gi, grp in enumerate(groups):
        want = n_obj if obj and gi == 0 else n
        grp.sort(key=lambda c: -c[2])
        chosen = []
        for c in grp:
            if len(chosen) >= want:
                break
            if all(np.linalg.norm(c[1] - d[1]) > spacing for d in chosen):
                chosen.append(c)
        out += chosen
    return [c[0] for c in out]


def project(name: str, n_points: int = 36, focal_factor=0.8, obj: str | None = None, n_obj: int = 12,
            noise: float = 0.3, seed: int = 7, witness_extra: int = 6):
    """(session, truth, {feature id: point id}) for a QA shot.

    ``focal_factor`` scales each camera's true first-frame focal for its lens
    start value (a float, or one value per camera)."""
    from rexjaw.api import Session
    from rexjaw.core.scene import Track2D

    t = truth(name)
    rng = np.random.default_rng(seed)
    s = Session()
    s.project.units = "cm"
    plate, cams = {}, []
    cam_items = list(t["cameras"].items())
    facs = focal_factor if isinstance(focal_factor, (list, tuple)) else [focal_factor] * len(cam_items)
    for (cname, tc), fac in zip(cam_items, facs):
        f_true = tc["frames"][str(tc["first_frame"])]["focal_mm"]
        lens = s.add_lens(name=f"{cname} lens", focal_mm=round(f_true * fac, 1))
        cam = s.add_camera(cname, lens_id=lens.id, first_frame=tc["first_frame"], last_frame=tc["last_frame"],
                           frame_offset=int(tc["frame_offset"]), filmback=tuple(tc["filmback_mm"]),
                           rotation_order="ZXY", rolling_shutter=bool(tc["rolling_shutter"]["enabled"]))
        plate[cam.id] = [tc["width"], tc["height"]]
        cams.append((cname, tc, cam))
    s.project.extra["plate_size"] = plate
    cgrp = s.add_group("camera", name="Camera Group", camera_id=cams[0][2].id)
    ogrp = s.add_group("object", name="Object", camera_id=cams[0][2].id) if obj else None
    fid_pt: dict[str, str] = {}
    for ci, (cname, tc, cam) in enumerate(cams):
        feats = pick(tc, n_points, obj, n_obj)
        if ci > 0:   # witness: the main camera's points where visible, plus a few of its own
            feats = [f for f in feats if f in fid_pt] + [f for f in feats if f not in fid_pt][:witness_extra]
        for fid in feats:
            if fid not in fid_pt:
                grp = ogrp if obj and fid.startswith(obj + ":") else cgrp
                fid_pt[fid] = s.add_point(grp.id, name=fid).id
            tr = tc["tracks"][fid]
            xy = np.array(tr["xy"]) + rng.normal(0, noise, (len(tr["frames"]), 2))
            s.set_track(fid_pt[fid], cam.id, Track2D(list(tr["frames"]), xy, np.ones(len(xy), bool)))
    s.undo_stack.clear()
    return s, t, fid_pt


def apply(session, result):
    session.batch("Solve", result.commands())


def camera_curves(project, cam_name: str):
    cam = next(c for c in project.cameras if c.name == cam_name)
    return cam


def kabsch_sim(A, B):
    """Similarity (s, R, t) with B ~ s R A + t."""
    mA, mB = A.mean(0), B.mean(0)
    a, b = A - mA, B - mB
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a * a).sum())
    return s, R, mB - s * R @ mA


def rot_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
