"""Data files of the scoreboard page: RexJaw working build, RexJaw experimental build, 3DE4."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OLD = Path(sys.argv[1])          # the data files of the board of 17 December 2026
code = {"label": "board_data.py", "value": Path(__file__).read_text(encoding="utf-8"), "type": "code", "lang": "python"}
NAMES = {"s1_easy": "Easy dolly", "s2_motion_blur": "Motion blur", "s3_rolling_shutter": "Rolling shutter",
         "s4_anim_distortion": "Focus pull", "s5_anim_focal": "Zoom", "s6_anim_focal_distortion": "Zoom, lens changes"}


def row(folder, shot, build, tracks):
    r = json.loads((OUT / folder / f"{shot}.json").read_text())["score"]
    c = r["camera"]
    return {"shot": NAMES[shot], "tool": "RexJaw", "build": build, "tracks": tracks,
            "cam_cm": round(c["position_cm"]["median"], 3), "rot_deg": round(c["rotation_deg"]["median"], 3),
            "focal_mm": round(r["focal"]["abs_err_mm"]["median"], 3),
            "points_cm": round(r["points_3d_cm"]["median"], 3), "reproj_px": round(r["tool_reported_error_px"], 3),
            "tracks_off": r["tracking"]["points_off_feature"], "tracks_n": r["tracking"]["points"], "fair": True}


def save(name, rows, what):
    (OUT / "board" / f"{name}.json").write_text(
        json.dumps({"rows": rows, "meta": [code, {"label": "Input", "value": what}]}, indent=1, ensure_ascii=False),
        encoding="utf-8")


old = json.loads((OLD / "accuracy.json").read_text())["rows"]
acc = []
for shot, name in NAMES.items():
    for r in old:
        if r["shot"] == name and not (shot == "s3_rolling_shutter" and r["tool"] == "RexJaw" and r["tracks"] == "own"):
            acc.append({**r, "build": "3DE4 R8" if r["tool"] == "3DE4" else "working"})
    if shot == "s3_rolling_shutter":     # run again with the shot's true readout time
        acc.append(row("working_plate_classic", shot, "working", "own"))
    acc.append(row("exp_perfect_final", shot, "new", "given"))
    acc.append(row("exp_plate_new", shot, "new", "own"))
save("accuracy", acc, "Six Blender shots with known cameras. 3DE4 R8 run 10 Dec 2026; RexJaw working build 17 Dec; "
                      "RexJaw experimental build 17 Dec (own tracks) and 18 Dec 2026 (perfect tracks)")

txt = (OUT / "board" / "realshot.txt").read_text(encoding="utf-8", errors="replace")
weak = set(re.findall(r"^WEAK (\S+) ", txt, re.M))
pts = [{"point": m[1], "parallax_deg": float(m[4]), "before": "dropped" if m[1] in weak else "solved", "tde": "solved",
        "rexjaw": "surveyed" if m[2] == "exact" else "dropped" if m[3] != "True" else "weak" if m[1] in weak else "solved"}
       for m in re.finditer(r"PAR (\S+) (\w+) solved by RexJaw (\w+) max parallax deg ([\d.]+)", txt)]
dropped = {r["point"] for r in json.loads((OLD / "points.json").read_text())["rows"] if r["rexjaw"] == "dropped"}
assert dropped == weak, (dropped, weak)
save("points", pts, "3DE export of one real 76-frame shot, solved again in the RexJaw experimental build from the same tracks")
dev = {m[1]: float(m[2]) for m in re.finditer(r"^(3DE|RexJaw) all points: n \d+ mean ([\d.]+)", txt, re.M)}
cam = float(re.search(r"camera rms vs 3DE cm ([\d.]+)", txt)[1])
save("real", [{"tool": "RexJaw", "deviation_px": dev["RexJaw"], "points_used": len(pts), "camera_cm_from_3de": cam},
              {"tool": "3DE4", "deviation_px": dev["3DE"], "points_used": len(pts), "camera_cm_from_3de": 0}],
     "Same shot. Lens values refitted from 3DE's own undistorted points because the export had none")

NEW = {
    "Solver, clean tracks": (9, "RexJaw", "Closer to the true camera on all four fair shots. 3DE ran from a script without its own adjustment window, so it may do better by hand."),
    "2D tracking, hard plates": (7, "3DE4", "Tracks off on motion blur: 113 down to 0 of 144. On whip pans: 123 down to 4. Only computer-made shots were measured, and 3DE's tracker has no number here; its score is judgement."),
    "Rolling shutter": (9, "RexJaw", "The Point Finetuning fault is fixed: 19.9 cm off is now 0.24 cm, against 1.0 cm for 3DE. One shot."),
    "Real shot": (8, "3DE4", "All 33 points now solve and the 14 distant ones are marked weak. 3DE still fits the tracks slightly tighter: 0.44 px against 0.46 px."),
    "Zoom without lens data": (7, "3DE4", "About 0.3 cm off from the plate alone on both zoom shots. Still loose with noisy tracks or few points. 3DE's zoom tool was not tested."),
    "Reliability": (3, "3DE4", "RexJaw is a beta. The new build has not been through one finished paid shot, and updating this board found one more bug in it, now fixed. 3DE has decades of film work behind it."),
}
scores = []
for r in json.loads((OLD / "scores.json").read_text(encoding="utf-8"))["rows"]:
    n, w, why = NEW.get(r["area"], (r["rexjaw"], r["winner"], r["why"]))
    scores.append({"area": r["area"], "before": r["rexjaw"], "rexjaw": n, "tde": r["tde"], "winner": w,
                   "winner_before": r["winner"], "basis": r["basis"], "why": why})
scores.sort(key=lambda r: {"RexJaw": 0, "Tie": 1, "3DE4": 2}[r["winner"]])
save("scores", scores, "Scores written by Claude on 18 Dec 2026 from the measurements on this page, the RexJaw QA notes "
                       "and general knowledge of 3DEqualizer")
for r in scores:
    print(r["area"], r["before"], r["rexjaw"], r["tde"], r["winner"])
for k in ("before", "rexjaw", "tde"):
    print(k, sum(r[k] for r in scores) / len(scores))
for r in acc:
    print(r["shot"], r["tool"], r["build"], r["tracks"], r["cam_cm"], r["tracks_off"])
print(dev, cam, len(pts), len(weak))
