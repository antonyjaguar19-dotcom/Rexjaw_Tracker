"""2D track exports for compositing trackers.

Format "tracks" - one plain text file per point, `<stem>_<point>.txt`:

    # RexJaw 2D track 1
    # point "Point 1"
    # camera "Camera 1"
    # plate 1920 1080
    # origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5
    # frame x y keyed
    1001 512.25 300.5 1
    1002 513.0 301.25 0

Bottom-left pixel origin is what Nuke's trackers and most compositors use.
Only valid frames are written; frames are shot frames plus the frame shift.

Format "tracks_ae" - After Effects keyframe data, one file per point
(`<stem>_<point>.txt`): paste it onto a layer's Position. Pixels with the
origin top-left (After Effects' own), frames counted from the first exported
frame (comp frame 0).

Format "tracks3de" - the common matchmove 2D interchange layout, one file for
all points (plain numbers, no comments):

    <number of points>
    <point name>
    <colour index, always 0>
    <number of frames>
    <frame> <x> <y>                (repeated; pixels, origin bottom-left)
    ...
"""
from __future__ import annotations

import re
from pathlib import Path

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import num
from rexjaw.core.export.scene_eval import Snapshot


def _rows(snap: Snapshot):
    """(point, camera, [(out_frame, x, y_up, keyed)]) for each tracked point of the first camera."""
    cam = snap.primary
    cid = cam.node.id
    shift = int(snap.out_frames[0] - snap.frames[0])
    first, last = int(snap.frames[0]), int(snap.frames[-1])
    out = []
    for g in snap.project.groups:
        for p in g.points:
            tr = p.tracks.get(cid)
            if tr is None:
                continue
            rows = []
            for f, xy, ok, key in zip(tr.frames, tr.xy, tr.valid, tr.keyed):
                shot = int(round(f * (cam.node.sync_rate or 1.0) + cam.node.frame_offset))
                if ok and first <= shot <= last:
                    rows.append((shot + shift, float(xy[0]), cam.height - float(xy[1]), bool(key)))
            if rows:
                out.append((p, rows))
    return cam, out


def write_tracks(snap: Snapshot, path: Path) -> ExportResult:
    cam, pts = _rows(snap)
    stem = path.with_suffix("") if path.suffix else path
    files = []
    used: set[str] = set()
    for p, rows in pts:
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.name or p.id)
        name, i = base, 1
        while name.lower() in used:
            i += 1
            name = f"{base}_{i}"
        used.add(name.lower())
        f = Path(f"{stem}_{name}.txt")
        lines = ["# RexJaw 2D track 1", f'# point "{p.name}"', f'# camera "{cam.name}"',
                 f"# plate {cam.width} {cam.height}",
                 "# origin bottom-left, pixels (x right, y up); first pixel centre at 0.5 0.5",
                 "# frame x y keyed"]
        lines += [f"{fr} {num(x)} {num(y)} {int(k)}" for fr, x, y, k in rows]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        files.append(str(f))
    return ExportResult(files, [f"{len(files)} track file(s)"] if files else ["no tracked points to export"])


def _per_point_path(stem: Path, name: str, used: set[str]) -> Path:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    out, i = base, 1
    while out.lower() in used:
        i += 1
        out = f"{base}_{i}"
    used.add(out.lower())
    return Path(f"{stem}_{out}.txt")


def write_tracks_ae(snap: Snapshot, path: Path) -> ExportResult:
    cam, pts = _rows(snap)
    stem = path.with_suffix("") if path.suffix else path
    first = int(snap.out_frames[0])
    files: list[str] = []
    used: set[str] = set()
    for p, rows in pts:
        f = _per_point_path(stem, p.name or p.id, used)
        lines = ["Adobe After Effects 8.0 Keyframe Data", "",
                 f"\tUnits Per Second\t{num(snap.fps)}", f"\tSource Width\t{cam.width}",
                 f"\tSource Height\t{cam.height}", f"\tSource Pixel Aspect Ratio\t{num(cam.pixel_aspect)}",
                 f"\tComp Pixel Aspect Ratio\t{num(cam.pixel_aspect)}", "",
                 "Transform\tPosition", "\tFrame\tX pixels\tY pixels\tZ pixels\t"]
        lines += [f"\t{fr - first}\t{num(x)}\t{num(cam.height - y)}\t0\t" for fr, x, y, _k in rows]
        lines += ["", "", "End of Keyframe Data"]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        files.append(str(f))
    return ExportResult(files, [f"{len(files)} keyframe file(s)"] if files else ["no tracked points to export"])


def read_tracks_ae(path: str | Path) -> list[tuple[int, float, float]]:
    """(comp frame, x, y top-left) rows of an After Effects Position keyframe file."""
    rows = []
    on = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [c for c in line.split("\t") if c != ""]
        if cells[:1] == ["Frame"]:
            on = True
            continue
        if on:
            if not cells or cells[0].startswith("End"):
                break
            rows.append((int(float(cells[0])), float(cells[1]), float(cells[2])))
    return rows


def write_tracks3de(snap: Snapshot, path: Path) -> ExportResult:
    _cam, pts = _rows(snap)
    lines = [str(len(pts))]
    for p, rows in pts:
        lines += [p.name or p.id, "0", str(len(rows))]
        lines += [f"{fr} {num(x)} {num(y)}" for fr, x, y, _k in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [f"{len(pts)} point(s)"])


def read_tracks3de(path: str | Path) -> dict[str, list[tuple[int, float, float]]]:
    tok = Path(path).read_text(encoding="utf-8").splitlines()
    n, i, out = int(tok[0]), 1, {}
    for _ in range(n):
        name, _col, count = tok[i], tok[i + 1], int(tok[i + 2])
        i += 3
        rows = []
        for line in tok[i:i + count]:
            f, x, y = line.split()
            rows.append((int(f), float(x), float(y)))
        out[name] = rows
        i += count
    return out


register_format(ExportFormat(
    "tracks", "2D Tracks, one text file per point", ".txt", "", write_tracks,
    "Plain text frame/x/y per point, bottom-left pixel origin."))
def tracks3de_commands(project, cam, path, group_id: str = "", frame_shift: int = 0):
    """Commands reading a "tracks3de" file into the camera: points matched by
    name in the point group (default: the camera group) get the track, others
    are created. Frames are shot frames minus frame_shift; y is flipped back to
    the top-left origin. (commands, number of points)."""
    from rexjaw.core.commands import AddNode, SetTrack
    from rexjaw.core.scene import Point, Track2D

    g = project.try_find(group_id) if group_id else next((x for x in project.groups if x.kind == "camera"), None)
    if g is None:
        raise ValueError("no point group to import into")
    by_name = {q.name: q for q in g.points}
    cmds = []
    rate = float(cam.sync_rate or 1.0)
    for name, rows in read_tracks3de(path).items():
        if not rows:
            continue
        fr = [int(round((f - frame_shift - cam.frame_offset) / rate)) for f, _x, _y in rows]
        xy = [(x, cam.height - y) for _f, x, y in rows]
        order = sorted(range(len(fr)), key=lambda i: fr[i])
        t = Track2D([fr[i] for i in order], [xy[i] for i in order], [True] * len(fr), [False] * len(fr))
        pt = by_name.get(name)
        if pt is None:
            pt = Point(name=name)
            by_name[name] = pt
            cmds.append(AddNode(pt, g.id))
        cmds.append(SetTrack(pt.id, cam.id, t, "Import 2D track"))
    return cmds, sum(1 for c in cmds if isinstance(c, SetTrack))


register_format(ExportFormat(
    "tracks_ae", "2D Tracks, After Effects keyframe data", ".txt", "", write_tracks_ae,
    "One Position keyframe file per point, pixels top-left, comp frames from 0."))
register_format(ExportFormat(
    "tracks3de", "2D Tracks, matchmove text layout", ".txt", "", write_tracks3de,
    "All points in one file: count, then name / colour / frame count / frame x y."))
