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
register_format(ExportFormat(
    "tracks3de", "2D Tracks, matchmove text layout", ".txt", "", write_tracks3de,
    "All points in one file: count, then name / colour / frame count / frame x y."))
