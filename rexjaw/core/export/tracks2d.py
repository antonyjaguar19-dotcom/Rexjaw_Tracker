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


_TDE_PALETTE = (
    "#ff3333", "#33ff33", "#3399ff", "#ffcc33", "#000000", "#ffffff",
    "#888888", "#cc33ff", "#33ffff", "#ff33cc", "#ff7f00",
)


def _point_color_index(point) -> int:
    col = str(getattr(point, "color", "") or "").lower()
    if col in _TDE_PALETTE:
        return _TDE_PALETTE.index(col)
    return 0


def write_tracks3de(snap: Snapshot, path: Path) -> ExportResult:
    _cam, pts = _rows(snap)
    lines = [str(len(pts))]
    for p, rows in pts:
        lines += [p.name or p.id, str(_point_color_index(p)), str(len(rows))]
        lines += [f"{fr} {num(x)} {num(y)}" for fr, x, y, _k in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [f"{len(pts)} point(s)"])


def read_tracks3de_full(path: str | Path) -> list[tuple[str, int, list[tuple[int, float, float]]]]:
    """Read 3DE 2D track ASCII blocks keeping exact point names, colour indices and (-1 -1) gaps."""
    tok = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not tok:
        return []
    n, i, out = int(tok[0]), 1, []
    for _ in range(n):
        name, col, count = tok[i].strip(), int(tok[i + 1]), int(tok[i + 2])
        i += 3
        rows = []
        for line in tok[i:i + count]:
            f, x, y = line.split()
            rows.append((int(f), float(x), float(y)))
        out.append((name, col, rows))
        i += count
    return out


def read_tracks3de(path: str | Path) -> dict[str, list[tuple[int, float, float]]]:
    return {name: rows for name, _col, rows in read_tracks3de_full(path)}


register_format(ExportFormat(
    "tracks", "2D Tracks, one text file per point", ".txt", "", write_tracks,
    "Plain text frame/x/y per point, bottom-left pixel origin."))


def tracks3de_commands(project, cam, path, group_id: str = "", frame_shift: int = 0,
                       create_new: bool = False):
    """Commands reading a "tracks3de" file into the camera: points matched by
    name in the point group (default: the camera group) get the track unless
    `create_new=True`; frames are shot frames minus `frame_shift` scaled by
    `cam.frame_offset` / `sync_rate`; y is flipped back to top-left origin;
    (-1, -1) entries become invalid gap frames and segment endpoints are keyed."""
    from rexjaw.core.commands import AddNode, SetAttr, SetTrack
    from rexjaw.core.scene import Point, Track2D

    g = project.try_find(group_id) if group_id else next((x for x in project.groups if x.kind == "camera"), None)
    if g is None:
        raise ValueError("no point group to import into")
    by_name = {q.name: q for q in g.points}
    cmds = []
    rate = float(cam.sync_rate or 1.0)
    for raw_name, col_idx, rows in read_tracks3de_full(path):
        name = raw_name.strip() or "Point"
        if not rows:
            continue
        parsed = []
        for f, x, y in rows:
            fr_i = int(round((f - frame_shift - cam.frame_offset) / rate))
            is_gap = abs(x + 1.0) < 1e-6 and abs(y + 1.0) < 1e-6
            parsed.append((fr_i, (0.0, 0.0) if is_gap else (x, cam.height - y), not is_gap))
        parsed.sort(key=lambda item: item[0])
        frames = [it[0] for it in parsed]
        xys = [it[1] for it in parsed]
        valids = [it[2] for it in parsed]
        n = len(frames)
        keyed = [
            bool(valids[k] and (k == 0 or not valids[k - 1] or k == n - 1 or not valids[k + 1]))
            for k in range(n)
        ]
        t = Track2D(frames, xys, valids, keyed)
        color = _TDE_PALETTE[col_idx] if 0 <= col_idx < len(_TDE_PALETTE) else "#ff3333"
        pt = None if create_new else by_name.get(name)
        if pt is None:
            pt_name = project.unique_name("point", name) if name in by_name else name
            pt = Point(name=pt_name, color=color)
            by_name[pt.name] = pt
            cmds.append(AddNode(pt, g.id))
        elif 0 <= col_idx < len(_TDE_PALETTE) and pt.color != color:
            cmds.append(SetAttr(pt.id, "color", color))
        cmds.append(SetTrack(pt.id, cam.id, t, "Import 2D track"))
    return cmds, sum(1 for c in cmds if isinstance(c, SetTrack))


register_format(ExportFormat(
    "tracks_ae", "2D Tracks, After Effects keyframe data", ".txt", "", write_tracks_ae,
    "One Position keyframe file per point, pixels top-left, comp frames from 0."))
register_format(ExportFormat(
    "tracks3de", "2D Tracks, matchmove text layout", ".txt", "", write_tracks3de,
    "All points in one file: count, then name / colour / frame count / frame x y."))


# ------------------------------------------------------- Nuke Tracker4

_TRACKER4_COLUMNS = (
    (5, 1, 20, "enable", "e"), (3, 1, 75, "name", "name"), (2, 1, 58, "track_x", "track_x"),
    (2, 1, 58, "track_y", "track_y"), (2, 1, 63, "offset_x", "offset_x"), (2, 1, 63, "offset_y", "offset_y"),
    (4, 1, 27, "T", "T"), (4, 1, 27, "R", "R"), (4, 1, 27, "S", "S"), (2, 0, 45, "error", "error"),
    (1, 1, 0, "error_min", "error_min"), (1, 1, 0, "error_max", "error_max"),
    (1, 1, 0, "pattern_x", "pattern_x"), (1, 1, 0, "pattern_y", "pattern_y"),
    (1, 1, 0, "pattern_r", "pattern_r"), (1, 1, 0, "pattern_t", "pattern_t"),
    (1, 1, 0, "search_x", "search_x"), (1, 1, 0, "search_y", "search_y"),
    (1, 1, 0, "search_r", "search_r"), (1, 1, 0, "search_t", "search_t"),
    (2, 1, 0, "key_track", "key_track"), (2, 1, 0, "key_search_x", "key_search_x"),
    (2, 1, 0, "key_search_y", "key_search_y"), (2, 1, 0, "key_search_r", "key_search_r"),
    (2, 1, 0, "key_search_t", "key_search_t"), (2, 1, 0, "key_track_x", "key_track_x"),
    (2, 1, 0, "key_track_y", "key_track_y"), (2, 1, 0, "key_track_r", "key_track_r"),
    (2, 1, 0, "key_track_t", "key_track_t"), (2, 1, 0, "key_centre_offset_x", "key_centre_offset_x"),
    (2, 1, 0, "key_centre_offset_y", "key_centre_offset_y"))


def _nk_curve(rows, k: int) -> str:
    return "{curve " + " ".join(f"x{fr} {num(r[k])}" for fr, *r in rows) + "}"


def write_tracks_nuke(snap: Snapshot, path: Path) -> ExportResult:
    """Every tracked point of the camera as one track of a Nuke Tracker4 node
    (pixels bottom-left, as Nuke). The table layout was checked by reading the
    file back in Nuke 15."""
    cam, pts = _rows(snap)
    if not pts:
        return ExportResult([], ["no tracked points to export"])
    cols = "\n".join("{ %d %d %d %s %s 1 } " % c for c in _TRACKER4_COLUMNS)
    rows = []
    for p, r in pts:
        name = (p.name or p.id).replace('"', "'")
        xy = [(fr, x, y) for fr, x, y, _k in r]
        rows.append("{ {curve K x1 1} \"%s\" %s %s {curve K x1 0} {curve K x1 0} 1 0 0 {curve x1 0} 1 0 "
                    "-32 -32 32 32 -22 -22 22 22 %s }" % (name, _nk_curve(xy, 0), _nk_curve(xy, 1),
                                                          " ".join(["{}"] * 11)))
    first, last = int(snap.out_frames[0]), int(snap.out_frames[-1])
    text = ["#! nuke", "version 12.2 v5", "Root {", " inputs 0", f" first_frame {first}", f" last_frame {last}",
            f" format \"{cam.width} {cam.height} 0 0 {cam.width} {cam.height} {num(cam.pixel_aspect)} rexjaw_plate\"",
            "}", "Tracker4 {", " inputs 0",
            " tracks { { 1 31 %d } \n{ %s\n} \n{ \n%s\n} \n}" % (len(rows), cols, "\n".join(rows)),
            f" name {re.sub(r'[^A-Za-z0-9_]', '_', cam.name) or 'Camera'}_tracks", "}"]
    path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [f"{len(rows)} track(s) in one Tracker4 node"])


register_format(ExportFormat(
    "tracks_nuke", "2D Tracks, Nuke Tracker4 node", ".nk", "", write_tracks_nuke,
    "All tracked points as the tracks of one Tracker4 node (bottom-left pixels)."))
