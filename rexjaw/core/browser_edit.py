"""Object Browser and Timeline edits (3DE's scripts in those windows' Edit
menus, written for RexJaw): duplicate cameras, lenses, point groups and points,
move points to another point group, rename points, split and shift 2D tracks.

Each function returns undoable commands; nothing here changes the project
itself. No Qt.
"""
from __future__ import annotations

import copy
import re

import numpy as np

from rexjaw.core.commands import AddNode, Command, RemoveNode, SetAttr, SetTrack
from rexjaw.core.scene import Camera, Lens, Point, PointGroup, Project, Track2D, new_id


def copy_name(project: Project, kind: str, name: str) -> str:
    """"name copy", "name copy 2", ... not taken by a node of that kind."""
    taken = {n.name for n in project.iter_nodes() if n.KIND == kind}
    base = f"{name} copy"
    if base not in taken:
        return base
    i = 2
    while f"{base} {i}" in taken:
        i += 1
    return f"{base} {i}"


def _clone_point(pt: Point, name: str) -> Point:
    q = copy.deepcopy(pt)
    q.id = new_id()
    q.name = name
    return q


def duplicate_camera(project: Project, cam_id: str) -> tuple[list[Command], Camera]:
    """A copy of the camera (attributes, curves, footage) with every point's 2D
    track in it copied to the new camera."""
    cam = project.find(cam_id)
    new = copy.deepcopy(cam)
    new.id = new_id()
    new.name = copy_name(project, "camera", cam.name)
    cmds: list[Command] = [AddNode(new)]
    for g in project.groups:
        for pt in g.points:
            t = pt.tracks.get(cam.id)
            if t is not None:
                cmds.append(SetTrack(pt.id, new.id, t.copy(), "Copy track"))
    return cmds, new


def duplicate_lens(project: Project, lens_id: str) -> tuple[list[Command], Lens]:
    lens = project.find(lens_id)
    new = copy.deepcopy(lens)
    new.id = new_id()
    new.name = copy_name(project, "lens", lens.name)
    return [AddNode(new)], new


def duplicate_group(project: Project, group_id: str) -> tuple[list[Command], PointGroup]:
    """A copy of the point group with copies of all its points (new ids)."""
    g = project.find(group_id)
    new = copy.deepcopy(g)
    new.id = new_id()
    new.name = copy_name(project, "group", g.name)
    for pt in new.points:
        pt.id = new_id()
    if g.kind == "camera":                    # only one camera group: the copy is an object group
        new.kind = "object"
        new.camera_id = new.camera_id or (project.cameras[0].id if project.cameras else "")
    return [AddNode(new)], new


def duplicate_points(project: Project, point_ids) -> tuple[list[Command], list[Point]]:
    """Copies of the points at the end of their own point groups."""
    cmds: list[Command] = []
    out: list[Point] = []
    names: set[str] = set()
    for pid in point_ids:
        pt = project.try_find(pid)
        if not isinstance(pt, Point):
            continue
        g = project.group_of(pt.id)
        name = copy_name(project, "point", pt.name)
        while name in names:
            name += " +"
        names.add(name)
        q = _clone_point(pt, name)
        cmds.append(AddNode(q, g.id))
        out.append(q)
    return cmds, out


def move_points(project: Project, point_ids, group_id: str) -> list[Command]:
    """Move points to another point group. Their calculated positions belonged
    to the old group's space, so they are calculated again later (not solved);
    survey and 2D tracks go with them."""
    target = project.find(group_id)
    cmds: list[Command] = []
    for pid in point_ids:
        pt = project.try_find(pid)
        if not isinstance(pt, Point):
            continue
        if project.group_of(pt.id).id == target.id:
            continue
        q = copy.deepcopy(pt)
        q.solved, q.pos, q.error_px, q.errors = False, (0.0, 0.0, 0.0), 0.0, {}
        cmds += [RemoveNode(pt.id), AddNode(q, target.id)]
    return cmds


def rename_points(project: Project, point_ids, base: str, start: int = 1, step: int = 1,
                  digits: int = 0) -> list[Command]:
    """Names base + number, in the order given ("p" -> "p1", "p2", ...;
    digits pads the number with zeros)."""
    cmds: list[Command] = []
    n = int(start)
    for pid in point_ids:
        pt = project.try_find(pid)
        if not isinstance(pt, Point):
            continue
        name = f"{base}{n:0{max(0, int(digits))}d}"
        if name != pt.name:
            cmds.append(SetAttr(pt.id, "name", name))
        n += int(step)
    return cmds


def _sub(t: Track2D, keep: np.ndarray) -> Track2D:
    return Track2D(t.frames[keep], t.xy[keep], t.valid[keep], t.keyed[keep])


def split_point(project: Project, point_id: str, camera_id: str, frame: int) -> tuple[list[Command], Point | None]:
    """3DE's Split Curves: the track from `frame` on goes to a new point (a copy
    without that part's earlier frames); the original keeps the frames before."""
    pt = project.find(point_id)
    t = pt.tracks.get(camera_id)
    if t is None or not len(t.frames):
        return [], None
    before = t.frames < int(frame)
    if before.all() or not before.any():
        return [], None
    g = project.group_of(pt.id)
    q = _clone_point(pt, copy_name(project, "point", pt.name))
    q.tracks = {camera_id: _sub(t, ~before)}
    q.errors = {}
    q.solved, q.error_px = False, 0.0
    cmds: list[Command] = [AddNode(q, g.id, g.points.index(pt) + 1),
                           SetTrack(pt.id, camera_id, _sub(t, before), "Split track")]
    return cmds, q


def shift_tracks(project: Project, point_ids, camera_id: str, offset: int) -> list[Command]:
    """3DE's Shift Curves: move the points' 2D tracks by `offset` frames."""
    cmds: list[Command] = []
    if not int(offset):
        return cmds
    for pid in point_ids:
        pt = project.try_find(pid)
        t = pt.tracks.get(camera_id) if isinstance(pt, Point) else None
        if t is None or not len(t.frames):
            continue
        s = t.copy()
        s.frames = (s.frames.astype(np.int64) + int(offset)).astype(np.int32)
        cmds.append(SetTrack(pt.id, camera_id, s, "Shift track"))
    return cmds


def natural_key(name: str):
    """Sort key so "p2" comes before "p10"."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def transform_tracks(project: Project, point_ids, camera_id: str, dx: float = 0.0, dy: float = 0.0,
                     scale: float = 1.0, angle_deg: float = 0.0, center=(0.0, 0.0)) -> list[Command]:
    """3DE's Transform 2D Tracks: every tracked position of the points moved,
    scaled and turned (clockwise on screen, y down) about `center`, then offset
    by (dx, dy) pixels."""
    a = np.radians(float(angle_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * float(scale)
    c = np.asarray(center, np.float64)
    if np.allclose(R, np.eye(2)) and dx == 0 and dy == 0:
        return []
    cmds: list[Command] = []
    for pid in point_ids:
        pt = project.try_find(pid)
        t = pt.tracks.get(camera_id) if isinstance(pt, Point) else None
        if t is None or not len(t.frames):
            continue
        s = t.copy()
        s.xy = (s.xy - c) @ R.T + c + np.array([dx, dy], np.float64)
        cmds.append(SetTrack(pt.id, camera_id, s, "Transform 2D tracks"))
    return cmds


def frame_to_reference(project: Project, cam_id: str, frame: int, image_path: str
                       ) -> tuple[list[Command], Camera]:
    """Copy Current Frame to Reference Frame: a reference camera holding one
    frame of a sequence camera: that frame's image, the camera's pose and
    focal there, and every point's 2D position on it (keyed)."""
    from rexjaw.core.scene import Curve

    cam = project.find(cam_id)
    new = copy.deepcopy(cam)
    new.id = new_id()
    new.name = project.unique_name("camera", f"{cam.name}_ref{int(frame)}")
    new.kind = "reference"
    new.footage = image_path
    new.first_frame = new.last_frame = 1
    new.stereo_partner_id = ""
    new.curves = {ch: Curve(np.array([1]), np.array([c.evaluate(float(frame))]), c.interp)
                  for ch, c in cam.curves.items() if len(c)}
    cmds: list[Command] = [AddNode(new)]
    for g in project.groups:
        for pt in g.points:
            t = pt.tracks.get(cam.id)
            xy = t.at(int(frame)) if t is not None else None
            if xy is not None:
                cmds.append(SetTrack(pt.id, new.id, Track2D([1], [xy], [True], [True]), "Copy track"))
    return cmds, new


def reference_cameras_cmds(project: Project, paths, lens_id: str = "", template: Camera | None = None,
                           fill: list | None = None) -> tuple[list[Command], list[Camera]]:
    """Import Multiple Reference Frames / Import Reference Camera Footage: one
    reference camera per image. Reference cameras in `fill` (with no footage
    yet) get the first images; new cameras take the rest. The plate size is
    read from each image when it can be."""
    from rexjaw.core.image_io import probe

    cmds: list[Command] = []
    made: list[Camera] = []
    fill = list(fill or [])
    for path in paths:
        try:
            info = probe(str(path))
            size = (int(info.width), int(info.height))
        except Exception:
            size = (0, 0)
        if fill:
            cam = fill.pop(0)
            cmds.append(SetAttr(cam.id, "footage", str(path)))
            if size[0]:
                cmds += [SetAttr(cam.id, "width", size[0]), SetAttr(cam.id, "height", size[1])]
            made.append(cam)
            continue
        cam = copy.deepcopy(template) if template is not None else Camera()
        cam.id = new_id()
        cam.curves = {}
        cam.kind = "reference"
        cam.stereo_partner_id = ""
        cam.footage = str(path)
        cam.first_frame = cam.last_frame = 1
        cam.lens_id = lens_id or cam.lens_id
        stem = re.sub(r"[^\w]+", "_", str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0])
        cam.name = project.unique_name("camera", stem or "reference")
        if size[0]:
            cam.width, cam.height = size
        cmds.append(AddNode(cam))
        made.append(cam)
    return cmds, made
