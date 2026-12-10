"""Project 2D points onto 3D models: where the camera ray of a track meets a surface. No Qt.

``hits`` finds the spots (used for the live markers in the 3D views);
``project_commands`` gives the points those positions as exact survey points
(as 3DE's "Project Points on 3D Models"), which is what keeps them in place
when the camera is solved again; ``survey=False`` only moves the solved
position. The point's ``survey_source`` records the model and frame.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetResult
from rexjaw.core.geometry import raycast, snap, xform


def track_frame(track, frame: int, nearest: bool = True) -> int | None:
    """The frame itself when the track has a 2D position there, else (with
    ``nearest``) the closest frame that has one."""
    if track is None:
        return None
    f = np.asarray(track.frames)[np.asarray(track.valid, bool)]
    if not len(f):
        return None
    if int(frame) in f:
        return int(frame)
    return int(f[np.argmin(np.abs(f - frame))]) if nearest else None


class CameraRays:
    """Fast ray hits from one camera position: triangles are sorted out by
    their bounding box in the image before the exact test.

    Give either ``tris`` (T, 3, 3) or ``verts`` (N, 3) and ``faces`` (T, 3):
    with a dense model (a lidar scan) the second projects every vertex once
    instead of three times per triangle, and builds only the triangles a ray
    may hit."""

    def __init__(self, view, tris: np.ndarray | None = None, verts=None, faces=None, near=None):
        """near: (lo, hi) image-plane box (x/-z, y/-z) the rays will go through;
        triangles wholly outside it are left out (the visible part of a scan)."""
        self.view = view
        if tris is not None:
            self.tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
            V, F = self.tris.reshape(-1, 3), np.arange(3 * len(self.tris)).reshape(-1, 3)
        else:
            V = np.asarray(verts, np.float64).reshape(-1, 3)
            F = np.asarray(faces, np.int64).reshape(-1, 3)
            self.tris = None
        self.V = V
        vc = xform.apply(view.world2cam, V)                    # every vertex once
        depth = -vc[:, 2]
        behind = depth <= 1e-9
        d = np.where(behind, 1.0, depth)
        uv = vc[:, :2] / d[:, None]
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        ba, bb, bc = behind[a], behind[b], behind[c]
        any_b, all_b = ba | bb | bc, ba & bb & bc
        lo = np.minimum(np.minimum(uv[a], uv[b]), uv[c])
        hi = np.maximum(np.maximum(uv[a], uv[b]), uv[c])
        cut = any_b & ~all_b                     # crosses the camera plane: always tested
        keep = ~all_b
        if near is not None:
            nlo, nhi = np.asarray(near[0], np.float64), np.asarray(near[1], np.float64)
            keep &= cut | np.all((hi >= nlo) & (lo <= nhi), 1)
        idx = np.nonzero(keep)[0]
        self.index = idx                         # triangle numbers of the ones kept
        self.F = F[idx]
        self.lo, self.hi, self.cut = lo[idx], hi[idx], cut[idx]
        self.gone = np.zeros(len(idx), bool)
        pad = 1e-9 + 1e-6 * np.abs(self.hi - self.lo)
        self.lo, self.hi = self.lo - pad, self.hi + pad

    def hit(self, xy):
        """(world point, triangle index) or None, for a plate pixel."""
        return self.hit_ray(*self.view.ray(np.array([xy], np.float64)))

    def hit_ray(self, o, d):
        """The same for a ray from `view.ray` (one row each)."""
        c = self.view.world2cam[:3, :3] @ d[0]
        if c[2] >= 0 or not len(self.F):
            return None
        u = c[:2] / -c[2]
        m = (np.all((self.lo <= u) & (u <= self.hi), 1) | self.cut) & ~self.gone
        idx = np.nonzero(m)[0]
        h = raycast.ray_triangles(o[0], d[0], self.V[self.F[idx]])
        return None if h is None else (h.point, int(self.index[idx[h.tri]]))


def scene_triangles(project, meshes, frame, world=None, data=None):
    """World triangles of several models and the model index of each one."""
    from rexjaw.core.geometry.loader import mesh_data

    out, owner = [], []
    for i, m in enumerate(meshes):
        md = data(m) if data is not None else mesh_data(project, m, frame)
        W = world(m, frame) if world is not None else xform.mesh_to_world(project, m, frame)
        t = md.triangles(W)
        if len(t):
            out.append(t)
            owner.append(np.full(len(t), i))
    if not out:
        return np.zeros((0, 3, 3)), np.zeros(0, np.int64)
    return np.concatenate(out), np.concatenate(owner)


def scene_mesh(project, meshes, frame, world=None, data=None):
    """(world vertices, faces, model index of each face) of several models."""
    from rexjaw.core.geometry.loader import mesh_data

    vs, fs, owner, n = [], [], [], 0
    for i, m in enumerate(meshes):
        md = data(m) if data is not None else mesh_data(project, m, frame)
        if not len(md.tris):
            continue
        W = world(m, frame) if world is not None else xform.mesh_to_world(project, m, frame)
        vs.append(xform.apply(W, md.vertices))
        fs.append(np.asarray(md.tris, np.int64) + n)
        owner.append(np.full(len(md.tris), i))
        n += len(md.vertices)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(owner)


def _usable(meshes):
    """Models points may be projected on: not the ones marked Is Reference Only."""
    return [m for m in meshes if not getattr(m, "reference_only", False)]


def hits(project, camera, frame, meshes, point_ids=None, nearest: bool = False, width=None, height=None,
         world=None, data=None):
    """{point id: (world position, model, frame used)} and the ids without a hit.

    ``nearest``: points without a 2D position at the frame use their closest
    tracked frame (with the camera and the models as they are there)."""
    found: dict = {}
    missed: list[str] = []
    by_frame: dict[int, list] = {}
    meshes = _usable(meshes)
    points = [project.find(i) for i in point_ids] if point_ids is not None else list(project.points())
    if not meshes:
        return found, [p.id for p in points]
    for p in points:
        tr = p.tracks.get(camera.id)
        f = track_frame(tr, int(frame), nearest)
        if f is None:
            missed.append(p.id)
            continue
        by_frame.setdefault(f, []).append((p.id, tr.at(f)))
    for f, todo in by_frame.items():      # lens maths once per frame, not once per point
        view = xform.camera_view(project, camera, f, width, height)
        V, F, owner = scene_mesh(project, meshes, f, world, data)
        o, d = view.ray(np.array([xy for _, xy in todo], np.float64))
        c = d @ view.world2cam[:3, :3].T
        ahead = c[:, 2] < 0
        near = None
        if ahead.any():
            u = c[ahead, :2] / -c[ahead, 2:3]
            near = (u.min(0), u.max(0))
        rays = CameraRays(view, verts=V, faces=F, near=near)
        for k, (pid, _xy) in enumerate(todo):
            h = rays.hit_ray(o[k:k + 1], d[k:k + 1])
            if h is None:
                missed.append(pid)
            else:
                found[pid] = (h[0], meshes[int(owner[h[1]])], f)
    return found, missed


def project_commands(project, camera, frame, meshes, point_ids, survey: bool = True, width=None, height=None):
    """(commands, ids of the points that hit no model)."""
    found, missed = hits(project, camera, frame, meshes, point_ids, True, width, height)
    cmds: list[Command] = []
    for pid, (world, mesh, f) in found.items():
        pos = snap._to_group(project, project.find(pid), world, f)
        cmds += [SetResult(pid, "pos", pos), SetResult(pid, "solved", True)]
        if survey:
            cmds += [SetAttr(pid, "survey_pos", pos), SetAttr(pid, "survey", "exact"),
                     SetResult(pid, "survey_source", f"projected on {mesh.name} (frame {f})")]
    return cmds, missed


def project_multi_commands(project, camera, meshes, point_ids, survey: bool = True, width=None, height=None,
                           max_frames: int = 50):
    """Project Points on 3D Models using multiple Frames: each point's camera
    ray meets the models on every tracked frame (up to `max_frames`, spread
    over the track); the hits, in the point's group space, are averaged.
    (commands, ids of points that hit no model on any frame)."""
    points = [project.find(i) for i in point_ids] if point_ids is not None else list(project.points())
    frames: set[int] = set()
    for p in points:
        tr = p.tracks.get(camera.id)
        if tr is not None:
            fr = tr.frames[tr.valid]
            if len(fr) > max_frames:
                fr = fr[np.linspace(0, len(fr) - 1, max_frames).round().astype(int)]
            frames.update(int(f) for f in fr)
    acc: dict[str, list] = {}
    for f in sorted(frames):
        ids = [p.id for p in points if p.tracks.get(camera.id) is not None
               and p.tracks[camera.id].at(f) is not None]
        if not ids:
            continue
        found, _miss = hits(project, camera, f, meshes, ids, False, width, height)
        for pid, (world, _mesh, ff) in found.items():
            acc.setdefault(pid, []).append(snap._to_group(project, project.find(pid), world, ff))
    cmds: list[Command] = []
    missed = [p.id for p in points if p.id not in acc]
    for pid, ps in acc.items():
        pos = tuple(float(v) for v in np.mean(np.asarray(ps, float), 0))
        cmds += [SetResult(pid, "pos", pos), SetResult(pid, "solved", True)]
        if survey:
            cmds += [SetAttr(pid, "survey_pos", pos), SetAttr(pid, "survey", "exact"),
                     SetResult(pid, "survey_source", f"projected on 3D models ({len(ps)} frames)")]
    return cmds, missed
