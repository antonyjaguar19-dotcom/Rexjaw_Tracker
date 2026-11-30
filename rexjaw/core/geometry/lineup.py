"""Lineup: tie spots on a mesh to where they belong on the plate, and fit the mesh. No Qt.

``Mesh.lineup`` is a list of JSON-safe dicts, one per lineup point:

    {
      "vertex": 3,                  # mesh vertex index, or -1 for a spot on a face
      "local": [x, y, z],           # the spot in mesh-local space (before the mesh's
                                    #   translate/rotate/scale); always written
      "camera_id": "a1b2c3...",     # camera the 2D position belongs to
      "frame": 12,                  # that camera's frame
      "xy": [812.4, 433.9],         # plate pixels, full resolution, top-left origin,
                                    #   y down, DISTORTED (where it is on the plate)
      "weight": 1.0,                # optional, default 1
      "enabled": true               # optional, default true
    }

Older entries without "local" use the vertex position; without "camera_id"
the caller's default camera. The world position of a spot at a frame is
``mesh_to_world(project, mesh, frame) @ local`` (mesh attached to a group moves
with it), and its residual is ``project(world) - xy`` in plate pixels through
the solved camera and lens. A solver may use the same entries as 2D-3D
constraints (``world_of`` and ``residuals`` give the exact definition).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexjaw.core.commands import Command, SetAttr
from rexjaw.core.geometry import xform
from rexjaw.core.geometry.loader import mesh_data

KEYS = ("vertex", "local", "camera_id", "frame", "xy", "weight", "enabled")


def make_entry(local, xy, camera_id: str, frame: int, vertex: int = -1, weight: float = 1.0) -> dict:
    return {"vertex": int(vertex), "local": [float(v) for v in np.asarray(local).reshape(3)],
            "camera_id": str(camera_id), "frame": int(frame),
            "xy": [float(v) for v in np.asarray(xy).reshape(2)], "weight": float(weight), "enabled": True}


def entry_local(project, mesh, e: dict) -> np.ndarray:
    if "local" in e:
        return np.asarray(e["local"], np.float64)
    v = int(e.get("vertex", -1))
    md = mesh_data(project, mesh)
    if 0 <= v < len(md.vertices):
        return md.vertices[v].copy()
    raise ValueError("lineup entry has neither a local position nor a valid vertex")


def active_entries(mesh) -> list[dict]:
    return [e for e in mesh.lineup if e.get("enabled", True)]


def world_of(project, mesh, e: dict, frame=None) -> np.ndarray:
    f = e.get("frame", 0) if frame is None else frame
    return xform.apply(xform.mesh_to_world(project, mesh, f), entry_local(project, mesh, e))[0]


@dataclass
class _Obs:
    local: np.ndarray        # (N, 3)
    xy: np.ndarray           # (N, 2)
    w: np.ndarray            # (N,)
    views: list              # CameraView per obs
    group: list              # 4x4 group-to-world per obs (identity for world meshes)


def _gather(project, mesh, default_camera_id: str = "", plate_sizes: dict | None = None) -> _Obs:
    loc, xy, w, views, grp = [], [], [], [], []
    cache = {}
    g = project.try_find(mesh.group_id) if mesh.group_id else None
    for e in active_entries(mesh):
        cid = e.get("camera_id") or default_camera_id
        cam = project.try_find(cid) if cid else None
        if cam is None or cam.KIND != "camera":
            continue
        f = int(e.get("frame", cam.first_frame))
        key = (cid, f)
        if key not in cache:
            wh = (plate_sizes or {}).get(cid)
            cache[key] = xform.camera_view(project, cam, f, *(wh or (None, None)))
        views.append(cache[key])
        grp.append(xform.group_to_world(project, g, f) if g is not None else np.eye(4))
        loc.append(entry_local(project, mesh, e))
        xy.append(e["xy"])
        w.append(float(e.get("weight", 1.0)))
    return _Obs(np.array(loc).reshape(-1, 3), np.array(xy, np.float64).reshape(-1, 2), np.array(w), views, grp)


def _predict(obs: _Obs, M: np.ndarray) -> np.ndarray:
    out = np.zeros((len(obs.local), 2))
    for i, (v, G) in enumerate(zip(obs.views, obs.group)):
        X = xform.apply(G @ M, obs.local[i])
        out[i] = v.project(X)[0][0]
    return out


def residuals(project, mesh, default_camera_id: str = "", plate_sizes=None) -> np.ndarray:
    """(N, 2) plate-pixel residuals (projected - clicked) of the mesh's lineup entries."""
    obs = _gather(project, mesh, default_camera_id, plate_sizes)
    if not len(obs.local):
        return np.zeros((0, 2))
    return _predict(obs, xform.mesh_local_matrix(mesh)) - obs.xy


def _params_to_matrix(p: np.ndarray, scale0: np.ndarray, solve_scale: bool) -> np.ndarray:
    sc = scale0 * (np.exp(p[6]) if solve_scale else 1.0)
    return xform.trs(p[:3], p[3:6], sc, "ZXY")


def _pnp_start(obs: _Obs, scale0: np.ndarray):
    """Pose from the camera/frame with the most entries (OpenCV PnP on undistorted pixels)."""
    try:
        import cv2
    except ImportError:
        return None
    groups: dict[int, list[int]] = {}
    for i, v in enumerate(obs.views):
        groups.setdefault(id(v), []).append(i)
    idx = max(groups.values(), key=len)
    if len(idx) < 4:
        return None
    v = obs.views[idx[0]]
    G = obs.group[idx[0]]
    obj = obs.local[idx] * scale0
    img = v.undistort(obs.xy[idx])
    K = np.array([[v.fx, 0, v.cx], [0, v.fy, v.cy], [0, 0, 1.0]])
    try:
        ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), K, None,
                                      flags=cv2.SOLVEPNP_SQPNP if len(idx) >= 3 else cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None
    Rcv, _ = cv2.Rodrigues(rvec)
    F = np.diag([1.0, -1.0, -1.0])           # OpenCV camera (+Z forward, y down) -> ours
    cam_obj = np.eye(4)
    cam_obj[:3, :3] = F @ Rcv
    cam_obj[:3, 3] = F @ tvec.ravel()
    world = v.cam2world @ cam_obj             # object (scaled local) -> world
    M = np.linalg.inv(G) @ world
    rot = xform.matrix_to_euler(M[:3, :3], "ZXY")
    return np.r_[M[:3, 3], rot, 0.0]


def solve(project, mesh, solve_scale: bool = False, default_camera_id: str = "", plate_sizes=None):
    """Fit the mesh's translate/rotate (and uniform scale) to its lineup entries.

    Returns (translate, rotate, scale, rms_px, max_px). Needs 3+ entries
    (4+ to start far from the answer). Least squares over plate pixels through
    the solved cameras and lens distortion, started from the current transform
    and from a PnP pose, keeping the better.
    """
    from scipy.optimize import least_squares

    obs = _gather(project, mesh, default_camera_id, plate_sizes)
    n = len(obs.local)
    if n < 3:
        raise ValueError("a lineup needs at least three points")
    scale0 = np.asarray(mesh.scale, np.float64)
    sw = np.sqrt(obs.w)[:, None]

    def fun(p):
        r = (_predict(obs, _params_to_matrix(p, scale0, solve_scale)) - obs.xy) * sw
        r = np.where(np.isfinite(r), r, 1e4)
        return r.ravel()

    starts = [np.r_[np.asarray(mesh.translate, np.float64), np.asarray(mesh.rotate, np.float64), 0.0]]
    pnp = _pnp_start(obs, scale0)
    if pnp is not None:
        starts.append(pnp)
    best = None
    for p0 in starts:
        x0 = p0 if solve_scale else p0.copy()
        res = least_squares(fun, x0, method="lm" if 2 * n >= 7 else "trf", x_scale="jac",
                            xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    rot = xform.matrix_to_euler(xform.euler_to_matrix(p[3:6], "ZXY"), "ZXY", near=np.asarray(mesh.rotate))
    sc = scale0 * (np.exp(p[6]) if solve_scale else 1.0)
    err = np.linalg.norm((_predict(obs, _params_to_matrix(p, scale0, solve_scale)) - obs.xy), axis=1)
    return (tuple(float(v) for v in p[:3]), tuple(float(v) for v in rot), tuple(float(v) for v in sc),
            float(np.sqrt(np.mean(err ** 2))), float(err.max()))


def solve_commands(project, mesh, solve_scale: bool = False, default_camera_id: str = "", plate_sizes=None):
    """(commands, rms_px, max_px) to align a mesh to its lineup in one undo step."""
    t, r, s, rms, mx = solve(project, mesh, solve_scale, default_camera_id, plate_sizes)
    cmds: list[Command] = [SetAttr(mesh.id, "translate", t), SetAttr(mesh.id, "rotate", r)]
    if solve_scale:
        cmds.append(SetAttr(mesh.id, "scale", s))
    return cmds, rms, mx
