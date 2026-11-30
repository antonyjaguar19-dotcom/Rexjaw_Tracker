"""Read our own exported files back, to verify exports frame by frame.

Each reader interprets the file the way its host package does (its
transform rules, film-back and field-of-view rules) and returns a `HostScene`:

    cameras[name] = HostCamera(frames, matrices (n,4,4) camera-to-world in
                    the file's units and Y-up, channels (n,6) as written,
                    focal (n,), fx/fy/cx/cy per frame in plate pixels)
    points[name]  = (n, 3) world positions per frame (Y-up, file units)

`verify(project, fmt, path, options)` exports, re-reads and compares against
the scene: camera channels (in the scene's own rotation order and units) and
the projection of every point against `scene_eval.project_world`.
These readers cover the subset of each format that our writers produce; they
are not general importers.
"""
from __future__ import annotations

import ast
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rexjaw.core.export.transforms import Z_TO_Y_UP, compose, euler_to_matrix

MM_PER_INCH = 25.4


@dataclass
class HostCamera:
    frames: np.ndarray
    matrices: np.ndarray
    channels: np.ndarray
    focal: np.ndarray
    intrinsics: np.ndarray        # (n, 4) fx fy cx cy
    width: int
    height: int
    order: str = "ZXY"


@dataclass
class HostScene:
    cameras: dict[str, HostCamera] = field(default_factory=dict)
    points: dict[str, np.ndarray] = field(default_factory=dict)
    units: str = ""


def _curve_at(keys: dict[int, float], frames) -> np.ndarray:
    f = np.array(sorted(keys))
    v = np.array([keys[k] for k in f])
    return np.interp(np.asarray(frames, float), f, v)


# ------------------------------------------------------------------- Maya .ma

_MA_ORDER = {0: "XYZ", 1: "YZX", 2: "ZXY", 3: "XZY", 4: "YXZ", 5: "ZYX"}
_MA_UNITS = {"millimeter": "mm", "centimeter": "cm", "meter": "m", "inch": "in", "foot": "ft"}


def read_maya(path: str | Path) -> HostScene:
    nodes: dict[str, dict] = {}
    curves: dict[str, dict[int, float]] = {}
    conns: dict[str, str] = {}
    cur = None
    units = ""
    res = {}
    planes: dict[str, str] = {}     # camera shape -> its image plane shape
    text = Path(path).read_text(encoding="utf-8")
    for raw in text.split(";\n"):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        tok = shlex.split(line.replace("\n", " "), posix=True)
        if tok[0] == "currentUnit":
            units = _MA_UNITS.get(tok[tok.index("-l") + 1], "")
        elif tok[0] == "createNode":
            name = tok[tok.index("-n") + 1]
            parent = tok[tok.index("-p") + 1] if "-p" in tok else ""
            cur = name
            nodes[name] = {"type": tok[1], "parent": parent, "attrs": {}}
        elif tok[0] == "select":
            cur = tok[-1].lstrip(":")
            nodes.setdefault(cur, {"type": "", "parent": "", "attrs": {}})
        elif tok[0] == "setAttr":
            args = [t for t in tok[1:]]
            vals, attr, i = [], None, 0
            while i < len(args):
                a = args[i]
                if a in ("-type", "-s", "-ch", "-k", "-l"):
                    i += 2
                    continue
                if attr is None:
                    attr = a
                else:
                    vals.append(a)
                i += 1
            node = cur
            if not attr.startswith("."):
                node, attr = attr.split(".", 1)
            else:
                attr = attr[1:]
            m = re.match(r"ktv\[(\d+):(\d+)\]", attr)
            if m:
                fv = [float(v) for v in vals]
                curves[node] = {int(round(fv[k])): fv[k + 1] for k in range(0, len(fv), 2)}
            else:
                nodes[node]["attrs"][attr] = vals
        elif tok[0] == "connectAttr":
            src, dst = tok[1], tok[2]
            if src.endswith(".o"):
                conns[dst] = src[:-2]
            elif src.endswith(".msg") and re.search(r"\.ip(\[\d*\])?$", dst):
                planes.setdefault(dst.split(".", 1)[0], src[:-4])
    for k, v in nodes.get("defaultResolution", {}).get("attrs", {}).items():
        try:
            res[k] = float(v[0])
        except (ValueError, IndexError):
            pass

    def chan(node: str, attr: str, frames, default=0.0) -> np.ndarray:
        c = conns.get(f"{node}.{attr}")
        if c in curves:
            return _curve_at(curves[c], frames)
        a = nodes[node]["attrs"]
        vec = {"tx": ("t", 0), "ty": ("t", 1), "tz": ("t", 2), "rx": ("r", 0), "ry": ("r", 1), "rz": ("r", 2),
               "sx": ("s", 0), "sy": ("s", 1), "sz": ("s", 2)}
        if attr in a:
            return np.full(len(frames), float(a[attr][0]))
        if attr in vec and vec[attr][0] in a:
            return np.full(len(frames), float(a[vec[attr][0]][vec[attr][1]]))
        return np.full(len(frames), 1.0 if attr.startswith("s") else default)

    all_keys = sorted({f for c in curves.values() for f in c})
    frames = np.array(all_keys) if all_keys else np.array([0])

    def local(node: str) -> np.ndarray:
        ro = _MA_ORDER[int(float(nodes[node]["attrs"].get("ro", ["0"])[0]))]
        t = np.stack([chan(node, a, frames) for a in ("tx", "ty", "tz")], 1)
        r = np.stack([chan(node, a, frames) for a in ("rx", "ry", "rz")], 1)
        s = np.stack([chan(node, a, frames, 1.0) for a in ("sx", "sy", "sz")], 1)
        m = compose(t, r, ro)
        m[:, :3, :3] = m[:, :3, :3] * s[:, None, :]
        return m

    def world(node: str) -> np.ndarray:
        m = local(node) if nodes[node]["type"] == "transform" else np.repeat(np.eye(4)[None], len(frames), 0)
        p = nodes[node]["parent"]
        return world(p) @ m if p else m

    scene = HostScene(units=units)
    w, h, pa = int(res.get("w", 1920)), int(res.get("h", 1080)), res.get("pa", 1.0)
    for name, n in nodes.items():
        if n["type"] == "camera":
            tn = n["parent"]
            a = n["attrs"]
            hfa = float(a["cap"][0]) * MM_PER_INCH
            fl = chan(name, "fl", frames, 35.0)
            hfo = float(a.get("hfo", ["0"])[0]) * MM_PER_INCH
            vfo = float(a.get("vfo", ["0"])[0]) * MM_PER_INCH
            # Plate pixels of THIS camera: its image plane's coverage (the plate
            # size). defaultResolution is the scene's one render size, which a
            # witness camera with a smaller plate does not share; with
            # horizontal film fit the view is the same, only the pixel scale differs.
            cw, ch_ = w, h
            cov = nodes.get(planes.get(name, ""), {}).get("attrs", {}).get("cov")
            if cov and len(cov) >= 2:
                cw, ch_ = int(float(cov[0])), int(float(cov[1]))
            fx = fl / hfa * cw
            fy = fx * pa
            K = np.stack([fx, fy, np.full_like(fx, cw / 2 + hfo * cw / hfa),
                          np.full_like(fx, ch_ / 2 - vfo * cw * pa / hfa)], 1)
            ro = _MA_ORDER[int(float(nodes[tn]["attrs"].get("ro", ["0"])[0]))]
            ch = np.stack([chan(tn, a_, frames) for a_ in ("tx", "ty", "tz", "rx", "ry", "rz")], 1)
            scene.cameras[tn] = HostCamera(frames, world(tn), ch, fl, K, cw, ch_, ro)
        elif n["type"] == "locator":
            tn = n["parent"]
            scene.points[tn] = world(tn)[:, :3, 3]
    return scene


# ------------------------------------------------------------------- Nuke .nk


def _nk_value(text: str):
    """Parse a knob value: numbers, {lists}, {curve x<f> v v ...}."""
    toks = re.findall(r'\{|\}|"(?:\\.|[^"])*"|[^\s{}]+', text)
    pos = 0

    def parse():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t == "{":
            items = []
            while toks[pos] != "}":
                items.append(parse())
            pos += 1
            return items
        return t

    out = parse()
    return out


def _nk_eval(v, frames) -> np.ndarray:
    """A scalar knob value (number or curve list) at frames."""
    if isinstance(v, list) and v and v[0] == "curve":
        keys, f = {}, None
        for t in v[1:]:
            if t.startswith("x"):
                f = int(float(t[1:]))
            else:
                keys[f] = float(t)
                f += 1
        return _curve_at(keys, frames)
    if isinstance(v, list):
        return _nk_eval(v[0], frames)
    return np.full(len(frames), float(v))


def read_nuke(path: str | Path) -> HostScene:
    nodes, stack, vars_ = [], [], {}
    cur = None
    root = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if cur is None:
            m = re.match(r"^(\w+) \{$", s)
            if m:
                cur = {"class": m.group(1), "knobs": {}}
            elif s.startswith("set "):
                vars_[s.split()[1]] = stack[-1]
            elif s.startswith("push "):
                arg = s.split()[1]
                stack.append(None if arg == "0" else vars_[arg[1:]])
            continue
        if s == "}":
            n = int(cur["knobs"].pop("inputs", "0"))
            cur["inputs"] = [stack.pop() for _ in range(n)]
            if cur["class"] == "Root":
                root = cur
            else:
                nodes.append(cur)
                stack.append(cur)
            cur = None
            continue
        k, _, v = s.partition(" ")
        cur["knobs"][k] = v

    first, last = int(root["knobs"]["first_frame"]), int(root["knobs"]["last_frame"])
    frames = np.arange(first, last + 1)
    fmt = shlex.split(root["knobs"]["format"])[0].split()
    w, h, pa = int(fmt[0]), int(fmt[1]), float(fmt[6])

    def vec(node, knob, default):
        if knob not in node["knobs"]:
            return np.tile(np.asarray(default, float), (len(frames), 1))
        v = _nk_value(node["knobs"][knob])
        return np.stack([_nk_eval(x, frames) for x in v], 1)

    def world(node):
        order = node["knobs"].get("rot_order", "ZXY")
        m = compose(vec(node, "translate", (0, 0, 0)), vec(node, "rotate", (0, 0, 0)), order)
        parent = node["inputs"][0] if node["inputs"] else None
        if parent is not None and parent["class"].startswith("Axis"):
            m = world(parent) @ m
        return m

    def upstream_format(node):
        """Format of the first node up the input tree (input 0 first) that sets one."""
        todo, seen = [node], set()
        while todo:
            x = todo.pop(0)
            if x is None or id(x) in seen:
                continue
            seen.add(id(x))
            if "format" in x["knobs"]:
                return shlex.split(x["knobs"]["format"])[0].split()
            todo += x.get("inputs", [])
        return None

    # A camera renders at the format of its ScanlineRender's background (its
    # own plate), not the root format: a witness plate may be smaller.
    cam_fmt = {}
    for n in nodes:
        if n["class"] == "ScanlineRender" and len(n["inputs"]) > 2 and n["inputs"][2] is not None:
            f_ = upstream_format(n["inputs"][0])
            if f_:
                cam_fmt[id(n["inputs"][2])] = f_

    scene = HostScene()
    for n in nodes:
        if n["class"].startswith("Camera"):
            focal = _nk_eval(_nk_value(n["knobs"].get("focal", "50")), frames)
            hap = float(n["knobs"]["haperture"])
            win = vec(n, "win_translate", (0, 0))
            cf = cam_fmt.get(id(n))
            cw, ch_, cpa = (int(cf[0]), int(cf[1]), float(cf[6])) if cf else (w, h, pa)
            fx = focal / hap * cw
            fy = fx * cpa
            K = np.stack([fx, fy, cw / 2 + win[:, 0] * cw / 2, ch_ / 2 - win[:, 1] * cw / 2], 1)
            order = n["knobs"].get("rot_order", "ZXY")
            ch = np.concatenate([vec(n, "translate", (0, 0, 0)), vec(n, "rotate", (0, 0, 0))], 1)
            scene.cameras[n["knobs"]["name"]] = HostCamera(frames, world(n), ch, focal, K, cw, ch_, order)
        elif n["class"].startswith("Axis") and "label" in n["knobs"]:
            scene.points[ast.literal_eval(n["knobs"]["label"])] = world(n)[:, :3, 3]
    return scene


# ------------------------------------------------------------------- FBX ASCII


def _fbx_tree(text: str) -> list:
    """[(key, value-text, children)] of an FBX ASCII document."""
    root: list = []
    stack = [root]
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s == "}":
            stack.pop()
            continue
        m = re.match(r"^([\w|]+):\s*(.*?)\s*(\{)?$", s)
        if not m:
            continue
        node = (m.group(1), m.group(2), [])
        stack[-1].append(node)
        if m.group(3):
            stack.append(node[2])
    return root


def read_fbx(path: str | Path) -> HostScene:
    tree = _fbx_tree(Path(path).read_text(encoding="utf-8"))
    top = {k: c for k, _v, c in tree}
    objects: dict[int, dict] = {}
    for key, val, ch in top["Objects"]:
        parts = [p.strip() for p in val.split(",")]
        uid = int(parts[0])
        props = {}
        arrays = {}
        for k, v, c in ch:
            if k == "Properties70":
                for _pk, pv, _pc in c:
                    fields = next(csv_split(pv))
                    props[fields[0]] = fields[4:]
            elif c and c[0][0] == "a":
                arrays[k] = [float(x) for x in c[0][1].split(",") if x]
        objects[uid] = {"kind": key, "name": parts[1].strip('"').split("::", 1)[-1],
                        "type": parts[2].strip('"') if len(parts) > 2 else "", "props": props,
                        "arrays": arrays, "children": [], "parent": 0, "anim": {}}
    gprops = {}
    for k, _v, c in top["GlobalSettings"]:
        if k == "Properties70":
            for _pk, pv, _pc in c:
                f = next(csv_split(pv))
                gprops[f[0]] = f[4:]
    fps = float(gprops["CustomFrameRate"][0])
    curve_of: dict[int, dict[str, int]] = {}
    for _k, v, _c in top["Connections"]:
        f = next(csv_split(v))
        kind, a, b = f[0], int(f[1]), int(f[2])
        if kind == "OO":
            if a in objects:
                objects[a]["parent"] = b
        else:
            prop = f[3]
            if objects[a]["kind"] == "AnimationCurveNode":
                objects[b]["anim"][prop] = a
            elif objects[a]["kind"] == "AnimationCurve":
                curve_of.setdefault(b, {})[prop] = a
    from rexjaw.core.export.fbx import KTIME_PER_SECOND

    def prop(uid: int, name: str, frames, n=3):
        o = objects[uid]
        base = np.array([float(x) for x in o["props"].get(name, ["0"] * n)][:n])
        out = np.tile(base, (len(frames), 1))
        cn = o["anim"].get(name)
        if cn is not None:
            comps = ["X", "Y", "Z"] if n == 3 else [name]
            for i, c in enumerate(comps):
                cid = curve_of.get(cn, {}).get(f"d|{c}")
                if cid is None:
                    continue
                arr = objects[cid]["arrays"]
                t = np.array(arr["KeyTime"]) * fps / KTIME_PER_SECOND
                v = np.array(arr["KeyValueFloat"], np.float32).astype(np.float64)
                out[:, i] = np.interp(frames, t, v)
        return out

    frames = None
    for o in objects.values():
        if o["kind"] == "AnimationCurve":
            frames = np.round(np.array(o["arrays"]["KeyTime"]) * fps / KTIME_PER_SECOND).astype(int)
            break
    if frames is None:
        frames = np.array([0])
    orders = {0: "XYZ", 1: "XZY", 2: "YZX", 3: "YXZ", 4: "ZXY", 5: "ZYX"}

    def local(uid: int) -> np.ndarray:
        o = objects[uid]
        order = orders[int(o["props"].get("RotationOrder", ["0"])[0])]
        m = compose(prop(uid, "Lcl Translation", frames), prop(uid, "Lcl Rotation", frames), order)
        if int(o["props"].get("RotationActive", ["0"])[0]):
            post = [float(x) for x in o["props"].get("PostRotation", ["0", "0", "0"])]
            rp = np.eye(4)
            rp[:3, :3] = euler_to_matrix(post, "XYZ")
            m = m @ np.linalg.inv(rp)
        return m

    def world(uid: int) -> np.ndarray:
        p = objects[uid]["parent"]
        m = local(uid)
        return world(p) @ m if p and objects.get(p, {}).get("kind") == "Model" else m

    scene = HostScene()
    look = np.eye(4)
    look[:3, :3] = euler_to_matrix([0, 90, 0], "XYZ")   # FBX camera looks down +X
    for uid, o in objects.items():
        if o["kind"] != "Model":
            continue
        if o["type"] == "Camera":
            attr = next(a for a, x in objects.items() if x["kind"] == "NodeAttribute" and x["parent"] == uid)
            ap = objects[attr]["props"]
            fl = prop(attr, "FocalLength", frames, 1)[:, 0]
            fw = float(ap["FilmWidth"][0]) * MM_PER_INCH
            w, h = int(float(ap["AspectWidth"][0])), int(float(ap["AspectHeight"][0]))
            pa = float(ap["PixelAspectRatio"][0])
            ox = float(ap.get("FilmOffsetX", ["0"])[0]) * MM_PER_INCH
            oy = float(ap.get("FilmOffsetY", ["0"])[0]) * MM_PER_INCH
            fx = fl / fw * w
            K = np.stack([fx, fx * pa, np.full_like(fx, w / 2 + ox * w / fw),
                          np.full_like(fx, h / 2 - oy * w * pa / fw)], 1)
            # Convert FBX's +X-looking camera to a -Z-looking one: world @ inv(look correction)
            mw = world(uid) @ np.linalg.inv(look)
            order = orders[int(o["props"].get("RotationOrder", ["0"])[0])]
            ch = np.concatenate([prop(uid, "Lcl Translation", frames), prop(uid, "Lcl Rotation", frames)], 1)
            scene.cameras[o["name"]] = HostCamera(frames, mw, ch, fl, K, w, h, order)
        elif o["type"] == "Null" and not any(x["parent"] == uid and x["kind"] == "Model"
                                            for x in objects.values()):
            scene.points[o["name"]] = world(uid)[:, :3, 3]
    return scene


def csv_split(s: str):
    yield [t.strip().strip('"') for t in re.findall(r'"[^"]*"|[^,]+', s)]


# ----------------------------------------------------------------- Blender .py


def read_blender(path: str | Path) -> HostScene:
    """Interpret the DATA block as Blender would (Z-up, metres), back to Y-up."""
    from rexjaw.core.export.blender import read_data

    d = read_data(path)
    scene = HostScene(units=d["units"])
    Cinv = Z_TO_Y_UP
    for c in d["cameras"]:
        fr = np.array(c["frames"])
        m = compose(np.array(c["location"]), np.array(c["rotation_deg"]), c["rotation_mode"])
        w, h = c["resolution"]
        fx = np.array(c["lens_mm"]) / c["sensor_width"] * w
        fy = fx * c["pixel_aspect"]
        sx, sy = c.get("shift", (0.0, 0.0))
        K = np.stack([fx, fy, w / 2 + sx * w + 0 * fx, h / 2 - sy * w + 0 * fx], 1)
        my = Cinv @ m
        scene.cameras[c["name"]] = HostCamera(fr, my, np.zeros((len(fr), 6)), np.array(c["lens_mm"]),
                                              K, w, h, c["rotation_mode"])
    for g in d["groups"]:
        gm = compose(np.array(g["location"]), np.array(g["rotation_deg"]), g["rotation_order"])
        for p in g["points"]:
            pw = gm[:, :3, :3] @ np.array(p["local"]) + gm[:, :3, 3]
            pw = pw @ Cinv[:3, :3].T
            scene.points[p["name"]] = pw
    return scene


# -------------------------------------------------------------------- verify


def read(fmt: str, path: str | Path) -> HostScene:
    return {"maya": read_maya, "nuke": read_nuke, "fbx": read_fbx, "blender": read_blender}[fmt](path)


def rotation_angle_deg(a, b) -> np.ndarray:
    """Angle in degrees of the rotation between rotation matrices a and b
    (..., 3, 3), accurate for small angles: |a - b|_F = 2 sqrt(2) sin(angle / 2)."""
    d = np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64), axis=(-2, -1))
    return np.degrees(2.0 * np.arcsin(np.clip(d / (2.0 * np.sqrt(2.0)), 0.0, 1.0)))


def _norm(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def verify(project, fmt: str, path: str | Path, options=None) -> dict:
    """Re-read an exported file and compare it with the scene.

    Returns {"channel_error": max of the tx ty tz differences (scene units) and
    of the rotation angle between the file's and the scene's camera rotations
    (deg; compared as matrices, so equivalent Euler triples agree),
    "focal_error": mm, "projection_error_px": max over points and frames,
    "frames": n, "points": n}.
    """
    from rexjaw.core.export import ExportOptions, get_format
    from rexjaw.core.export.scene_eval import build_snapshot, project_world
    from rexjaw.core.export.transforms import unit_factor

    f = get_format(fmt)
    opts = ExportOptions.from_dict((options or ExportOptions()).to_dict())
    opts.units = opts.units or f.default_units or project.units
    snap = build_snapshot(project, opts)
    host = read(fmt, path)
    k = 1.0 / (unit_factor(project.units, snap.units) * float(opts.scale))
    ch_err = foc_err = proj_err = 0.0
    npts = 0
    for cam in snap.cameras:
        hc = {_norm(n): c for n, c in host.cameras.items()}.get(_norm(cam.name))             or next(iter(host.cameras.values()))
        idx = [int(np.where(hc.frames == f)[0][0]) for f in cam.out_frames]
        m = hc.matrices[idx].copy()
        m[:, :3, 3] *= k
        t = m[:, :3, 3]
        ref = cam.channels.copy()
        ref[:, :3] *= k
        # Rotations are compared as matrices: (rx, ry, rz) and (180-rx, ry+180,
        # rz+180) (ZXY) are the same orientation, and a host may write either.
        ch_err = max(ch_err, float(np.abs(t - ref[:, :3]).max()),
                     float(rotation_angle_deg(m[:, :3, :3], euler_to_matrix(ref[:, 3:], cam.node.rotation_order)).max()))
        foc_err = max(foc_err, float(np.abs(hc.focal[idx] - cam.focal).max()))
        pts = {_norm(n): x for n, x in host.points.items()}   # hosts may sanitise names
        scene_pts = [(g, i, _norm(p.name)) for g in snap.groups for i, p in enumerate(g.points)
                     if _norm(p.name) in pts]
        npts = len(scene_pts)
        for j, (i, fr) in enumerate(zip(idx, cam.frames)):
            if not scene_pts:
                break
            Xs = np.array([g.world(j)[n] for g, n, _ in scene_pts]) * k     # scene, scene units
            Xh = np.array([pts[name][min(i, len(pts[name]) - 1)] for _, _, name in scene_pts]) * k
            ours = project_world(project, cam.node, float(fr), Xs, cam.width, cam.height, distort=False)
            fx, fy, cx, cy = hc.intrinsics[i]
            mw = m[j]
            pc = (Xh - mw[:3, 3]) @ mw[:3, :3]
            z = -pc[:, 2]
            uv = np.stack([cx + fx * pc[:, 0] / z, cy - fy * pc[:, 1] / z], 1)
            if (hc.width, hc.height) != (cam.width, cam.height):
                # The file gives this camera no plate size of its own (Maya
                # without an image plane: one scene resolution for every
                # camera). Horizontal film fit: the same view, scaled to the
                # camera's plate width about the image centre.
                sc = cam.width / hc.width
                uv = (uv - [hc.width / 2, hc.height / 2]) * sc + [cam.width / 2, cam.height / 2]
            # Only points that show on the plate (with a half-plate margin for
            # overscan) count: a point beside or behind the camera plane
            # projects to 1e4-1e5 px, where any rounding of the file's numbers
            # (FBX keys are 32-bit floats) turns into pixels nobody sees.
            ok = (np.isfinite(ours[:, 0]) & (z > 0)
                  & (ours[:, 0] > -0.5 * cam.width) & (ours[:, 0] < 1.5 * cam.width)
                  & (ours[:, 1] > -0.5 * cam.height) & (ours[:, 1] < 1.5 * cam.height))
            if ok.any():
                proj_err = max(proj_err, float(np.abs(uv[ok] - ours[ok]).max()))
    return {"channel_error": ch_err, "focal_error": foc_err, "projection_error_px": proj_err,
            "frames": len(snap.frames), "points": npts}
