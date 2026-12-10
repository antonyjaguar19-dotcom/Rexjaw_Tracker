"""The File > Export / Import entries of 3DE's logo menu that RexJaw writes
and reads itself (no Qt):

* Flame 2D tracks: one text file per point, "frame x y" in Flame's
  coordinates (pixels, origin bottom-left);
* Convergence distance: per frame, the distance from the stereo rig's middle
  to where the two cameras' view axes meet (0 when parallel);
* Flame Matchbox lens distortion: a Matchbox GLSL shader that warps its
  first input through an STMap (second input), the STMap written with it;
* After Effects mesh warp: an ExtendScript applying the lens distortion with
  the Displacement Map effect, the displacement map written with it;
* Kuper: motion control text (frame, X, Y, Z, Pan, Tilt, Roll, Focal) for
  the camera, read back by Import Kuper;
* Matrix: the distortion grid matrix (core/lens/matrix.py) as text, read
  back by Import Matrix;
* Nuke CornerPin2D stereo stabilizing: a CornerPin2D node per secondary
  camera turning it parallel to its primary (rotation-only homography);
* Nuke rolling shutter & distortion: a per-frame STMap sequence removing the
  lens distortion and the rolling shutter, plus an .nk that applies it;
* Lens metadata (3ality, Zeiss eXtended Data): a CSV / JSON table with a
  frame column; columns matched by name become camera / lens curves;
* STMap sequence: the lens model fitted to each frame's STMap (animated
  distortion);
* USD (.usda text): cameras with transform and focal length samples;
* Fast buffer compression file: the camera's frames, 8-bit, at a proxy
  size, in one compressed file (numpy .npz);
* Merge: a 3DEqualizer scene for RexJaw (.3de.json) added to the project.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from rexjaw.core.geometry import xform
from rexjaw.core.solve import transforms as T


# ------------------------------------------------------------------ 2D tracks


def write_flame_tracks(project, cam, points, folder) -> list[str]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    h = xform.plate_size(project, cam)[1]
    out = []
    for p in points:
        t = p.tracks.get(cam.id)
        if t is None or not len(t.frames):
            continue
        name = re.sub(r"[^\w.-]+", "_", p.name or p.id)
        path = folder / f"{name}.ascii"
        lines = [f"# RexJaw Flame 2D track: {p.name}", f"# camera {cam.name}", "# frame x y (pixels, origin bottom-left)"]
        lines += [f"{int(f)} {x:.4f} {h - y:.4f}" for f, (x, y), v in zip(t.frames, t.xy, t.valid) if v]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out.append(str(path))
    return out


# ------------------------------------------------------------------ stereo


def convergence(project, cam, frames) -> np.ndarray:
    partner = project.try_find(cam.stereo_partner_id) if cam.stereo_partner_id else None
    if partner is None:
        raise ValueError(f"{cam.name} has no stereo partner camera")
    out = []
    for f in frames:
        A, B = T.camera_to_world(cam, float(f)), T.camera_to_world(partner, float(f))
        o1, d1 = A[:3, 3], -A[:3, 2]
        o2, d2 = B[:3, 3], -B[:3, 2]
        n = np.cross(d1, d2)
        if np.linalg.norm(n) < 1e-9:
            out.append(0.0)
            continue
        w = o1 - o2
        a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
        den = a * c - b * b
        s, t = (b * e - c * d) / den, (a * e - b * d) / den
        X = 0.5 * ((o1 + s * d1) + (o2 + t * d2))
        out.append(float(np.linalg.norm(X - 0.5 * (o1 + o2))) if s > 0 and t > 0 else 0.0)
    return np.array(out)


def write_convergence(project, cam, path) -> str:
    fr = xform.frames_of([cam])
    if not len(fr):
        raise ValueError("the camera has no path (calc first)")
    d = convergence(project, cam, fr)
    lines = [f"# RexJaw convergence distance ({project.units}), camera {cam.name}", "# frame distance (0: parallel)"]
    lines += [f"{int(f)} {v:.6f}" for f, v in zip(fr, d)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _lens_state(project, cam, frame: float):
    from rexjaw.core import lens as L

    lens = xform.lens_of(project, cam)
    if lens is None:
        raise ValueError("the camera has no lens")
    w, h = xform.plate_size(project, cam)
    return L.get_model(lens.model), L.lens_params(lens, frame, cam), L.lens_context(cam, lens, frame, w, h)


def stabilize_homography(project, cam, partner, frame: float) -> np.ndarray:
    """3x3 (plate px, y down) turning `partner`'s image parallel to `cam`."""
    vA = xform.camera_view(project, cam, frame)
    vB = xform.camera_view(project, partner, frame)
    RA, RB = vA.cam2world[:3, :3], vB.cam2world[:3, :3]
    R = RA.T @ RB                                     # B camera axes in A's
    F = np.diag([1.0, -1.0, -1.0])
    K = np.array([[vB.fx, 0, vB.cx], [0, vB.fy, vB.cy], [0, 0, 1]])
    return K @ (F @ R @ F) @ np.linalg.inv(K)


def write_nuke_cornerpin_stereo(project, cam, path) -> str:
    partner = project.try_find(cam.stereo_partner_id) if cam.stereo_partner_id else None
    if partner is None:
        raise ValueError(f"{cam.name} has no stereo partner camera")
    fr = xform.frames_of([partner]) if len(xform.frames_of([partner])) else xform.frames_of([cam])
    w, h = xform.plate_size(project, partner)
    corners = np.array([[0, h], [w, h], [w, 0], [0, 0]], float)      # 1..4: bottom-left, bottom-right, ...
    to = {k: [] for k in range(4)}
    for f in fr:
        H = stabilize_homography(project, cam, partner, float(f))
        P = np.c_[corners, np.ones(4)] @ H.T
        P = P[:, :2] / P[:, 2:]
        for k in range(4):
            to[k].append((int(f), P[k, 0], h - P[k, 1]))

    def curve(k, j):
        return "{curve " + " ".join(f"x{f} {row[j + 1]:.4f}" for row in to[k] for f in [row[0]]) + "}"

    knobs = []
    for k in range(4):
        knobs.append(f" to{k + 1} {{{curve(k, 0)} {curve(k, 1)}}}")
        knobs.append(f" from{k + 1} {{{corners[k, 0]:.1f} {h - corners[k, 1]:.1f}}}")
    text = "# RexJaw: Nuke CornerPin2D stereo stabilizing\nCornerPin2D {\n" + "\n".join(knobs) + \
           f"\n name RexJaw_StereoStab_{re.sub(r'[^A-Za-z0-9]+', '_', partner.name)}\n}}\n"
    Path(path).write_text(text, encoding="utf-8")
    return str(path)


# ------------------------------------------------------------------ distortion


def write_flame_matchbox(project, cam, folder, frame: float) -> list[str]:
    from rexjaw.core.lens import stmap as SM

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model, p, ctx = _lens_state(project, cam, frame)
    st = SM.undistort_stmap(model, p, ctx)
    sm = SM.write_stmap(folder / f"{cam.name}_undistort_stmap.exr", st)
    name = "RexJawLensDistortion"
    glsl = folder / f"{name}.glsl"
    glsl.write_text("""// RexJaw lens distortion Matchbox: input 1 the plate, input 2 the STMap written with it
uniform sampler2D input1;
uniform sampler2D input2;
uniform float adsk_result_w, adsk_result_h;
void main(void) {
    vec2 uv = gl_FragCoord.xy / vec2(adsk_result_w, adsk_result_h);
    vec2 st = texture2D(input2, uv).rg;
    gl_FragColor = texture2D(input1, st);
}
""", encoding="utf-8")
    xml = folder / f"{name}.xml"
    xml.write_text(f"""<ShaderNodePreset SupportsAdaptiveDegradation="False" Description="RexJaw lens distortion through an STMap" Name="{name}">
   <Shader OutputBitDepth="Output" Index="1">
      <Uniform Index="0" NoInput="Error" Tooltip="Plate" DisplayName="Front" Mipmaps="False" GL_TEXTURE_WRAP_T="GL_CLAMP_TO_EDGE" GL_TEXTURE_WRAP_S="GL_CLAMP_TO_EDGE" GL_TEXTURE_MAG_FILTER="GL_LINEAR" GL_TEXTURE_MIN_FILTER="GL_LINEAR" Type="sampler2D" Name="input1"></Uniform>
      <Uniform Index="1" NoInput="Error" Tooltip="STMap" DisplayName="STMap" Mipmaps="False" GL_TEXTURE_WRAP_T="GL_CLAMP_TO_EDGE" GL_TEXTURE_WRAP_S="GL_CLAMP_TO_EDGE" GL_TEXTURE_MAG_FILTER="GL_NEAREST" GL_TEXTURE_MIN_FILTER="GL_NEAREST" Type="sampler2D" Name="input2"></Uniform>
   </Shader>
   <Page Name="RexJaw" Page="0"><Col Name="Lens" Col="0" Page="0"></Col></Page>
</ShaderNodePreset>
""", encoding="utf-8")
    return [str(glsl), str(xml), str(sm)]


def write_ae_mesh_warp(project, cam, folder, frame: float) -> list[str]:
    from rexjaw.core import image_io
    from rexjaw.core.lens import stmap as SM

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model, p, ctx = _lens_state(project, cam, frame)
    st = SM.undistort_stmap(model, p, ctx)
    h, w = st.shape[:2]
    gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    sx, sy = st[..., 0] * w, (1.0 - st[..., 1]) * h            # source pixel (y down)
    dx, dy = sx - gx, sy - gy
    m = float(max(np.abs(dx).max(), np.abs(dy).max(), 1e-3))
    disp = np.zeros((h, w, 4), np.float32)
    disp[..., 0] = 0.5 + dx / (2 * m)
    disp[..., 1] = 0.5 + dy / (2 * m)
    disp[..., 3] = 1.0
    img = folder / f"{cam.name}_displacement.tif"
    image_io.write(str(img), disp, half=False)
    jsx = folder / f"{cam.name}_lens_distortion.jsx"
    jsx.write_text(f"""// RexJaw: lens distortion for After Effects (Displacement Map effect)
// Select the plate layer, then run File > Scripts > Run Script File.
(function () {{
var comp = app.project.activeItem;
if (!(comp instanceof CompItem) || comp.selectedLayers.length < 1) {{ alert("Select the plate layer first."); return; }}
app.beginUndoGroup("RexJaw lens distortion");
var layer = comp.selectedLayers[0];
var item = app.project.importFile(new ImportOptions(File("{str(img).replace(chr(92), '/')}")));
var map = comp.layers.add(item); map.enabled = false; map.moveToEnd();
var fx = layer.property("ADBE Effect Parade").addProperty("ADBE Displacement Map");
fx.property(1).setValue(map.index);
fx.property(2).setValue(1);   // use for horizontal displacement: red
fx.property(3).setValue({m * 2:.6f} * 100 / 100);
fx.property(4).setValue(2);   // use for vertical displacement: green
fx.property(5).setValue({m * 2:.6f} * 100 / 100);
app.endUndoGroup();
}})();
""", encoding="utf-8")
    return [str(jsx), str(img)]


def write_rs_distortion_stmaps(project, cam, folder) -> list[str]:
    """Per frame STMap removing lens distortion and rolling shutter, plus an .nk."""
    from rexjaw.core.geometry import rs_warp
    from rexjaw.core.lens import stmap as SM

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w, h = xform.plate_size(project, cam)
    out = []
    first, last = int(cam.first_frame), int(cam.last_frame)
    for f in range(first, last + 1):
        model, p, ctx = _lens_state(project, cam, float(f))
        st = SM.undistort_stmap(model, p, ctx)                  # undistorted pixel -> distorted plate (0..1)
        if rs_warp.active(cam):
            sx, sy = st[..., 0] * w, (1.0 - st[..., 1]) * h
            P = np.stack([sx.ravel(), sy.ravel()], 1)
            G = rs_warp.plate_of_global(project, cam, float(f), P)
            st = np.stack([G[:, 0] / w, 1.0 - G[:, 1] / h], 1).reshape(st.shape[:2] + (2,)).astype(np.float32)
        out.append(str(SM.write_stmap(folder / f"{cam.name}_rs_ld.{f:04d}.exr", st)))
    pat = str(folder / f"{cam.name}_rs_ld.####.exr").replace("\\", "/")
    nk = folder / f"{cam.name}_rs_ld.nk"
    nk.write_text(f"""# RexJaw: rolling shutter and lens distortion removal (STMap sequence)
Read {{
 file "{pat}"
 first {first}
 last {last}
 name RexJaw_RS_LD_map
}}
STMap {{
 inputs 2
 channels rgba
 uv rgb
 name RexJaw_RS_LD
}}
""", encoding="utf-8")
    return [str(nk)] + out


# ------------------------------------------------------------------ matrix


def write_matrix(project, cam, path) -> str:
    from rexjaw.core.lens import matrix as MX

    frames = MX.all_matrices(project).get(cam.id, {}).get("frames", {})
    if not frames:
        raise ValueError("the camera has no distortion grid matrix")
    lines = ["# RexJaw distortion matrix 1", f"# camera {cam.name}", "# frame cols rows",
             "# then per point: col row x y status enabled (pixels, origin top-left)"]
    for f in sorted(frames, key=int):
        m = frames[f]
        lines.append(f"frame {int(f)} {m['cols']} {m['rows']}")
        for k, (xy, st, en) in enumerate(zip(m["pts"], m["status"], m["enabled"])):
            lines.append(f"{k % m['cols']} {k // m['cols']} {xy[0]:.4f} {xy[1]:.4f} {st} {int(bool(en))}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def read_matrix(path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    cur = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "frame":
            cur = {"cols": int(parts[2]), "rows": int(parts[3]), "pts": [], "status": [], "enabled": []}
            out[int(parts[1])] = cur
        elif cur is not None and len(parts) >= 6:
            cur["pts"].append([float(parts[2]), float(parts[3])])
            cur["status"].append(parts[4])
            cur["enabled"].append(bool(int(parts[5])))
    return out


# ------------------------------------------------------------------ Kuper

KUPER_COLS = ("frame", "x", "y", "z", "pan", "tilt", "roll", "focal")


def write_kuper(project, cam, path) -> str:
    fr = xform.frames_of([cam])
    if not len(fr):
        raise ValueError("the camera has no path (calc first)")
    lens = xform.lens_of(project, cam)
    lines = [f"# RexJaw Kuper motion control ({project.units}, degrees)", "# " + " ".join(KUPER_COLS)]
    for f in fr:
        M = T.camera_to_world(cam, float(f))
        fwd = -M[:3, 2]
        pan = math.degrees(math.atan2(-fwd[0], -fwd[2]))
        tilt = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
        up0 = np.array([0.0, 1.0, 0.0])
        right0 = np.cross(fwd, up0)
        right0 /= max(np.linalg.norm(right0), 1e-12)
        roll = math.degrees(math.atan2(float(M[:3, 0] @ np.cross(right0, fwd)), float(M[:3, 0] @ right0)))
        x, y, z = M[:3, 3]
        lines.append(f"{int(f)} {x:.5f} {y:.5f} {z:.5f} {pan:.5f} {tilt:.5f} {roll:.5f} "
                     f"{xform.focal_mm(cam, lens, float(f)):.4f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def kuper_matrix(pan: float, tilt: float, roll: float, pos) -> np.ndarray:
    p, t, r = (math.radians(v) for v in (pan, tilt, roll))
    fwd = np.array([-math.sin(p) * math.cos(t), math.sin(t), -math.cos(p) * math.cos(t)])
    right0 = np.cross(fwd, [0.0, 1.0, 0.0])
    right0 /= max(np.linalg.norm(right0), 1e-12)
    up0 = np.cross(right0, fwd)
    right = math.cos(r) * right0 + math.sin(r) * up0
    up = np.cross(right, fwd)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, -fwd, pos
    return M


def read_table(path) -> tuple[list[str], np.ndarray]:
    """Header names (lower case) and rows of a whitespace, comma or tab table;
    a JSON list of objects works too."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if text.lstrip().startswith(("[", "{")):
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("frames", [])
        names = sorted({k for r in rows for k in r})
        arr = np.array([[float(r.get(k, np.nan)) if _isnum(r.get(k)) else np.nan for k in names] for r in rows])
        return [n.lower() for n in names], arr
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = None
    rows = []
    for ln in lines:
        if ln.lstrip().startswith("#"):
            cand = ln.lstrip("# ").strip()
            if not rows and cand and not _isnum(cand.split()[0]):
                header = cand                         # the last comment line before the data
            continue
        if header is None and not _isnum(re.split(r"[,\t; ]+", ln.strip())[0]):
            header = ln
            continue
        rows.append(ln)
    delim = "," if (header or "").count(",") or (rows and rows[0].count(",")) else None
    split = (lambda s: next(csv.reader([s]))) if delim else (lambda s: s.split())
    ncol = len(split(rows[0])) if rows else 0
    names = [n.strip().lower() for n in split(header)] if header else []
    if len(names) != ncol:
        names = [f"c{k}" for k in range(ncol)]
    arr = np.array([[float(v) if _isnum(v) else np.nan for v in split(r)][:len(names)] for r in rows], float)
    return names, arr


def _isnum(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def kuper_commands(project, cam, path) -> tuple[list, int]:
    from rexjaw.core.geometry import lineup_pose as LP
    from rexjaw.core.scene import Curve
    from rexjaw.core.commands import SetCurve

    names, A = read_table(path)
    idx = {n: names.index(n) for n in KUPER_COLS if n in names}
    if len(idx) < 7:
        idx = {n: k for k, n in enumerate(KUPER_COLS[:A.shape[1]])}
    fr = A[:, idx["frame"]].astype(int)
    rows, prev = [], None
    for r in A:
        M = kuper_matrix(r[idx["pan"]], r[idx["tilt"]], r[idx["roll"]], [r[idx["x"]], r[idx["y"]], r[idx["z"]]])
        prev = T.channels_from_transform(M, cam.rotation_order, prev)
        rows.append(prev)
    cmds = LP._channel_commands(cam, fr, np.array(rows))
    if "focal" in idx and np.all(np.isfinite(A[:, idx["focal"]])):
        cmds.append(SetCurve(cam.id, "focal", Curve(fr, A[:, idx["focal"]])))
    return cmds, len(fr)


# ------------------------------------------------------------------ metadata

META_MATCH = {"focal": ("focal", "zoom", "focal_length", "focallength", "lens_focal"),
              "focus": ("focus", "focus_distance", "focusdistance"),
              "interocular": ("interaxial", "interocular", "ia", "io"),
              "convergence": ("convergence", "conv")}


def metadata_commands(project, cam, path, focus_unit_m: float = 1.0) -> tuple[list, list[str]]:
    """3ality / Zeiss eXtended Data metadata: columns named like the keys of
    META_MATCH become the camera's focal / interocular / convergence curves and
    the lens's focus curve (metres, times focus_unit_m)."""
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.scene import Curve

    names, A = read_table(path)
    fcol = next((k for k, n in enumerate(names) if n in ("frame", "frames", "frame_number", "framenumber")), None)
    fr = A[:, fcol].astype(int) if fcol is not None else np.arange(int(cam.first_frame),
                                                                   int(cam.first_frame) + len(A))
    lens = xform.lens_of(project, cam)
    cmds, used = [], []
    for key, aliases in META_MATCH.items():
        k = next((i for i, n in enumerate(names) if re.sub(r"[^a-z_]", "", n.split("(")[0].strip()) in aliases
                  or any(n.startswith(a + " ") or n.startswith(a + "(") for a in aliases)), None)
        if k is None:
            continue
        v = A[:, k]
        ok = np.isfinite(v)
        if not ok.any():
            continue
        if key == "focus":
            if lens is None:
                continue
            cmds.append(SetCurve(lens.id, "focus_m", Curve(fr[ok], v[ok] * focus_unit_m)))
        else:
            cmds.append(SetCurve(cam.id, key, Curve(fr[ok], v[ok])))
        used.append(names[k])
    return cmds, used


def stmap_sequence_commands(project, cam, paths) -> tuple[list, list[float]]:
    """Import Distortion from STMap Sequence: the lens model fitted to each
    frame's STMap (file names end in the frame number) and keyed."""
    from rexjaw.core import lens as L
    from rexjaw.core.commands import SetCurve
    from rexjaw.core.lens import stmap as SM
    from rexjaw.core.scene import Curve
    from rexjaw.core.lens import tools as LT

    lens = xform.lens_of(project, cam)
    if lens is None or lens.model in ("", "none"):
        raise ValueError("give the camera's lens a distortion model first")
    model = L.get_model(lens.model)
    w, h = xform.plate_size(project, cam)
    errs = []
    keys: dict[str, dict[int, float]] = {q.name: {} for q in model.params}
    for p in sorted(paths):
        m = re.search(r"(\d+)\D*$", Path(p).stem + ".")
        if m is None:
            continue
        f = int(m.group(1))
        st = SM.read_stmap(p)
        sh, sw = st.shape[:2]

        def target(U, st=st, sw=sw, sh=sh):
            x = np.clip(U[:, 0] / w * sw - 0.5, 0, sw - 1)
            y = np.clip(U[:, 1] / h * sh - 0.5, 0, sh - 1)
            s = SM.sample_bilinear(st, x, y)
            return np.stack([s[..., 0] * w, (1.0 - s[..., 1]) * h], -1)

        ctx = L.lens_context(cam, lens, float(f), w, h)
        params, rms = LT.fit(model, target, ctx, start=L.lens_params(lens, float(f), cam))
        errs.append(rms)
        for name in keys:
            keys[name][f] = float(params[name])
    cmds = []
    for name, d in keys.items():
        if d:
            fr = sorted(d)
            cmds.append(SetCurve(lens.id, f"dist:{name}", Curve(np.array(fr), np.array([d[k] for k in fr]))))
    return cmds, errs


# ------------------------------------------------------------------ USD (text)


def read_usda_cameras(path) -> list[dict]:
    """Cameras of a .usda text file: name, {time: 4x4 (row vectors)},
    {time: focal mm}, horizontal aperture mm, metres per unit."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if not text.startswith("#usda"):
        raise ValueError("only text USD (.usda) can be read; save the file as .usda first")
    mpu = re.search(r"metersPerUnit\s*=\s*([\d.eE+-]+)", text)
    mpu = float(mpu.group(1)) if mpu else 0.01
    out = []
    for m in re.finditer(r'def Camera "([^"]+)"', text):
        start = text.index("{", m.end())
        depth, i = 0, start
        while i < len(text):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                break
            i += 1
        body = text[start:i]
        cam = {"name": m.group(1), "xforms": {}, "focal": {}, "aperture": 36.0, "mpu": mpu}
        nums = r"\(\s*\(([^()]*)\)\s*,\s*\(([^()]*)\)\s*,\s*\(([^()]*)\)\s*,\s*\(([^()]*)\)\s*\)"
        ts = re.search(r"xformOp:transform\.timeSamples\s*=\s*\{(.*?)\n\s*\}", body, re.S)
        if ts:
            for t, *rows in re.findall(r"([\d.eE+-]+)\s*:\s*" + nums, ts.group(1)):
                cam["xforms"][float(t)] = np.array([[float(v) for v in r.split(",")] for r in rows])
        else:
            st = re.search(r"xformOp:transform\s*=\s*" + nums, body)
            if st:
                cam["xforms"][0.0] = np.array([[float(v) for v in r.split(",")] for r in st.groups()])
        fs = re.search(r"focalLength\.timeSamples\s*=\s*\{(.*?)\}", body, re.S)
        if fs:
            cam["focal"] = {float(a): float(b) for a, b in re.findall(r"([\d.eE+-]+)\s*:\s*([\d.eE+-]+)", fs.group(1))}
        else:
            f1 = re.search(r"focalLength\s*=\s*([\d.eE+-]+)", body)
            if f1:
                cam["focal"] = {0.0: float(f1.group(1))}
        ap = re.search(r"horizontalAperture\s*=\s*([\d.eE+-]+)", body)
        if ap:
            cam["aperture"] = float(ap.group(1))
        out.append(cam)
    return out


def usd_import_commands(project, path) -> tuple[list, list]:
    from rexjaw.core.commands import AddNode, SetCurve
    from rexjaw.core.geometry.lineup_pose import _channel_commands
    from rexjaw.core.export.transforms import unit_factor
    from rexjaw.core.scene import Camera, Curve

    cams = read_usda_cameras(path)
    if not cams:
        raise ValueError("no camera in the file")
    cmds, made = [], []
    for c in cams:
        node = Camera(name=project.unique_name("camera", c["name"]))
        node.filmback = (float(c["aperture"]), float(node.filmback[1]))
        cmds.append(AddNode(node))
        s = c["mpu"] / unit_factor(project.units, "m") if project.units else 1.0
        times = sorted(c["xforms"])
        if times:
            rows, prev = [], None
            for t in times:
                M = c["xforms"][t].T.copy()                 # USD rows are vectors: transpose
                M[:3, 3] *= s
                M[:3, :3] /= np.linalg.norm(M[:3, :3], axis=0, keepdims=True)
                prev = T.channels_from_transform(M, node.rotation_order, prev)
                rows.append(prev)
            cmds += _channel_commands(node, np.array(times).round().astype(int), np.array(rows))
        if c["focal"]:
            ft = sorted(c["focal"])
            cmds.append(SetCurve(node.id, "focal", Curve(np.array(ft).round().astype(int),
                                                         np.array([c["focal"][t] for t in ft]))))
        made.append(node)
    return cmds, made


# ------------------------------------------------------------------ cache


def write_fast_buffer(frames_iter, path, proxy: int = 2) -> int:
    """Frames (h, w, c) float to one compressed .npz of 8-bit images."""
    arrays = {}
    for f, img in frames_iter:
        a = np.asarray(img, np.float32)[::proxy, ::proxy, :3]
        arrays[f"f{int(f)}"] = (np.clip(a, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    if not arrays:
        raise ValueError("no frames")
    np.savez_compressed(path, **arrays)
    return len(arrays)


# ------------------------------------------------------------------ merge


def merge_commands(project, other) -> list:
    """Every lens, camera, point group, 3D model and constraint of `other`
    added to `project` (names made unique)."""
    from rexjaw.core.commands import AddNode

    cmds = []
    for kind, nodes in (("lens", other.lenses), ("camera", other.cameras), ("group", other.groups),
                        ("mesh", other.meshes), ("constraint", getattr(other, "constraints", []))):
        for n in nodes:
            n.name = project.unique_name(kind, n.name)
            cmds.append(AddNode(n))
    return cmds
