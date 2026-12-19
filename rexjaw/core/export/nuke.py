"""Nuke script (.nk) with standard nodes plus a lens-distortion plugin node.

Node tree written (left to right):

    Read_plate -> <LD plugin node, undistort>            (plugin route)
    Read_plate + Read_stmap_ud -> STMap_undistort         (STMap route, always)
    Camera (Camera2, animated), one Axis2 per point (object groups as a parent
    Axis2), Scene, ScanlineRender over the undistorted plate,
    ScanlineRender + Read_stmap_rd -> STMap_redistort      (CG back to plate pixels)

The lens-distortion node uses the node class and knob names of the LDPK Nuke
plugin that studios install with LDPK.  Parameter knobs are derived from the
parameter names of our lens model (`rexjaw.core.lens.get_model(name).params`),
never hard-coded.  The class names and the context-knob names come from the
mapping table below; the exported nodes move pixels exactly as RexJaw does
(checked in Nuke by tests/test_phase10_dcc.py); a studio can override any of it
with a JSON profile (ExportOptions.ld_profile).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, Namer, num, nums
from rexjaw.core.export.scene_eval import CameraExport, Snapshot, footage_pattern
from rexjaw.core.export.transforms import euler_filter, matrix_to_euler

# ---------------------------------------------------------------------------
# LDPK Nuke plugin mapping.  Not checked against LDPK sources (third_party/ldpk
# is not in the repo).  Checked on 30 Nov 2026 against the LDPK Nuke plugin
# installed on the build machine (Nuke 15.0v4): all six classes exist and have
# every context knob, the "direction" knob (distort/undistort) and one knob per
# parameter of our models (tests/test_phase10_dcc.py, opt-in).  Since 17 Dec 2026
# the same test also compares the pixels the exported nodes read.
# Our model name -> Nuke node class of the LDPK plugin.
LDPK_NUKE_CLASSES = {
    "classic": "LD_3DE_Classic_LD_Model",
    "radial_standard_deg4": "LD_3DE4_Radial_Standard_Degree_4",
    "radial_fisheye_deg8": "LD_3DE4_Radial_Fisheye_Degree_8",
    "anamorphic_standard_deg4": "LD_3DE4_Anamorphic_Standard_Degree_4",
    "anamorphic_deg6": "LD_3DE4_Anamorphic_Standard_Degree_6",
    "anamorphic_rescaled_deg4": "LD_3DE4_Anamorphic_Rescaled_Degree_4",
}
# Built-in (context) knobs every LDPK node has, in the plugin's units (cm).
LDPK_CONTEXT_KNOBS = {
    "direction": "direction",
    "focal_cm": "tde4_focal_length_cm",
    "focus_cm": "tde4_custom_focus_distance_cm",
    "filmback_w_cm": "tde4_filmback_width_cm",
    "filmback_h_cm": "tde4_filmback_height_cm",
    "center_x_cm": "tde4_lens_center_offset_x_cm",
    "center_y_cm": "tde4_lens_center_offset_y_cm",
    "pixel_aspect": "tde4_pixel_aspect",
}
# ---------------------------------------------------------------------------

# STMap node inputs, in .nk input order (input 0 first).
STMAP_INPUTS = ("src", "stmap")
# ScanlineRender inputs in .nk input order.
SCANLINE_INPUTS = ("bg", "obj/scn", "cam")


def ldpk_knob_name(param: str) -> str:
    """Knob name of an LDPK parameter: runs of non-alphanumerics become "_"."""
    return re.sub(r"[^A-Za-z0-9]+", "_", param).strip("_")


def load_profile(path: str) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _nuke_path(p: str) -> str:
    return p.replace("\\", "/")


def _curve(frames, values) -> str:
    values = np.asarray(values, float)
    if len(values) == 0:
        return "0"
    if np.ptp(values) == 0:
        return num(values[0])
    return "{curve x%d %s}" % (int(frames[0]), nums(values))


def _vec_knob(frames, cols) -> str:
    return "{" + " ".join(_curve(frames, c) for c in cols) + "}"


class _Nk:
    def __init__(self):
        self.out: list[str] = []
        self.x = 0

    def node(self, cls: str, knobs: list[tuple[str, str]], inputs: int = 0, var: str = "",
             x: int | None = None, y: int = 0) -> None:
        self.out.append(f"{cls} {{")
        self.out.append(f" inputs {inputs}")
        for k, v in knobs:
            self.out.append(f" {k} {v}")
        self.out.append(f" xpos {self.x if x is None else x}")
        self.out.append(f" ypos {y}")
        self.out.append("}")
        if var:
            self.out.append(f"set {var} [stack 0]")

    def push(self, var: str) -> None:
        self.out.append(f"push ${var}" if var != "0" else "push 0")


def _q(s: str) -> str:
    return '"' + s.replace("\\", "/").replace('"', '\\"') + '"'


def _lens_node(nk: _Nk, cam: CameraExport, fmt: str, profile: dict, notes: list[str],
               x: int, y: int) -> bool:
    lens = cam.lens
    if lens is None or lens.model == "none":
        notes.append(f"{cam.name}: lens model 'none', no lens-distortion node written")
        return False
    from rexjaw.core import lens as lensmod

    prof = profile.get(lens.model, {})
    cls = prof.get("class") or LDPK_NUKE_CLASSES.get(lens.model)
    if not cls:
        notes.append(f"{cam.name}: no plugin node known for lens model {lens.model!r}; use the STMap route")
        return False
    ctx = dict(LDPK_CONTEXT_KNOBS) | prof.get("context", {})
    knob_map = prof.get("knobs", {})
    model = lensmod.get_model(lens.model)
    names = [p.name for p in model.params] or sorted(lens.distortion)
    frames = cam.out_frames
    params = [lensmod.lens_params(lens, float(f), cam.node) for f in cam.frames]
    knobs = [(ctx["direction"], "undistort")]
    focus = np.array([lens.value("focus_m", float(f)) for f in cam.frames]) * 100.0
    knobs += [
        (ctx["focal_cm"], _vec1(frames, cam.focal / 10.0)),
        (ctx["focus_cm"], _vec1(frames, focus)),
        (ctx["filmback_w_cm"], num(cam.lens_filmback[0] / 10.0)),
        (ctx["filmback_h_cm"], num(cam.lens_filmback[1] / 10.0)),
        (ctx["center_x_cm"], num(lens.center_offset[0] / 10.0)),
        (ctx["center_y_cm"], num(lens.center_offset[1] / 10.0)),
        (ctx["pixel_aspect"], num(cam.pixel_aspect)),
    ]
    for n in names:
        vals = np.array([p.get(n, model.defaults().get(n, 0.0)) for p in params], float)
        knobs.append((knob_map.get(n, ldpk_knob_name(n)), _vec1(frames, vals)))
    knobs.append(("name", f"LD_{_safe(cam.name)}_undistort"))
    knobs.append(("label", _q(f"LDPK {lens.model} (from RexJaw)")))
    nk.node(cls, knobs, inputs=1, x=x, y=y)
    return True


def _vec1(frames, vals) -> str:
    c = _curve(frames, vals)
    return "{" + c + "}" if c.startswith("{curve") else c


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s) or "cam"


def write_nk(snap: Snapshot, path: Path) -> ExportResult:
    notes: list[str] = []
    profile = load_profile(getattr(snap.options, "ld_profile", ""))
    c0 = snap.primary
    fmt = f"{c0.width} {c0.height} 0 0 {c0.width} {c0.height} {num(c0.pixel_aspect)} rexjaw_plate"
    first, last = int(snap.out_frames[0]), int(snap.out_frames[-1])
    nk = _Nk()
    nk.out += ["#! nuke", "version 12.2 v5", f"# {HEADER_NOTE}"]
    nk.out += ["Root {", " inputs 0", f" name {_q(path.as_posix())}", f" first_frame {first}",
               f" last_frame {last}", f" fps {num(snap.fps)}", f" format {_q(fmt)}", "}"]
    names = Namer(prefix="n")
    for ci, cam in enumerate(snap.cameras):
        x0 = ci * 1000
        cname = _safe(cam.name)
        cfmt = f"{cam.width} {cam.height} 0 0 {cam.width} {cam.height} {num(cam.pixel_aspect)} {cname}_plate"
        plate_var = f"N_{cname}_plate"
        shift = int(cam.out_frames[0] - cam.frames[0])
        plate = cam.plate
        read_knobs = [("file", _q(_hash_pattern(cam, plate))), ("format", _q(cfmt)),
                      ("first", str(int(cam.frames[0]))), ("last", str(int(cam.frames[-1]))),
                      ("origfirst", str(int(cam.frames[0]))), ("origlast", str(int(cam.frames[-1]))),
                      ("origset", "true")]
        if shift:
            read_knobs += [("frame_mode", '"start at"'), ("frame", str(int(cam.out_frames[0])))]
        read_knobs.append(("name", f"Read_{cname}_plate"))
        nk.node("Read", read_knobs, 0, plate_var, x=x0, y=0)

        # plugin route
        _lens_node(nk, cam, cfmt, profile, notes, x0, 120)

        # STMap route
        ud_map = snap.options.stmap_path or str(path.parent / "stmap" / f"{cname}_undistort.####.exr")
        rd_map = snap.options.redistort_stmap_path or str(path.parent / "stmap" / f"{cname}_redistort.####.exr")
        nk.node("Read", [("file", _q(ud_map)), ("raw", "true"), ("first", str(int(cam.frames[0]))),
                         ("last", str(int(cam.frames[-1]))), ("on_error", "black"),
                         ("name", f"Read_{cname}_stmap_ud")], 0, f"N_{cname}_stud", x=x0 + 200, y=0)
        _stmap(nk, plate_var, f"N_{cname}_stud", f"STMap_{cname}_undistort", f"N_{cname}_ud", x0 + 100, 240)

        # camera and geometry
        ch = cam.channels
        fr = cam.out_frames
        cam_knobs = [("rot_order", cam.rotation_order),
                     ("translate", _vec_knob(fr, ch[:, :3].T)),
                     ("rotate", _vec_knob(fr, ch[:, 3:].T)),
                     ("focal", _vec1(fr, cam.focal)),
                     ("haperture", num(cam.filmback[0])),
                     ("vaperture", num(cam.filmback[1])),
                     # lens centre offset; window units are half the horizontal aperture
                     ("win_translate", "{%s %s}" % (num(2 * cam.center_mm[0] / cam.filmback[0]),
                                                    num(2 * cam.center_mm[1] * cam.pixel_aspect
                                                        / cam.filmback[0]))),
                     ("name", f"{cname}")]
        nk.node("Camera2", cam_knobs, 0, f"N_{cname}_cam", x=x0 + 400, y=360)

        scene_inputs: list[str] = []
        if ci == 0:
            for g in snap.groups:
                parent_var = "0"
                if g.kind != "camera":
                    order = g.node.rotation_order
                    r = euler_filter(matrix_to_euler(g.matrices[:, :3, :3], order), order)
                    gvar = f"N_grp_{_safe(names(g.name))}"
                    nk.node("Axis2", [("rot_order", order),
                                      ("translate", _vec_knob(snap.out_frames, g.matrices[:, :3, 3].T)),
                                      ("rotate", _vec_knob(snap.out_frames, r.T)),
                                      ("name", f"{gvar[2:]}")], 0, gvar, x=x0 + 600, y=360)
                    parent_var = gvar
                for p in g.points:
                    pv = f"N_pt_{_safe(names(p.name))}"
                    nk.push(parent_var)
                    nk.node("Axis2", [("translate", "{" + nums(p.local) + "}"),
                                      ("name", pv[2:]), ("label", _q(p.name))], 1, pv, x=x0 + 800, y=360)
                    scene_inputs.append(pv)
        nk.push(f"N_{cname}_cam")
        scene_inputs.append(f"N_{cname}_cam")
        for v in scene_inputs[:-1]:
            nk.push(v)
        # Scene pops all its inputs; stack order means the last pushed is input 0.
        nk.node("Scene", [("name", f"Scene_{cname}")], len(scene_inputs), f"N_{cname}_scene",
                x=x0 + 400, y=480)
        # ScanlineRender inputs: 0 = bg (undistorted plate), 1 = obj/scn, 2 = cam
        nk.push(f"N_{cname}_cam")
        nk.push(f"N_{cname}_scene")
        nk.push(f"N_{cname}_ud")
        nk.node("ScanlineRender", [("name", f"Render_{cname}")], 3, f"N_{cname}_render", x=x0 + 100, y=600)
        nk.node("Read", [("file", _q(rd_map)), ("raw", "true"), ("first", str(int(cam.frames[0]))),
                         ("last", str(int(cam.frames[-1]))), ("on_error", "black"),
                         ("name", f"Read_{cname}_stmap_rd")], 0, f"N_{cname}_strd", x=x0 + 300, y=600)
        _stmap(nk, f"N_{cname}_render", f"N_{cname}_strd", f"STMap_{cname}_redistort",
               f"N_{cname}_rd", x0 + 100, 720)
        notes.append(f"{cam.name}: STMap route reads {ud_map} and {rd_map} "
                     "(write them with Render > STMaps or `python -m rexjaw.cli stmap`)")

    nk.out.append("")
    path.write_text("\n".join(nk.out), encoding="utf-8", newline="\n")
    return ExportResult([str(path)], notes)


def _stmap(nk: _Nk, src_var: str, map_var: str, name: str, var: str, x: int, y: int) -> None:
    order = {"src": src_var, "stmap": map_var}
    for inp in reversed(STMAP_INPUTS):   # last pushed becomes input 0
        nk.push(order[inp])
    nk.node("STMap", [("channels", "rgba"), ("uv", "rgb"), ("name", name)], 2, var, x=x, y=y)


def _hash_pattern(cam: CameraExport, plate: str) -> str:
    if plate == cam.node.footage:
        return footage_pattern(cam.node, "hash") or plate
    return plate


register_format(ExportFormat(
    "nuke", "Nuke script (.nk)", ".nk", "", write_nk,
    "Camera, Read, LDPK lens-distortion node, STMap undistort/redistort, points as Axis nodes."))


def write_ld_node(snap: Snapshot, path: Path) -> ExportResult:
    """Export Nuke LD_3DE4 Lens Distortion Node: only the lens-distortion
    plugin node of the first camera (undistort; switch its direction knob to
    redistort), to paste into a script."""
    notes: list[str] = []
    profile = load_profile(getattr(snap.options, "ld_profile", ""))
    c0 = snap.primary
    fmt = f"{c0.width} {c0.height} 0 0 {c0.width} {c0.height} {num(c0.pixel_aspect)} rexjaw_plate"
    nk = _Nk()
    nk.out += ["#! nuke", "version 12.2 v5", f"# {HEADER_NOTE}"]
    wrote = _lens_node(nk, c0, fmt, profile, notes, 0, 0)
    if not wrote:
        nk.out += [f"# {n}" for n in notes]      # nothing to paste: the file says why
    nk.out = [" inputs 0" if line == " inputs 1" else line for line in nk.out]     # pasted on its own
    path.write_text("\n".join(nk.out) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], notes + ([f"{c0.name}: lens-distortion node"] if wrote else []))


register_format(ExportFormat(
    "nuke_ld", "Nuke lens-distortion node", ".nk", "", write_ld_node,
    "The LDPK plugin node of the camera's lens (undistort), nothing else."))
