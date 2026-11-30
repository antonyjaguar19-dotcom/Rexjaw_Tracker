"""Command-line batch mode.  Needs no display: nothing here imports Qt.

    python -m rexjaw.cli <command> [options]

Commands:
    formats                         list export formats
    demo OUT.rjt                    write a solved synthetic shot (with an EXR plate)
    info PROJECT [--json]           cameras, lenses, groups, points, solve state
    solve PROJECT [--out P]         solve and save (in place unless --out)
    render-ud PROJECT --out PAT     undistorted plate frames (#### in PAT)
    render KIND PROJECT --out PAT   redistort | overlay | playblast | ud
    stmap PROJECT --out FOLDER      undistort/redistort STMap EXRs
    export PROJECT --format F --out PATH [--verify]
    run SCRIPT [PROJECT] [--save]   run a Python script with `session` in scope

Exit codes: 0 success, 1 failure, 2 bad arguments, 3 feature not available,
4 project cannot be opened, 5 verification failed, 130 cancelled (Ctrl+C).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_UNAVAILABLE, EXIT_PROJECT, EXIT_VERIFY, EXIT_CANCEL = 0, 1, 2, 3, 4, 5, 130


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_FAIL):
        super().__init__(msg)
        self.code = code


def _frames(text: str | None) -> tuple[int | None, int | None]:
    if not text:
        return None, None
    a, _, b = text.partition("-") if not text.startswith("-") else ("", "", "")
    if not a:
        raise CliError(f"--frames wants FIRST-LAST or FRAME, got {text!r}", EXIT_USAGE)
    return int(a), int(b or a)


def _open(path: str):
    from rexjaw.api import Session

    s = Session()
    try:
        s.open(path)
    except Exception as exc:
        raise CliError(f"cannot open project {path}: {exc}", EXIT_PROJECT) from exc
    return s


def _progress(quiet: bool):
    last = [0.0]

    def fn(frac, text):
        now = time.time()
        if not quiet and (now - last[0] > 0.5 or frac >= 1.0):
            print(f"  {100 * frac:5.1f}%  {text}", flush=True)
            last[0] = now
    return fn


# ----------------------------------------------------------------- commands


def cmd_formats(a) -> int:
    from rexjaw.core.export import formats

    for f in formats():
        print(f"{f.name:10s} {f.extension:10s} {f.label}  - {f.description}")
    return EXIT_OK


def cmd_demo(a) -> int:
    from rexjaw.core.export.demo import solved_shot

    w, h = (int(x) for x in a.size.lower().split("x"))
    dist = {}
    for kv in a.distortion or []:
        k, _, v = kv.partition("=")
        dist[k] = float(v)
    out = Path(a.out)
    s = solved_shot(out.parent, n_frames=a.frames, width=w, height=h, lens_model=a.lens_model, distortion=dist)
    if out.name != "shot.rjt":
        s.save(out)
    print(f"wrote {out} ({a.frames} frames, {w}x{h}, plate in {out.parent / 'plate'})")
    return EXIT_OK


def project_info(project) -> dict:
    from rexjaw.core.geometry.xform import plate_size

    return {
        "name": project.name, "units": project.units,
        "lenses": [{"name": l.name, "model": l.model, "focal_mm": l.focal_mm} for l in project.lenses],
        "cameras": [{"name": c.name, "id": c.id, "frames": [c.first_frame, c.last_frame], "fps": c.fps,
                     "plate": list(plate_size(project, c)), "footage": c.footage,
                     "solved": all(ch in c.curves for ch in ("tx", "ty", "tz", "rx", "ry", "rz"))}
                    for c in project.cameras],
        "groups": [{"name": g.name, "kind": g.kind, "points": len(g.points),
                    "solved_points": sum(p.solved for p in g.points)} for g in project.groups],
        "meshes": [m.name for m in project.meshes],
    }


def cmd_info(a) -> int:
    s = _open(a.project)
    d = project_info(s.project)
    if a.json:
        print(json.dumps(d, indent=2))
        return EXIT_OK
    print(f"{d['name']}  (units {d['units']})")
    for c in d["cameras"]:
        print(f"  camera {c['name']}: frames {c['frames'][0]}-{c['frames'][1]} @ {c['fps']:g} fps, "
              f"{c['plate'][0]}x{c['plate'][1]}, {'solved' if c['solved'] else 'not solved'}")
    for l in d["lenses"]:
        print(f"  lens {l['name']}: {l['model']}, {l['focal_mm']:g} mm")
    for g in d["groups"]:
        print(f"  {g['kind']} group {g['name']}: {g['solved_points']}/{g['points']} points solved")
    return EXIT_OK


def distortion_names(values) -> list[str]:
    """--distortion values -> parameter names. Names contain spaces
    ("Quartic Distortion - Degree 4"), so several in one value are separated
    by commas or semicolons; the option can also be repeated."""
    import re

    out: list[str] = []
    for v in values or []:
        out += [" ".join(n.split()) for n in re.split(r"[,;]", v) if n.strip()]
    return list(dict.fromkeys(out))


def cmd_solve(a) -> int:
    try:
        from rexjaw.core.solve import SolveCancelled, SolveOptions, solve
    except ImportError as exc:
        raise CliError(f"the solver is not available in this build: {exc}", EXIT_UNAVAILABLE) from exc
    s = _open(a.project)
    first, last = _frames(a.frames)
    opts = SolveOptions(mode=a.mode, solve_focal=a.solve_focal, refine=a.refine,
                        frame_range=(first, last) if first is not None else None,
                        animated_focal=a.animated_focal, solve_rolling_shutter=a.rolling_shutter,
                        solve_lens_center=a.lens_center, solve_stereo=a.stereo, solve_points=not a.no_points,
                        solve_distortion=distortion_names(a.distortion), robust_loss=a.loss,
                        max_iterations=a.max_iterations, focal_smoothness=a.zoom_smoothness)
    try:
        res = solve(s.project, opts, progress=_progress(a.quiet))
    except SolveCancelled:
        return EXIT_CANCEL
    s.batch("Solve", res.commands())
    out = s.save(a.out or a.project)
    print(f"solved: {res.report.summary()}")
    for m in res.report.messages:
        print(f"  {m}")
    # Warnings go to stderr in full, so batch logs show them (QA N2: the zoom
    # "cannot be trusted" warning was only counted, never printed).
    for w in res.report.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"saved {out}")
    if a.max_error is not None and res.report.average_px > a.max_error:
        print(f"average error {res.report.average_px:.3f} px is above --max-error {a.max_error}")
        return EXIT_VERIFY
    if a.fail_on_warning and res.report.warnings:
        print(f"{len(res.report.warnings)} solver warning(s) and --fail-on-warning is set", file=sys.stderr)
        return EXIT_VERIFY
    return EXIT_OK


def _render(kind: str, a) -> int:
    from rexjaw.core.render.jobs import Cancelled, RenderSettings, make_job

    s = _open(a.project)
    first, last = _frames(a.frames)
    rs = RenderSettings(output=a.out, camera_id=a.camera or "", first=first, last=last,
                        filter=getattr(a, "filter", "bilinear"), overscan=not getattr(a, "no_overscan", False),
                        half=not getattr(a, "float", False), input=getattr(a, "input", "") or "",
                        movie=getattr(a, "movie", False), shot_name=getattr(a, "shot", "") or "")
    if kind == "stmap":
        rs.stmap_base = a.base or ""
        rs.stmap_undistort = not a.no_undistort
        rs.stmap_redistort = not a.no_redistort
    try:
        job = make_job(kind, s.project, rs)
    except ValueError as exc:
        raise CliError(str(exc), EXIT_USAGE) from exc
    print(job.title)
    try:
        res = job.run(progress=_progress(a.quiet))
    except Cancelled:
        return EXIT_CANCEL
    print(f"wrote {len(res.files)} file(s)")
    for n in res.notes:
        print(f"  {n}")
    return EXIT_OK


def cmd_render_ud(a) -> int:
    return _render("ud", a)


def cmd_render(a) -> int:
    return _render(a.kind, a)


def cmd_stmap(a) -> int:
    return _render("stmap", a)


def cmd_export(a) -> int:
    from rexjaw.core.export import ExportOptions, export_scene, get_format

    try:
        get_format(a.format)
    except ValueError as exc:
        raise CliError(str(exc), EXIT_USAGE) from exc
    s = _open(a.project)
    first, last = _frames(a.frames)
    w, h = (int(x) for x in a.resolution.lower().split("x")) if a.resolution else (0, 0)
    opts = ExportOptions(camera_ids=a.camera or [], first=first, last=last, frame_shift=a.shift,
                         units=a.units or "", scale=a.scale, plate_path=a.plate or "",
                         resolution=(w, h) if w else None, solved_only=a.solved_only,
                         include_meshes=not a.no_meshes, stmap_path=a.stmap or "",
                         ld_profile=a.ld_profile or "", shot_name=Path(a.project).stem)
    res = export_scene(s.project, a.format, a.out, opts)
    for f in res.files:
        print(f"wrote {f}")
    for n in res.notes:
        print(f"  {n}")
    if a.verify:
        from rexjaw.core.export.readback import verify

        if a.format not in ("maya", "nuke", "fbx", "blender"):
            raise CliError(f"--verify supports maya, nuke, fbx and blender, not {a.format}", EXIT_USAGE)
        v = verify(s.project, a.format, res.files[0], opts)
        print(f"verify: channels {v['channel_error']:.2e}, focal {v['focal_error']:.2e} mm, "
              f"projection {v['projection_error_px']:.2e} px ({v['frames']} frames, {v['points']} points)")
        tol = 1e-4 if a.format != "fbx" else 1e-3
        if v["channel_error"] > tol or v["projection_error_px"] > 0.5:
            return EXIT_VERIFY
    return EXIT_OK


def cmd_run(a) -> int:
    import runpy

    from rexjaw.api import Session

    s = _open(a.project) if a.project else Session()
    g = {"session": s, "project": s.project, "args": a.script_args}
    sys.argv = [a.script] + list(a.script_args)
    try:
        runpy.run_path(a.script, init_globals=g, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if code:
            return code
    if a.save:
        print(f"saved {s.save(a.save if isinstance(a.save, str) else None)}")
    return EXIT_OK


# ----------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rexjaw.cli", description="RexJaw Tracker batch mode.")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, out_help):
        sp.add_argument("project", help="project file (.rjt)")
        sp.add_argument("--out", required=True, help=out_help)
        sp.add_argument("--camera", default="", help="camera name or id (default: first)")
        sp.add_argument("--frames", help="FIRST-LAST plate frames (default: the camera range)")
        sp.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS)

    sp = sub.add_parser("formats", help="list export formats")
    sp.set_defaults(fn=cmd_formats)

    sp = sub.add_parser("demo", help="write a solved synthetic shot with an EXR plate")
    sp.add_argument("out", help="project path; the plate goes into <folder>/plate")
    sp.add_argument("--frames", type=int, default=12)
    sp.add_argument("--size", default="320x180", help="plate WxH")
    sp.add_argument("--lens-model", default="", help="e.g. radial_standard_deg4")
    sp.add_argument("--distortion", action="append", metavar="PARAM=VALUE")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("info", help="describe a project")
    sp.add_argument("project")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("solve", help="solve cameras/objects/points and save")
    sp.add_argument("project")
    sp.add_argument("--out", help="save to this file instead of in place")
    sp.add_argument("--mode", default="free", choices=("free", "nodal", "fixed_position", "nodal_offset"))
    sp.add_argument("--solve-focal", action="store_true", help="solve the focal length")
    sp.add_argument("--animated-focal", action="store_true", help="zoom: solve the focal per frame "
                    "(with --solve-focal)")
    sp.add_argument("--zoom-smoothness", type=float, default=1.0, help="animated focal smoothness weight")
    sp.add_argument("--rolling-shutter", action="store_true", help="solve the rolling shutter readout")
    sp.add_argument("--lens-center", action="store_true", help="solve the lens centre")
    sp.add_argument("--stereo", action="store_true", help="solve stereo interocular / convergence")
    sp.add_argument("--distortion", action="append", metavar="NAMES",
                    help='lens parameters to solve, e.g. "Distortion, Quartic Distortion" (repeatable)')
    sp.add_argument("--loss", default="huber", choices=("huber", "cauchy", "none"), help="robust loss")
    sp.add_argument("--max-iterations", type=int, default=50)
    sp.add_argument("--no-points", action="store_true", help="keep the 3D points as they are")
    sp.add_argument("--refine", action="store_true", help="start from the current solve")
    sp.add_argument("--frames", help="FIRST-LAST shot frames")
    sp.add_argument("--max-error", type=float, help="exit 5 when the average error is above this (px)")
    sp.add_argument("--fail-on-warning", action="store_true",
                    help="exit 5 when the solver reports a warning (warnings are always printed to stderr)")
    sp.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS)
    sp.set_defaults(fn=cmd_solve)

    for name, kinds in (("render-ud", None), ("render", ("ud", "redistort", "overlay", "playblast"))):
        sp = sub.add_parser(name, help="undistorted plate" if kinds is None else "any plate render")
        if kinds:
            sp.add_argument("kind", choices=kinds)
        common(sp, "output pattern with ####, e.g. out/ud.####.exr (.exr .jpg .png)")
        sp.add_argument("--filter", default="bilinear", choices=("bilinear", "nearest", "bicubic", "lanczos"))
        sp.add_argument("--no-overscan", action="store_true", help="keep the plate size (crops)")
        sp.add_argument("--float", action="store_true", help="32-bit EXR instead of half")
        if kinds:
            sp.add_argument("--input", help="redistort: CG sequence (####) at the overscan size")
            sp.add_argument("--movie", action="store_true", help="overlay/playblast: also write a .mov")
            sp.add_argument("--shot", help="playblast burn-in shot name")
        sp.set_defaults(fn=cmd_render_ud if kinds is None else cmd_render)

    sp = sub.add_parser("stmap", help="STMap EXRs")
    common(sp, "output folder")
    sp.add_argument("--base", help="file name base (default: camera name)")
    sp.add_argument("--no-undistort", action="store_true")
    sp.add_argument("--no-redistort", action="store_true")
    sp.add_argument("--no-overscan", action="store_true")
    sp.set_defaults(fn=cmd_stmap)

    sp = sub.add_parser("export", help="export the scene")
    sp.add_argument("project")
    sp.add_argument("--format", required=True, help="see `formats`")
    sp.add_argument("--out", required=True)
    sp.add_argument("--camera", action="append", help="camera name or id (repeatable; default all)")
    sp.add_argument("--frames", help="FIRST-LAST shot frames")
    sp.add_argument("--shift", type=int, default=0, help="add to every frame written")
    sp.add_argument("--units", choices=("mm", "cm", "m", "in", "ft"), help="default: the format's units")
    sp.add_argument("--scale", type=float, default=1.0)
    sp.add_argument("--plate", help="plate path to reference instead of the footage")
    sp.add_argument("--resolution", help="WxH plate size override")
    sp.add_argument("--stmap", help="Nuke: undistort STMap path")
    sp.add_argument("--ld-profile", help="Nuke: JSON lens-node mapping")
    sp.add_argument("--solved-only", action="store_true")
    sp.add_argument("--no-meshes", action="store_true")
    sp.add_argument("--verify", action="store_true", help="re-read the file and check it (exit 5 if off)")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("run", help="run a Python script with `session` (and `project`) defined")
    sp.add_argument("script")
    sp.add_argument("project", nargs="?")
    sp.add_argument("--save", nargs="?", const=True, help="save the project afterwards (optionally to a path)")
    sp.set_defaults(script_args=[])   # everything after "--" goes to the script (see main)
    sp.set_defaults(fn=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:                   # script arguments for `run`
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    try:
        a = parser.parse_args(argv)
    except SystemExit as exc:          # argparse: --help (0) or bad arguments (2)
        return int(exc.code or 0)
    if not hasattr(a, "quiet"):
        a.quiet = False
    if hasattr(a, "script_args"):
        a.script_args = rest
    try:
        return int(a.fn(a))
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCEL
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
