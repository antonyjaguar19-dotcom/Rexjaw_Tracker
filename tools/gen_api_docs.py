"""Generate the Python API documentation in docs/api/ from docstrings.

    .venv\\Scripts\\python.exe tools\\gen_api_docs.py [--check]

Writes Markdown pages:
    index.md      overview and contents
    session.md    rexjaw.api.Session: every public method, signature and docstring
    scene.md      node kinds with their attribute tables (from each node's AttrSpecs)
    export.md     rexjaw.core.export: ExportOptions, formats, verification
    render.md     rexjaw.core.render.jobs: RenderSettings and render kinds
    cli.md        python -m rexjaw.cli: every command's --help
    examples.md   the scripts in docs/api/examples/ (tested by the suite)

--check exits 1 when the files on disk differ from what would be generated
(for CI).  Methods without a docstring are listed with their signature and
flagged, so gaps are visible.
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "api"


def _doc(obj) -> str:
    d = inspect.getdoc(obj)
    return d.strip() if d else "*(no docstring yet)*"


def _sig(name, fn) -> str:
    try:
        return f"{name}{inspect.signature(fn)}"
    except (TypeError, ValueError):
        return name


def _members(cls):
    for name, fn in inspect.getmembers(cls):
        if name.startswith("_") or not (inspect.isfunction(fn) or isinstance(fn, property)):
            continue
        yield name, fn


def page_session() -> str:
    from rexjaw.api import Session

    out = ["# Session (`rexjaw.api`)", "", _doc(sys.modules["rexjaw.api"]), "", "## class Session", "",
           _doc(Session), ""]
    for name, fn in _members(Session):
        if isinstance(fn, property):
            out += [f"### `{name}` (property)", "", _doc(fn), ""]
        else:
            out += [f"### `{_sig(name, fn)}`", "", _doc(fn), ""]
    return "\n".join(out)


def page_scene() -> str:
    from rexjaw.core import scene

    out = ["# Scene model (`rexjaw.core.scene`)", "", _doc(scene), "",
           "Coordinates, units and channel names: see docs/CONVENTIONS.md.", ""]
    for kind, cls in scene.NODE_TYPES.items():
        out += [f"## {cls.__name__} (`{kind}`)", "", _doc(cls), "",
                "| Attribute | Label | Type | Unit | Group | Notes |", "| --- | --- | --- | --- | --- | --- |"]
        for s in cls.ATTRS:
            notes = []
            if s.choices:
                notes.append("one of " + ", ".join(s.choices))
            if s.minimum is not None or s.maximum is not None:
                notes.append(f"range {s.minimum} .. {s.maximum}")
            if s.readonly:
                notes.append("result (read-only)")
            if s.ref_kind:
                notes.append(f"id of a {s.ref_kind}")
            out.append(f"| `{s.name}` | {s.label} | {s.kind} | {s.unit} | {s.group} | {'; '.join(notes)} |")
        extra = [f.name for f in dataclasses.fields(cls) if f.name not in {a.name for a in cls.ATTRS}
                 and f.name not in ("id", "curves", "locked")]
        if extra:
            out += ["", "Other fields (edited through `Session.set_data` / `set_track`): "
                    + ", ".join(f"`{x}`" for x in extra)]
        out.append("")
    return "\n".join(out)


def page_export() -> str:
    import rexjaw.core.export as ex
    from rexjaw.core.export import readback

    out = ["# Exports (`rexjaw.core.export`)", "", _doc(ex), "", "## ExportOptions", "", _doc(ex.ExportOptions),
           "", "| Field | Default |", "| --- | --- |"]
    for f in dataclasses.fields(ex.ExportOptions):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        out.append(f"| `{f.name}` | `{default!r}` |")
    out += ["", "## Formats", "", "| Name | Extension | Default units | Description |", "| --- | --- | --- | --- |"]
    for f in ex.formats():
        out.append(f"| `{f.name}` | `{f.extension}` | {f.default_units or 'scene'} | {f.description} |")
    out += ["", "## Functions", ""]
    for fn in (ex.export_scene, ex.save_preset, ex.load_preset, readback.verify):
        out += [f"### `{_sig(fn.__name__, fn)}`", "", _doc(fn), ""]
    out += ["## Format details", ""]
    for f in ex.formats():
        mod = sys.modules[f.writer.__module__]
        out += [f"### {f.label}", "", _doc(mod), ""]
    out += ["## Re-reading (`rexjaw.core.export.readback`)", "", _doc(readback), ""]
    return "\n".join(out)


def page_render() -> str:
    from rexjaw.core.render import jobs, sampling

    out = ["# Plate renders (`rexjaw.core.render`)", "", _doc(jobs), "", "## Render kinds", "",
           "| Kind | What |", "| --- | --- |"]
    out += [f"| `{k}` | {v} |" for k, v in jobs.KINDS.items()]
    out += ["", "## RenderSettings", "", _doc(jobs.RenderSettings), "", "| Field | Default |", "| --- | --- |"]
    for f in dataclasses.fields(jobs.RenderSettings):
        out.append(f"| `{f.name}` | `{f.default!r}` |")
    out += ["", "## Functions", ""]
    for fn in (jobs.make_job, jobs.RenderJob.run, sampling.sample, sampling.frame_path):
        out += [f"### `{_sig(fn.__name__, fn)}`", "", _doc(fn), ""]
    out += ["## Sampling", "", _doc(sampling), ""]
    return "\n".join(out)


def page_cli() -> str:
    from rexjaw import cli

    p = cli.build_parser()
    out = ["# Command line (`python -m rexjaw.cli`)", "", _doc(cli), "", "```text", p.format_help(), "```", ""]
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    for name, sp in sub.choices.items():
        out += [f"## {name}", "", "```text", sp.format_help().replace("\r", ""), "```", ""]
    return "\n".join(out)


def page_examples() -> str:
    out = ["# Examples", "", "Each script runs with `python -m rexjaw.cli run <script> [project] -- [args]`, "
           "in the Script Editor (F9), or as a custom tool. They are executed by "
           "tests/test_phase11_gate.py.", ""]
    for f in sorted((OUT / "examples").glob("*.py")):
        out += [f"## {f.name}", "", "```python", f.read_text(encoding="utf-8").rstrip(), "```", ""]
    return "\n".join(out)


def page_index() -> str:
    return "\n".join([
        "# RexJaw Tracker Python API", "",
        "Generated by `tools/gen_api_docs.py` from the docstrings; do not edit by hand.", "",
        "Everything an artist does in the UI goes through `rexjaw.api.Session`, so the same work can be",
        "scripted: in the Script Editor (F9, `session` and `window` defined), as a custom tool",
        "(Tools > Custom Tools), or headless with `python -m rexjaw.cli`.", "",
        "| Page | Contents |", "| --- | --- |",
        "| [session.md](session.md) | `Session`: open/save, add nodes, set attributes, curves, tracks, undo |",
        "| [scene.md](scene.md) | node kinds and every attribute |",
        "| [export.md](export.md) | scene exports and their verification |",
        "| [render.md](render.md) | undistort/redistort, STMaps, overlays, playblasts |",
        "| [cli.md](cli.md) | batch mode commands and exit codes |",
        "| [examples.md](examples.md) | runnable scripts |", "",
        "```python",
        "from rexjaw.api import Session",
        "from rexjaw.core.export import export_scene",
        "s = Session()",
        "s.open('shot.rjt')",
        "export_scene(s.project, 'nuke', 'shot.nk')",
        "```", ""])


PAGES = {"index.md": page_index, "session.md": page_session, "scene.md": page_scene, "export.md": page_export,
         "render.md": page_render, "cli.md": page_cli, "examples.md": page_examples}


def generate() -> dict[str, str]:
    import os

    os.environ.setdefault("COLUMNS", "100")   # stable argparse wrapping
    with redirect_stdout(io.StringIO()):
        return {name: fn().rstrip() + "\n" for name, fn in PAGES.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    pages = generate()
    if a.check:
        stale = [n for n, t in pages.items() if not (OUT / n).is_file() or (OUT / n).read_text(encoding="utf-8") != t]
        if stale:
            print("out of date:", ", ".join(stale))
            return 1
        print("docs/api is up to date")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in pages.items():
        (OUT / n).write_text(t, encoding="utf-8", newline="\n")
        print("wrote", OUT / n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
