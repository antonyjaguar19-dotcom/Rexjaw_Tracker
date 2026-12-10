"""Custom tools: Python files dropped into a tools folder appear in Tools > Custom Tools.

Folders scanned, every time the menu opens (so a new file shows up at once):

    <config folder>/tools/*.py         the artist's own tools (all projects)
    <project folder>/tools/*.py        tools that travel with the project

A tool is an ordinary script run like the Script Editor runs code, with
`session`, `window`, `project`, `api`, `export`, `render` and `np` in scope;
its output goes to the Script Editor console.  Optional module-level names:

    TOOL_NAME = "Nice Menu Label"     # default: the file name
    TOOL_TIP = "What it does"         # default: the docstring's first line

Files starting with "_" are skipped.
"""
from __future__ import annotations

import ast
import logging
import os
from pathlib import Path

from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl

from rexjaw.core.config import config_dir

log = logging.getLogger(__name__)


def tool_folders(window) -> list[Path]:
    out = [config_dir() / "tools"]
    if window.session.path:
        out.append(Path(window.session.path).parent / "tools")
    return out


def tool_info(path: Path) -> tuple[str, str]:
    """(label, tip) of a tool file, read without running it."""
    label, tip = path.stem.replace("_", " "), ""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree)
        if doc:
            tip = doc.strip().splitlines()[0]
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("TOOL_NAME", "TOOL_TIP") and isinstance(node.value, ast.Constant):
                    if node.targets[0].id == "TOOL_NAME":
                        label = str(node.value.value)
                    else:
                        tip = str(node.value.value)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        tip = f"cannot read: {exc}"
    return label, tip


def find_tools(window) -> list[tuple[Path, str, str]]:
    tools = []
    for folder in tool_folders(window):
        if folder.is_dir():
            for f in sorted(folder.glob("*.py")):
                if not f.name.startswith("_"):
                    tools.append((f, *tool_info(f)))
    return tools


def run_tool(window, path: Path) -> bool:
    st = window.extensions.get("pipeline_script") or {}
    editor = st.get("editor")
    if editor is None:   # script editor not loaded: run quietly
        from rexjaw.ui.extensions.pipeline_script import run_code, script_namespace

        ns = script_namespace(window)
        ns["__file__"] = str(path)
        ok, out = run_code(path.read_text(encoding="utf-8"), ns, str(path))
        (log.info if ok else log.error)("%s: %s", path.name, out.strip())
        return ok
    ok = editor.run_file(str(path))
    if not ok:
        st["dock"].show()
        log.error("Tool %s failed (see the Script Editor)", path.name)
    return ok


def fill_menu(window, menu) -> None:
    menu.clear()
    tools = find_tools(window)
    for path, label, tip in tools:
        a = menu.addAction(label, lambda p=path: run_tool(window, p))
        a.setStatusTip(tip or str(path))
        a.setToolTip(tip or str(path))
    if not tools:
        menu.addAction("(no tools: drop .py files into a tools folder)").setEnabled(False)
    menu.addSeparator()
    for folder in tool_folders(window):
        menu.addAction(f"Open {folder}", lambda f=folder: _open_folder(f))


def _open_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(os.fspath(folder)))


def install(window):
    (config_dir() / "tools").mkdir(parents=True, exist_ok=True)
    menu = window.tools_menu.addMenu("Custom &Tools")
    menu.aboutToShow.connect(lambda: fill_menu(window, menu))
    fill_menu(window, menu)

    def rescan():
        fill_menu(window, menu)
        n = len(find_tools(window))
        window.statusBar().showMessage(f"Python directories rescanned: {n} custom tool{'s' * (n != 1)}", 4000)

    window.reg.add("python.rescan", "Rescan Python Directories", rescan,
                   "Look for new or changed custom tools in the tools folders", default="Shift+S")
    return {"menu": menu}
