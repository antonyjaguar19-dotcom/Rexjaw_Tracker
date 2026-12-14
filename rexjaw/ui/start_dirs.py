"""Preferences > File Paths: the folder each kind of file dialog starts in
(Projects, Images, Python, Objs) and the Texteditor command. Set from the
preferences by the main window; "" means the dialog's own default."""
from __future__ import annotations

DIRS: dict[str, str] = {"projects": "", "images": "", "python": "", "objs": ""}
TEXTEDITOR = {"command": ""}
# Look And Feel switches other parts of the interface read
FLAGS: dict[str, bool] = {"collapse_menus": False, "auto_close_progress": True, "latest_scripts_only": False,
                          "switch_attr_tab": True}
UNITS: dict[str, str] = {"filmback": "mm", "focal": "mm", "focus": "cm"}
NUMBERS: dict[str, float] = {"anaglyph_correction": 0.0}


def start(kind: str, fallback: str = "") -> str:
    return fallback or DIRS.get(kind, "") or ""


def open_in_editor(path) -> bool:
    """Open a file in the Texteditor of the preferences (else the system's)."""
    import os
    import shlex
    import subprocess
    import sys

    cmd = TEXTEDITOR["command"].strip()
    try:
        if cmd:
            subprocess.Popen(shlex.split(cmd, posix=(os.name != "nt")) + [str(path)])
        elif sys.platform.startswith("win"):
            os.startfile(str(path))                       # noqa: S606 - the user's own file
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        return True
    except OSError:
        return False
