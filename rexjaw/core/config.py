"""User configuration: preferences, hotkeys and the config folder. No Qt."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rexjaw.core.scene import UNITS


def config_dir() -> Path:
    """%REXJAW_CONFIG_DIR%, else %APPDATA%/RexJawTracker, else ~/.rexjaw."""
    env = os.environ.get("REXJAW_CONFIG_DIR")
    if env:
        base = Path(env)
    elif os.environ.get("APPDATA"):
        base = Path(os.environ["APPDATA"]) / "RexJawTracker"
    else:
        base = Path.home() / ".rexjaw"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Prefs:
    units: str = "cm"
    cache_mb: int = 8192
    autosave_enabled: bool = True
    autosave_minutes: int = 5
    undo_limit: int = 1000
    recent_files: list[str] | None = None
    decode_processes: int = 0  # 0 = automatic, -1 = decode in threads (no extra processes)
    ocio_config: str = ""      # empty = $OCIO, else the built-in studio config
    ocio_display: str = ""
    ocio_view: str = ""

    @classmethod
    def load(cls) -> "Prefs":
        data = _read_json(config_dir() / "prefs.json")
        p = cls()
        for f in fields(cls):
            if f.name in data:
                setattr(p, f.name, data[f.name])
        if p.units not in UNITS:
            p.units = "cm"
        p.cache_mb = max(256, int(p.cache_mb))
        p.autosave_minutes = max(1, int(p.autosave_minutes))
        p.undo_limit = max(10, int(p.undo_limit))
        p.recent_files = list(p.recent_files or [])
        return p

    def save(self) -> None:
        _write_json(config_dir() / "prefs.json", asdict(self))

    def add_recent(self, path: str, keep: int = 10) -> None:
        files = [f for f in (self.recent_files or []) if f != path]
        self.recent_files = [path] + files[: keep - 1]


# Default shortcuts. Placeholder set until the artists agree the final one.
DEFAULT_HOTKEYS: dict[str, str] = {
    "file.new": "Ctrl+N",
    "file.open": "Ctrl+O",
    "file.save": "Ctrl+S",
    "file.save_as": "Ctrl+Shift+S",
    "file.quit": "Ctrl+Q",
    "edit.undo": "Ctrl+Z",
    "edit.redo": "Ctrl+Shift+Z",
    "edit.delete": "Delete",
    "edit.preferences": "Ctrl+,",
    "create.camera": "",
    "create.lens": "",
    "create.group_object": "",
    "create.point": "Ctrl+Shift+P",
    "window.hotkeys": "",
    "view.fit": "F",
    "view.one_to_one": "1",
    "view.safe_areas": "",
    "play.toggle": "Space",
    "play.backward": "Shift+Space",
    "play.next": "Right",
    "play.prev": "Left",
    "play.first": "Home",
    "play.last": "End",
}


class Hotkeys:
    """Action id -> shortcut text, defaults overlaid with the user's own file."""

    def __init__(self, user: dict[str, str] | None = None):
        self.user = dict(user or {})

    @classmethod
    def load(cls) -> "Hotkeys":
        return cls({str(k): str(v) for k, v in _read_json(config_dir() / "hotkeys.json").items()})

    def save(self) -> None:
        _write_json(config_dir() / "hotkeys.json", self.user)

    def get(self, action_id: str) -> str:
        return self.user.get(action_id, DEFAULT_HOTKEYS.get(action_id, ""))

    def set(self, action_id: str, shortcut: str) -> None:
        if shortcut == DEFAULT_HOTKEYS.get(action_id, ""):
            self.user.pop(action_id, None)
        else:
            self.user[action_id] = shortcut

    def reset(self) -> None:
        self.user.clear()

    def conflicts(self, action_ids: list[str], reserved: dict[str, str] | None = None) -> dict[str, list[str]]:
        """Shortcut -> action ids, for shortcuts bound to more than one action.

        `reserved` maps shortcuts the application already uses (menu-bar
        mnemonics such as "alt+f") to a label; an action bound to one of them
        never fires, so it is reported as a conflict with "menu:<label>"."""
        by_key: dict[str, list[str]] = {}
        for k, label in (reserved or {}).items():
            by_key.setdefault(k.lower(), []).append(f"menu:{label}")
        for a in action_ids:
            k = self.get(a)
            if k:
                by_key.setdefault(k.lower(), []).append(a)
        return {k: v for k, v in by_key.items()
                if sum(1 for x in v if not x.startswith("menu:")) >= 1 and len(v) > 1}
