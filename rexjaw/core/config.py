"""User configuration: preferences, hotkeys and the config folder. No Qt."""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rexjaw.core.scene import UNITS

log = logging.getLogger("rexjaw.config")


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
    """The settings in `path`; {} when there are none. A damaged file is kept as
    <name>.bad, so the next save does not wipe out what could still be rescued."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        reason: object = f"expected settings, found a {type(data).__name__}"
    except OSError:
        return {}
    except ValueError as exc:
        reason = exc
    log.warning("%s is damaged (%s): starting with the defaults, the file is kept as %s.bad",
                path, reason, path.name)
    try:
        os.replace(path, path.with_name(path.name + ".bad"))
    except OSError:
        pass
    return {}


def _write_json(path: Path, data: dict) -> None:
    # a temporary name of its own per process: two RexJaws may save at the same moment
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:          # held for a moment by a virus scanner or the other RexJaw
                if attempt == 19:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)


def _as_type_of(default, value):
    """`value` from a settings file as the type of `default`; ValueError or
    TypeError when it is something else. Lists are checked by their own rules."""
    if isinstance(default, bool):
        if not isinstance(value, (bool, int)):
            raise TypeError("expected yes or no")
        return bool(value)
    if isinstance(default, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("expected a number")
        return int(number) if isinstance(default, int) else number
    if isinstance(default, str) and not isinstance(value, str):
        raise TypeError("expected text")
    return value


def _pair(value) -> list[float] | None:
    """[a, b] of finite numbers, or None."""
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return [a, b] if math.isfinite(a) and math.isfinite(b) else None


# the values the Preferences window can set; a file may hold anything
_LIMITS = {"cache_mb": (256, 1024 * 1024), "autosave_minutes": (1, 120), "undo_limit": (10, 100_000),
           "buffer_percent": (1, 90), "buffer_quality": (50, 100), "wheel_zoom": (1.01, 3.0),
           "default_fps": (0.1, 10_000.0), "backups": (0, 20), "heavy_display_tris": (0, None),
           "transparency": (0, 80), "brightness": (-50, 50), "widget_size": (0, 24), "net_port": (1024, 65535),
           "default_gamma": (0.1, 5.0), "default_softclip": (0.0, 1.0), "anaglyph_correction": (0.0, 1.0)}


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
    ui_theme: str = "rexjaw"   # look: rexjaw | studio (3DE Classic) | grey | dark (rexjaw.ui.theme.VARIANTS)
    ui_look_version: int = 3   # 3 = RexJaw's own look; older prefs files switch to it once
    # 3DE-style image buffers (rexjaw.core.imagebuffer): decode a plate once,
    # 8 bit display values, compressed in memory and in a buffer compression file
    buffer_enabled: bool = True
    buffer_percent: int = 50          # Image Cache Size: % of the RAM for the compressed buffers
    buffer_compress: bool = True      # Image Cache Compression
    buffer_quality: int = 92          # compression quality (JPEG 50..100)
    buffer_ssd_mode: bool = False     # Don't Load Compressed Data into Memory
    buffer_store: str = "sequence"    # Store Compression File: sequence | project | custom
    buffer_dir: str = ""              # the custom directory
    # 3DE's Look And Feel / Defaults / System preferences
    tooltips: bool = True             # Show Tool Tips
    wheel_zoom: float = 1.2           # Mouse Wheel Zoom Factor of the 2D views
    wheel_invert: bool = False        # 3DE: Invert Mousewheel, Zooming Only
    default_fps: float = 24.0         # new cameras
    default_first_frame: int = 1
    default_filmback: list[float] | None = None   # [w, h] mm, None = 36 x 24
    heavy_display_tris: int = 300_000  # lidar scans: triangles drawn over the plate (3D views 10x); 0 = all
    startup_environment: str = ""     # Configure Environments > Make Startup ("" = as left)
    backups: int = 0                  # older copies kept next to the project on save (name.rjt~1 ...)
    # 3DE's File Paths
    path_projects: str = ""
    path_images: str = ""
    path_python: str = ""
    path_objs: str = ""
    texteditor: str = ""              # command; "" = the system's editor
    # 3DE's Look And Feel
    transparency: int = 0             # % see-through of floating windows
    brightness: int = 0               # -50..50 % lighter / darker interface
    widget_size: int = 0              # interface font size in points, 0 = as the look has it
    display_bg: str = ""              # Display Area Background (#rrggbb), "" = the look's
    collapse_menus: bool = False      # window header menus in one menu button
    auto_close_progress: bool = True  # progress windows close when the work is done
    hint_popups: bool = True          # status bar messages also pop up over the views
    auto_save_layout: bool = True     # the window layout is kept on exit
    latest_scripts_only: bool = False  # Python > Installed Scripts: newest version of each only
    switch_attr_tab: bool = True      # the Attribute Editor shows the tab of what is selected
    # 3DE's Defaults
    default_gamma: float = 1.0        # new cameras: 8 bit conversion gamma
    default_softclip: float = 0.0     # new cameras: 8 bit conversion softclip
    default_clip: list[float] | None = None   # new projects: [near, far] clipping planes, None = as is
    filmback_units: str = "mm"        # Attribute Editor display units
    focal_units: str = "mm"
    focus_units: str = "cm"
    compensate_luminance: bool = False  # new points track with luminance changes compensated
    # 3DE's System
    anaglyph_correction: float = 0.0  # Overview anaglyph: 0 colour, 1 grey (less ghosting)
    auto_cpus: bool = True            # decoding processes chosen automatically
    auto_ram: bool = False            # decoded frame cache sized automatically
    legacy_gl: bool = False           # Use Legacy OpenGL Image Rendering: image controls on the CPU
    # 3DE's Network Calculation (rexjaw.core.netcalc)
    net_mode: str = "off"             # off | send | node
    net_allow: bool = False           # Allow For Network Calculation
    net_port: int = 31410
    net_host: str = ""                # the calculation node to send work to
    net_ranges: list[list[str]] | None = None   # [[address, netmask] x3] a node accepts work from

    @classmethod
    def load(cls) -> "Prefs":
        """The user's settings. One that makes no sense (edited by hand, written by
        another version) falls back to its default; the others are kept."""
        data = _read_json(config_dir() / "prefs.json")
        p = cls()
        for f in fields(cls):
            if f.name in data:
                try:
                    setattr(p, f.name, _as_type_of(getattr(p, f.name), data[f.name]))
                except (TypeError, ValueError, OverflowError) as exc:
                    log.warning("prefs.json: %s = %r is not usable (%s); using %r",
                                f.name, data[f.name], exc, getattr(p, f.name))
        if p.units not in UNITS:
            p.units = "cm"
        if data and ("ui_look_version" not in data or p.ui_look_version < 3):
            # RexJaw has its own look now: switch existing setups to it once (3DE Classic
            # and the older looks stay in Options > Preferences > Look)
            p.ui_theme, p.ui_look_version = "rexjaw", 3
        for name, (low, high) in _LIMITS.items():
            v = max(low, getattr(p, name))
            setattr(p, name, v if high is None else min(high, v))
        if p.buffer_store not in ("sequence", "project", "custom"):
            p.buffer_store = "sequence"
        p.recent_files = [f for f in p.recent_files if isinstance(f, str)] if isinstance(p.recent_files, list) else []
        p.default_filmback = _pair(p.default_filmback)
        if p.default_filmback and min(p.default_filmback) <= 0:
            p.default_filmback = None
        p.default_clip = _pair(p.default_clip)
        p.net_ranges = [[str(r[0]), str(r[1])] for r in p.net_ranges if isinstance(r, list) and len(r) == 2] \
            if isinstance(p.net_ranges, list) else None
        return p

    def save(self) -> None:
        """Write prefs.json. A disk that refuses is logged, not raised: no setting
        is worth stopping the work in hand."""
        try:
            _write_json(config_dir() / "prefs.json", asdict(self))
        except OSError as exc:
            log.error("Could not save the preferences: %s", exc)

    def buffer_settings(self):
        """The image buffer settings (rexjaw.core.imagebuffer.BufferSettings)."""
        from rexjaw.core.imagebuffer import BufferSettings

        return BufferSettings(bool(self.buffer_enabled), int(self.buffer_percent), bool(self.buffer_compress),
                              int(self.buffer_quality), bool(self.buffer_ssd_mode), self.buffer_store,
                              self.buffer_dir)

    def filmback(self) -> tuple[float, float]:
        fb = self.default_filmback
        return (float(fb[0]), float(fb[1])) if fb else (36.0, 24.0)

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
    "view.fit": "H",
    "view.fullscreen": "Ctrl+F",
    "view.one_to_one": "1",
    "view.safe_areas": "",
    "play.toggle": "Space",
    "play.backward": "Shift+Space",
    "play.next": "Right",
    "play.prev": "Left",
    "play.first": "Home",
    "play.last": "End",
}


# Where a hotkey works (3DE: a shortcut belongs to the window whose menu holds
# it). The same keys may be given to one action per place: F is Full Frame
# over the Image View but View All over the Curve Editor. Under the mouse, the
# action of that place wins; elsewhere the global ("") one does.
HOTKEY_SCOPES: dict[str, str] = {
    "": "Global",
    "image": "Image View",
    "3d": "3D View",
    "curves": "Curve Editor",
    "deviation": "Deviation Browser",
    "timeline": "Timeline Editor",
    "browser": "Object Browser",
    "points": "Point Browser",
}
# action id -> scope, for actions that do not follow the id prefix rule below
ACTION_SCOPES: dict[str, str] = {
    "view.fullscreen": "",
    "view.image_controls": "",
    "curves.show_graph": "",
    "devb.show": "",
}
_SCOPE_PREFIXES = (("view3d.", "3d"), ("or.", "3d"), ("curves.", "curves"), ("ce.", "curves"), ("devb.", "deviation"),
                   ("timeline.", "timeline"), ("tl.", "timeline"), ("view.", "image"), ("mt.", "image"),
                   ("ob.", "browser"), ("ptb.", "points"))


def hotkey_scope(action_id: str) -> str:
    """The place an action's hotkey belongs to ("" = global). A second shortcut
    ("<id>.2") belongs where its action does."""
    if action_id.endswith(".2"):
        action_id = action_id[:-2]
    if action_id in ACTION_SCOPES:
        return ACTION_SCOPES[action_id]
    for prefix, scope in _SCOPE_PREFIXES:
        if action_id.startswith(prefix):
            return scope
    return ""


class Hotkeys:
    """Action id -> shortcut text, defaults overlaid with the user's own file."""

    def __init__(self, user: dict[str, str] | None = None):
        self.user = dict(user or {})

    @classmethod
    def load(cls) -> "Hotkeys":
        return cls({str(k): str(v) for k, v in _read_json(config_dir() / "hotkeys.json").items()})

    def save(self) -> None:
        try:
            _write_json(config_dir() / "hotkeys.json", self.user)
        except OSError as exc:
            log.error("Could not save the shortcuts: %s", exc)

    def get(self, action_id: str) -> str:
        return self.user.get(action_id, DEFAULT_HOTKEYS.get(action_id, ""))

    def set(self, action_id: str, shortcut: str) -> None:
        if shortcut == DEFAULT_HOTKEYS.get(action_id, ""):
            self.user.pop(action_id, None)
        else:
            self.user[action_id] = shortcut

    def reset(self) -> None:
        self.user.clear()

    def conflicts(self, action_ids: list[str], reserved: dict[str, str] | None = None,
                  scope=hotkey_scope) -> dict[str, list[str]]:
        """Shortcut -> action ids, for shortcuts bound to more than one action
        of the same place (`scope`: action id -> place, see HOTKEY_SCOPES).
        The same keys in different places are no conflict: the mouse picks.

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
        out: dict[str, list[str]] = {}
        for k, ids in by_key.items():
            acts = [x for x in ids if not x.startswith("menu:")]
            if not acts or len(ids) < 2:
                continue
            if len(acts) < len(ids):          # a menu's Alt+letter takes the keys in every place
                out[k] = ids
                continue
            places: dict[str, list[str]] = {}
            for a in acts:
                places.setdefault(scope(a), []).append(a)
            hit = [a for group in places.values() if len(group) > 1 for a in group]
            if hit:
                out[k] = hit
        return out

    def shared(self, action_ids: list[str]) -> dict[str, list[str]]:
        """Shortcut -> action ids, for shortcuts given to more than one action
        (in different places: these are dispatched by the mouse position)."""
        by_key: dict[str, list[str]] = {}
        for a in action_ids:
            k = self.get(a)
            if k:
                by_key.setdefault(k.lower(), []).append(a)
        return {k: v for k, v in by_key.items() if len(v) > 1}
