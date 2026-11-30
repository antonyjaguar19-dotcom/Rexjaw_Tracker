"""State shared by every 3D pane and the plate overlay: display settings, mesh
selection, the scene manipulator preview and cached mesh geometry."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields

import numpy as np
from PySide6.QtCore import QObject, Signal

from rexjaw.core.config import config_dir
from rexjaw.core.geometry import loader, xform

log = logging.getLogger("rexjaw.view3d")

OVERLAY_MODES = ("off", "wireframe", "shaded", "transparent", "projected")
COMPARE_MODES = ("off", "wipe", "flicker", "difference")


@dataclass
class Settings:
    show_grid: bool = True
    show_axes: bool = True
    show_points: bool = True
    show_names: bool = False
    show_frustums: bool = True
    show_trails: bool = True
    trail_span: int = 0            # 0 = whole shot, else +/- frames around the current one
    show_meshes: bool = True
    project_plate: bool = False    # project the plate onto meshes in 3D panes
    overlay_mode: str = "wireframe"  # geometry over the plate in the 2D view
    compare: str = "off"
    wipe_pos: float = 0.5
    flicker_ms: int = 300
    ref_frame: int = 0             # projected texture frame for compare (0 = current frame)
    point_size: float = 6.0

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            data = json.loads((config_dir() / "view3d.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return s
        for f in fields(cls):
            if f.name in data.get("settings", {}):
                try:
                    setattr(s, f.name, type(getattr(s, f.name))(data["settings"][f.name]))
                except (TypeError, ValueError):
                    pass
        if s.overlay_mode not in OVERLAY_MODES:
            s.overlay_mode = "wireframe"
        if s.compare not in COMPARE_MODES:
            s.compare = "off"
        return s


def read_config() -> dict:
    try:
        return json.loads((config_dir() / "view3d.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_config(**parts) -> None:
    data = read_config()
    data.update(parts)
    path = config_dir() / "view3d.json"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("Could not save 3D view settings: %s", exc)


def get_context(window) -> "View3DContext":
    """The window's View3DContext, created on first use (extensions share it)."""
    ctx = getattr(window, "view3d", None)
    if ctx is None:
        ctx = View3DContext(window)
        window.view3d = ctx
    return ctx


class View3DContext(QObject):
    """One per main window. Panes redraw on `changed`."""

    changed = Signal()

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.settings = Settings.load()
        self.mesh_selection: list[str] = []
        self.preview_xform: np.ndarray | None = None   # scene manipulator drag preview (4x4 similarity)
        self.lineup_pick: dict | None = None            # pending lineup spot picked in 3D
        self._mesh_cache: dict = {}
        self.last_3d_pane = None
        self.tool3d = None          # active 3D tool (scene manipulator, lineup picking)
        self.menu_sections: list = []   # fn(menu, widget): 3D pane right-click menu sections
        self.menu_builder = None

    # ---------------------------------------------------------------- access

    @property
    def session(self):
        return self.window.session

    @property
    def project(self):
        return self.window.session.project

    @property
    def frame(self) -> int:
        return int(self.window.playback.frame)

    def camera(self):
        return self.window.active_camera()

    def plate_size(self, camera=None) -> tuple[int, int]:
        cam = camera or self.camera()
        if cam is None:
            return xform.DEFAULT_PLATE
        w, h = getattr(cam, "width", 0), getattr(cam, "height", 0)
        if w and h:
            return int(w), int(h)
        return xform.plate_size(self.project, cam)

    def camera_view(self, camera=None, frame=None):
        cam = camera or self.camera()
        if cam is None:
            return None
        w, h = self.plate_size(cam)
        return xform.camera_view(self.project, cam, self.frame if frame is None else frame, w, h)

    def selected_point_ids(self) -> list[str]:
        p = self.project
        out = []
        for nid in self.window.browser.selected_ids():
            n = p.try_find(nid)
            if n is None:
                continue
            if n.KIND == "point":
                out.append(n.id)
        return out

    def select_points(self, ids: list[str], add: bool = False) -> None:
        cur = self.window.browser.selected_ids() if add else []
        self.window.browser.select(list(dict.fromkeys(cur + list(ids))))
        self.changed.emit()

    def select_meshes(self, ids: list[str], add: bool = False) -> None:
        self.mesh_selection = list(dict.fromkeys((self.mesh_selection if add else []) + list(ids)))
        self.changed.emit()

    def selected_meshes(self):
        p = self.project
        return [m for m in p.meshes if m.id in self.mesh_selection]

    # ------------------------------------------------------------- geometry

    def mesh_data(self, mesh):
        """Mesh-local geometry, cached until the source or parameters change."""
        key_src = (mesh.source, tuple(sorted(mesh.params.items())))
        if mesh.source.startswith("points:"):
            pts = []
            from rexjaw.core.geometry.build import ids_from_source

            for pid in ids_from_source(mesh.source):
                n = self.project.try_find(pid)
                if n is not None:
                    pts.append(tuple(n.pos))
            key_src = key_src + (tuple(pts),)
        else:
            try:
                key_src = key_src + (os.path.getmtime(mesh.source),) if not mesh.source.startswith("primitive:") \
                    else key_src
            except OSError:
                pass
        hit = self._mesh_cache.get(mesh.id)
        if hit is not None and hit[0] == key_src:
            return hit[1]
        md = loader.try_mesh_data(self.project, mesh, self.frame)
        if md is None:
            log.warning("Could not load geometry for %s (%s)", mesh.name, mesh.source)
            md = loader.empty()
        self._mesh_cache[mesh.id] = (key_src, md)
        return md

    def mesh_world(self, mesh, frame=None) -> np.ndarray:
        m = xform.mesh_to_world(self.project, mesh, self.frame if frame is None else frame)
        if self.preview_xform is not None:
            m = self.preview_xform @ m
        return m

    def world_preview(self, pts) -> np.ndarray:
        """Apply the manipulator preview to world positions."""
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        if self.preview_xform is None:
            return p
        return xform.apply(self.preview_xform, p)

    def set(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self.settings, k, v)
        write_config(settings=asdict(self.settings))
        self.changed.emit()
