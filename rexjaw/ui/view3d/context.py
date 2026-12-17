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
CAMERA_SIZE = (0.01, 2.0)      # smallest and largest Camera Size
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
    camera_size: float = 1.0       # drawn size of the cameras in 3D views (1 = 8 % of the scene)
    show_projected: bool = True    # where the 2D points of this frame land on the models
    plate_grid: bool = True        # Lineup (F5): the 3D ground grid over the plate, bent by the lens
    camera_distort: bool = True    # through-camera panes: raw plate, 3D bent by the lens (as 3DE's lineup)
    frame_lines: bool = True       # Lineup (F5): dashed field-of-view lines with size, camera and focal
    lineup_bar: bool = True        # Lineup (F5): Camera Roll / Focal Length / Distortion bar under the plate
    plate_axes: bool = False       # Lineup (F5): world axes drawn over the plate
    ref_lines: bool = False        # Lineup (F5): world X (red), Y (green), Z (blue) axis lines through the origin
    horizon: bool = False          # Lineup (F5): green horizon line and the distant lines just below it
    sky_markers: bool = False      # Lineup (F5): crosses on the sky and dots on the ground, every few degrees
    grid_far: bool = True          # Lineup (F5): grid lines out to the horizon (off: end the grid where its lines get closer than 8 px)
    lineup_hints: bool = False     # Lineup (F5): mouse hint line and drag read-out (RexJaw extra, off as 3DE draws no text there)
    show_tracks: bool = True       # 2D view: track markers
    grid_color: str = "#cd3c3c"    # look of the grid over the plate
    grid_opacity: float = 0.82
    wire_opacity: float = 1.0      # geometry wireframe over the plate
    wire_width: float = 1.0
    frame_color: str = "#ebebeb"   # frame lines and their label
    ref_opacity: float = 0.75
    select_tracks: bool = True     # 3D views: clicks and box selection pick 3D points
    select_geo: bool = True        # ... and models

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
        # the plate projection and the compare modes are lineup checks for the moment:
        # a new session starts as 3DE does, each model drawn by its own settings
        if s.overlay_mode not in OVERLAY_MODES or s.overlay_mode == "projected":
            s.overlay_mode = "wireframe"
        s.compare = "off"
        s.camera_size = min(CAMERA_SIZE[1], max(CAMERA_SIZE[0], s.camera_size))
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
        self._syncing = False
        self.preview_xform: np.ndarray | None = None   # scene manipulator drag preview (4x4 similarity)
        self.mesh_preview: dict = {}                    # mesh id -> (translate, rotate, scale) while dragging
        self.lineup_pick: dict | None = None            # pending lineup spot picked in 3D
        self.interacting = False                        # a lineup drag is on: heavy scans draw lighter
        self._mesh_cache: dict = {}
        self.last_3d_pane = None
        self.tool3d = None          # active 3D tool (scene manipulator, lineup picking)
        self.extra_draw: list = []  # fn(renderer, pane): drawn in every 3D pane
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
        """Select models; the Object Browser (and so the Attribute Editor) follows.
        Selected points stay selected, because snapping needs points and a model."""
        self.mesh_selection = list(dict.fromkeys((self.mesh_selection if add else []) + list(ids)))
        points = self.selected_point_ids()
        self._syncing = True
        try:
            self.window.browser.select(points + self.mesh_selection)
        finally:
            self._syncing = False
        self.changed.emit()

    def browser_selected(self, ids: list[str]) -> None:
        """A model picked in the Object Browser is the selected model in 3D;
        user-driven selection clears meshes when non-meshes are chosen, whereas
        programmatic browser.select([pid]) preserves mesh selection for snap."""
        if self._syncing:
            return
        meshes = [m.id for m in self.project.meshes if m.id in set(ids)]
        prog = getattr(self.window.browser, "_programmatic_select", False)
        if (meshes or not ids or not prog) and meshes != self.mesh_selection:
            self.mesh_selection = meshes
            self.changed.emit()

    def _selectable_ids(self) -> tuple[list[str], list[str]]:
        """Visible/selectable (non_mesh_ids, mesh_ids) in the 3D scene."""
        from rexjaw.core.geometry.geo import is_geo

        s = self.settings
        p = self.project
        pts = [q.id for q in p.points() if q.solved] if s.select_tracks else []
        mids: list[str] = []
        for m in p.meshes:
            if not m.visible:
                continue
            if is_geo(m):
                if self.allow_geo:
                    mids.append(m.id)
            elif s.select_geo:
                mids.append(m.id)
        others = list(pts)
        if self.allow_constraints:
            others += [c.id for c in p.constraints]
        return others, mids

    def select_all(self) -> None:
        others, mids = self._selectable_ids()
        self.mesh_selection = list(mids)
        self._syncing = True
        try:
            self.window.browser.select(list(dict.fromkeys(others + mids)))
        finally:
            self._syncing = False
        self.changed.emit()

    def deselect_all(self) -> None:
        self.mesh_selection = []
        self._syncing = True
        try:
            self.window.browser.select([])
        finally:
            self._syncing = False
        self.changed.emit()

    def invert_selection(self) -> None:
        others, mids = self._selectable_ids()
        cur = set(self.window.browser.selected_ids()) | set(self.mesh_selection)
        new_others = [i for i in others if i not in cur]
        new_mids = [i for i in mids if i not in cur]
        self.mesh_selection = new_mids
        self._syncing = True
        try:
            self.window.browser.select(list(dict.fromkeys(new_others + new_mids)))
        finally:
            self._syncing = False
        self.changed.emit()

    # ---------------------------------------------------- model tools (Maya keys)

    def set_mesh_tool(self, mode: str) -> None:
        """select | move | rotate | scale"""
        from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator

        cur = self.tool3d
        if isinstance(cur, MeshManipulator):
            cur.cancel()
        size = cur.size if isinstance(cur, MeshManipulator) else float(getattr(self, "manip_size", 1.0))
        self.tool3d = None if mode == "select" else MeshManipulator(self, mode)
        if self.tool3d is not None:
            self.tool3d.size = size
        self.changed.emit()

    def set_scene_tool(self, mode: str | None) -> None:
        """Scene manipulator (3D Orientation): "move" | "rotate" | "scale", None = off."""
        from rexjaw.ui.view3d.manipulator import SceneManipulator
        from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator

        cur = self.tool3d
        if isinstance(cur, MeshManipulator):
            cur.cancel()
        self.tool3d = SceneManipulator(self, mode) if mode else None
        self.changed.emit()

    def scene_tool_mode(self) -> str | None:
        from rexjaw.ui.view3d.manipulator import SceneManipulator
        from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator

        t = self.tool3d
        return t.mode if isinstance(t, SceneManipulator) and not isinstance(t, MeshManipulator) else None

    def key_tool(self, mode: str) -> None:
        """Q / W / E / R over a 3D view (as in Maya): the scene manipulator while
        it is on or in 3D Orientation (F6), else the model tool."""
        orient = getattr(self.window, "environment", "") == "Orientation"
        if self.scene_tool_mode() is not None or orient:
            self.set_scene_tool(None if mode == "select" else mode)
            sb = getattr(self.window, "statusBar", None)
            if sb is not None:
                sb().showMessage({"select": "Scene manipulator off", "move": "Move scene (W)",
                                  "rotate": "Rotate scene (E)", "scale": "Scale scene (R)"}[mode], 2500)
        else:
            self.set_mesh_tool(mode)

    def delete_selected(self) -> None:
        ids = [m.id for m in self.selected_meshes()] or self.selected_point_ids()
        if ids:
            self.mesh_selection = []
            self.session.remove(ids)

    def duplicate_meshes(self) -> int:
        """Copies of the selected models, on the spot, selected and ready to move."""
        from rexjaw.core.commands import AddNode
        import copy

        from rexjaw.core.scene import new_id

        cmds, ids = [], []
        taken = {m.name for m in self.project.meshes}
        for m in self.selected_meshes():
            c = copy.deepcopy(m)
            c.id, c.lineup = new_id(), []
            base, i = m.name.rstrip("0123456789 ") or m.name, 1
            while f"{base} {i}" in taken:
                i += 1
            c.name = f"{base} {i}"
            taken.add(c.name)
            cmds.append(AddNode(c))
            ids.append(c.id)
        if cmds:
            self.session.batch("Duplicate model" if len(cmds) == 1 else f"Duplicate {len(cmds)} models", cmds)
            self.select_meshes(ids)
            self.set_mesh_tool("move")
        return len(ids)

    def show_meshes(self, display: str, every: bool = False) -> None:
        """"wireframe" (Show Lines only), "shaded" (Show Polygons) or "hidden", for the
        selected models (all of them when none is selected)."""
        look = {"wireframe": {"visible": True, "show_lines": True, "show_polygons": False},
                "shaded": {"visible": True, "show_polygons": True}, "hidden": {"visible": False}}[display]
        ms = [] if every else self.selected_meshes()
        edits = [(m.id, k, v) for m in (ms or self.project.meshes) for k, v in look.items() if getattr(m, k) != v]
        if edits:
            self.session.set_attrs(edits, label="Model display")

    def hide_selected(self) -> None:
        if self.selected_meshes():
            self.show_meshes("hidden")

    def show_hidden_meshes(self) -> int:
        cmds = [(m.id, "visible", True) for m in self.project.meshes if not m.visible]
        if cmds:
            self.session.set_attrs(cmds, label="Show hidden models")
        return len(cmds)

    def selected_meshes(self):
        p = self.project
        return [m for m in p.meshes if m.id in self.mesh_selection]

    # ------------------------------------------------------------- geometry

    def mesh_data(self, mesh):
        """Mesh-local geometry, cached until the source or parameters change."""
        key_src = (mesh.source, tuple(sorted(mesh.params.items())), id(mesh.geometry))
        if mesh.source.startswith(("points:", "geo:")):
            pts = []
            from rexjaw.core.geometry.build import ids_from_source
            from rexjaw.core.geometry.geo import parse

            ids = ids_from_source(mesh.source) if mesh.source.startswith("points:") else parse(mesh.source)[1]
            for pid in ids:
                n = self.project.try_find(pid)
                if n is not None:
                    pts.append(tuple(n.pos))
            key_src = key_src + (tuple(pts),)
        elif loader.is_sequence(mesh.source):
            key_src = key_src + (loader.sequence_file(mesh.source, self.frame, mesh.params),)
        else:
            try:
                key_src = key_src + (os.path.getmtime(mesh.source),) \
                    if not mesh.source.startswith(("primitive:", "inline:")) else key_src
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
        from rexjaw.core.geometry import heavy

        heavy.warm_in_background(md)      # a lidar scan: picking tables ready before the first click
        return md

    def mesh_world(self, mesh, frame=None) -> np.ndarray:
        pv = self.mesh_preview.get(mesh.id)
        if pv is not None:
            import copy

            mesh = copy.copy(mesh)
            mesh.translate, mesh.rotate, mesh.scale = pv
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
