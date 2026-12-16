"""Public Python API of RexJaw Tracker.

The UI calls exactly these methods, so anything an artist can do in the UI can
also be scripted.

    from rexjaw.api import Session
    s = Session()
    lens = s.add_lens(focal_mm=35)
    cam = s.add_camera(lens_id=lens.id)
    grp = s.add_group("camera", camera_id=cam.id)
    s.add_point(grp.id)
    s.save("shot.rjt")
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Iterable

from rexjaw.core.commands import (
    AddNode,
    Command,
    Macro,
    RemoveNode,
    SetAttr,
    SetCurve,
    SetData,
    SetLocked,
    SetResult,
    SetTrack,
    UndoStack,
)
from rexjaw.core.footage import Sequence
from rexjaw.core.project_io import load_project, save_project
from rexjaw.core.scene import (
    GROUP_KINDS,
    Camera,
    Constraint,
    Curve,
    Lens,
    Mesh,
    Node,
    Point,
    PointGroup,
    Project,
    Track2D,
    mesh_look,
)

__all__ = ["Session", "Project", "Camera", "Lens", "PointGroup", "Point", "Constraint", "Mesh",
           "Curve", "Track2D", "SetAttr", "SetCurve", "SetData", "SetLocked", "SetResult", "SetTrack",
           "Macro"]

_GROUP_BASE = {"camera": "Camera Group", "object": "Object Group", "mocap": "Mocap Group"}


# How 3DE draws a new or imported 3D model: Show Lines and Show Polygons on, colour
# (0.22, 0.45, 0.65) at alpha 0.32, so it reads as lines over a faint fill.
TDE_MODEL_LOOK = {"alpha": 0.32, "color": "#3873a6"}


class Session:
    """One open project with its undo history and file path."""

    def __init__(self, project: Project | None = None, undo_limit: int = 1000):
        self._listeners: list[Callable[[], None]] = []
        self._undo_limit = undo_limit
        self.path: Path | None = None
        self._set_project(project or Project())

    # ----------------------------------------------------------------- plumbing

    def _set_project(self, project: Project) -> None:
        self.project = project
        self.undo_stack = UndoStack(project, self._undo_limit)
        self.undo_stack.subscribe(self._notify)
        self._notify()

    def subscribe(self, fn: Callable[[], None]) -> None:
        """Call fn after every change (edit, undo, redo, new, open, save)."""
        self._listeners.append(fn)

    def unsubscribe(self, fn: Callable[[], None]) -> None:
        """Remove a previously registered change listener."""
        self._listeners = [f for f in self._listeners if f != fn]

    def _notify(self) -> None:
        self.revision = getattr(self, "revision", 0) + 1     # caches keyed on the project state
        for fn in list(self._listeners):
            try:
                fn()
            except RuntimeError as e:
                # a listener on a window that has been closed and deleted (Qt says
                # "already deleted"): drop it instead of failing every later change
                if "already deleted" not in str(e):
                    raise
                self._listeners = [f for f in self._listeners if f is not fn]

    def run(self, cmd: Command) -> Command:
        """Run one Command as an undo step and return it."""
        return self.undo_stack.push(cmd)

    @property
    def dirty(self) -> bool:
        """True when the project has changes since the last save or open."""
        return not self.undo_stack.is_clean

    # -------------------------------------------------------------------- files

    def new(self) -> None:
        """Start an empty project (no file path, empty undo history)."""
        self.path = None
        self._set_project(Project())

    def open(self, path: str | os.PathLike) -> None:
        """Open a project file (.rjt and its .npz sidecar); clears the undo history."""
        project = load_project(path)
        self.path = Path(path)
        self._set_project(project)

    def adopt(self, project: Project, path: str | os.PathLike | None = None, dirty: bool = True) -> None:
        """Take over a project loaded elsewhere (crash recovery)."""
        self.path = Path(path) if path else None
        self._set_project(project)
        if dirty:
            self.undo_stack._clean = None
            self._notify()

    def save(self, path: str | os.PathLike | None = None) -> Path:
        """Save to `path`, or to the current path. Returns the path written."""
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("no file path: use save(path) for a new project")
        self.path = save_project(self.project, target)
        self.undo_stack.set_clean()
        return self.path

    # -------------------------------------------------------------------- edits

    def add_lens(self, name: str = "", **attrs: Any) -> Lens:
        """Add a Lens. `attrs` are Lens attributes (focal_mm=35, model=...). Undoable."""
        lens = Lens(name=name or self.project.tde_name("lens"))
        self._add(lens, "", attrs)
        return lens

    def add_camera(self, name: str = "", **attrs: Any) -> Camera:
        """Add a Camera. `attrs` are Camera attributes (lens_id, first_frame, width...). Undoable."""
        cam = Camera(name=name or self.project.tde_name("camera", "ref" if attrs.get("kind") == "reference" else "seq"))
        self._add(cam, "", attrs)
        return cam

    def add_group(self, kind: str = "object", name: str = "", **attrs: Any) -> PointGroup:
        """Add a point group of `kind` camera, object or mocap. Undoable."""
        if kind not in GROUP_KINDS:
            raise ValueError(f"group kind must be one of {GROUP_KINDS}")
        grp = PointGroup(kind=kind, name=name or self.project.tde_name("group"))
        self._add(grp, "", attrs)
        return grp

    def add_point(self, group_id: str, name: str = "", **attrs: Any) -> Point:
        """Add a Point to the group `group_id`. Undoable."""
        pt = Point(name=name or self.project.next_point_name(self.project.try_find(group_id)))
        self._add(pt, group_id, attrs)
        return pt

    def _add(self, node: Node, parent_id: str, attrs: dict[str, Any]) -> None:
        # Validate attrs before touching the project, so a bad value adds nothing.
        for k, v in attrs.items():
            setattr(node, k, node.spec(k).coerce(v))
        self.run(AddNode(node, parent_id))

    def set_attr(self, node_id: str, attr: str, value: Any) -> None:
        """Set one attribute of a node (validated by its AttrSpec). Undoable."""
        if attr == "display":               # an older script (see set_attrs)
            self.set_attrs([(node_id, attr, value)], f"Set {attr}")
        else:
            self.run(SetAttr(node_id, attr, value))

    def set_attrs(self, edits: Iterable[tuple[str, str, Any]], label: str = "Edit") -> None:
        """Several (node_id, attr, value) edits as one undo step."""
        cmds = []
        for n, a, v in edits:
            node = self.project.try_find(n) if a == "display" else None
            if isinstance(node, Mesh):          # scripts from before Show Polygons / Alpha took over
                look = mesh_look({"display": v, "alpha": node.alpha})
                cmds += [SetAttr(n, k, x) for k, x in look.items() if getattr(node, k) != x]
            else:
                cmds.append(SetAttr(n, a, v))
        if cmds:
            self.run(Macro(label, cmds))

    def add_constraint(self, kind: str = "distance", point_ids: Iterable[str] = (), name: str = "",
                       **attrs: Any) -> Constraint:
        """Add a solver Constraint of `kind` on the given points. Undoable."""
        c = Constraint(kind=kind, name=name or self.project.unique_name("constraint", "Constraint"))
        c.point_ids = list(point_ids)
        self._add(c, "", attrs)
        return c

    def add_mesh(self, source: str = "primitive:cube", name: str = "", **attrs: Any) -> Mesh:
        """Add a Mesh from a file path or "primitive:<cube|plane|...>". Undoable."""
        base = Path(source).stem if not source.startswith("primitive:") else source.split(":", 1)[1].title()
        m = Mesh(source=source, name=name or self.project.unique_name("mesh", base))
        attrs = mesh_look(attrs)
        for k, v in TDE_MODEL_LOOK.items():       # 3DE's new model: lines over a faint blue fill
            attrs.setdefault(k, v)
        self._add(m, "", attrs)
        return m

    # curves, tracks, locks and results (all undoable)

    def set_curve(self, node_id: str, channel: str, curve: Curve | None) -> None:
        """Set (or with None remove) the animation Curve of a node's channel. Undoable."""
        self.run(SetCurve(node_id, channel, curve))

    def set_locked(self, node_id: str, channels: Iterable[str], locked: bool = True) -> None:
        """Lock or unlock channels against the solver and curve filters. Undoable."""
        self.run(SetLocked(node_id, list(channels), locked))

    def set_track(self, point_id: str, camera_id: str, track: Track2D | None, label: str = "Edit track") -> None:
        """Set (or with None remove) a point's 2D Track2D in one camera. Undoable."""
        self.run(SetTrack(point_id, camera_id, track, label))

    def set_data(self, node_id: str, field: str, value: Any, label: str = "") -> None:
        """Set a non-attribute field of a node (lens distortion dict, lineup, errors...). Undoable."""
        self.run(SetData(node_id, field, value, label))

    def batch(self, label: str, commands: Iterable[Command]) -> None:
        """Run many commands as one undo step (a solve writing all its results)."""
        cmds = list(commands)
        if cmds:
            self.run(Macro(label, cmds))

    def set_footage(self, camera_id: str, path: str, colorspace: str = "") -> "Sequence":
        """Point a camera at an image sequence (any frame of it, or a #### pattern).

        Sets footage, first and last frame, and the input colour space if given,
        as one undo step.
        """
        from rexjaw.core.footage import detect

        seq = detect(path)
        edits: list[tuple[str, str, Any]] = [
            (camera_id, "footage", seq.pattern),
            (camera_id, "layer", ""),
            (camera_id, "first_frame", seq.first),
            (camera_id, "last_frame", seq.last),
        ]
        if colorspace:
            edits.append((camera_id, "input_colorspace", colorspace))
        try:
            from rexjaw.core import image_io

            info = image_io.probe(seq.path(seq.first))
            edits += [(camera_id, "width", info.width), (camera_id, "height", info.height)]
        except OSError:
            pass  # unreadable first frame: size stays as it was
        self.set_attrs(edits, label="Set footage")
        return seq

    def remove(self, node_ids: Iterable[str]) -> None:
        """Remove nodes as one undo step. References to them are cleared."""
        ids = [i for i in dict.fromkeys(node_ids) if i != self.project.id]
        if not ids:
            return
        removing = set(ids)
        # Points inside a group that is also being removed go with the group.
        for g in self.project.groups:
            if g.id in removing:
                removing.update(p.id for p in g.points)
        ids = [i for i in ids if not self._parent_removed(i, removing)]
        cmds: list[Command] = []
        for nid in ids:
            for node, attr in self.project.references_to(nid):
                if node.id not in removing:
                    cmds.append(SetAttr(node.id, attr, ""))
        cmds.extend(RemoveNode(nid) for nid in ids)
        n = len(ids)
        self.run(Macro(f"Remove {n} item{'s' if n != 1 else ''}", cmds))

    def _parent_removed(self, node_id: str, removing: set[str]) -> bool:
        _, _, parent = self.project.locate(node_id)
        return bool(parent) and parent in removing

    def undo(self) -> bool:
        """Undo the last step. Returns False when there is nothing to undo."""
        return self.undo_stack.undo()

    def redo(self) -> bool:
        """Redo the last undone step. Returns False when there is nothing to redo."""
        return self.undo_stack.redo()

    # ------------------------------------------------------------------ queries

    def find(self, node_id: str) -> Node:
        """The node with this id (KeyError if there is none)."""
        return self.project.find(node_id)
