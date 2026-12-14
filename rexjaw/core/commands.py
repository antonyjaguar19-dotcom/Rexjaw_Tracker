"""Undoable commands and the undo stack. Every change to a Project goes through here."""
from __future__ import annotations

import copy
from typing import Any, Callable

from rexjaw.core.scene import Curve, Node, Project, Track2D  # noqa: F401


def _check_no_cycle(project: Project, group_id: str, new_parent: str) -> None:
    """Refuse a pivot parent that would make the pivot its own ancestor."""
    seen = {group_id}
    cur = new_parent
    while cur:
        if cur in seen:
            raise ValueError("pivot parent would create a loop")
        seen.add(cur)
        cur = getattr(project.try_find(cur), "pivot_parent_id", "")


class Command:
    label: str = "Edit"

    def do(self, project: Project) -> None:
        raise NotImplementedError

    def undo(self, project: Project) -> None:
        raise NotImplementedError


class AddNode(Command):
    """Insert a node into its container (at `index`, or at the end)."""

    def __init__(self, node: Node, parent_id: str = "", index: int | None = None):
        self.node = node
        self.parent_id = parent_id
        self.index = index
        self.label = f"Add {node.KIND} {node.name}"

    def do(self, project: Project) -> None:
        lst = project.container(self.node.KIND, self.parent_id)
        if self.index is None or self.index > len(lst):
            self.index = len(lst)
        lst.insert(self.index, self.node)

    def undo(self, project: Project) -> None:
        lst = project.container(self.node.KIND, self.parent_id)
        del lst[self.index]


class RemoveNode(Command):
    """Remove a node; undo puts it back at the same place."""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.node: Node | None = None
        self.parent_id = ""
        self.index = -1
        self.label = "Remove"

    def do(self, project: Project) -> None:
        lst, self.index, self.parent_id = project.locate(self.node_id)
        self.node = lst.pop(self.index)
        self.label = f"Remove {self.node.KIND} {self.node.name}"

    def undo(self, project: Project) -> None:
        assert self.node is not None
        project.container(self.node.KIND, self.parent_id).insert(self.index, self.node)


class SetAttr(Command):
    """Set one attribute on one node. The value is validated by the node's AttrSpec."""

    def __init__(self, node_id: str, attr: str, value: Any):
        self.node_id = node_id
        self.attr = attr
        self.value = value
        self.old: Any = None
        self.label = f"Set {attr}"

    def do(self, project: Project) -> None:
        node = project.find(self.node_id)
        spec = node.spec(self.attr)
        if spec.readonly:
            raise ValueError(f"{node.KIND}.{self.attr} is read-only")
        new = spec.coerce(self.value)
        if spec.kind == "ref" and new:
            target = project.try_find(new)
            if target is None or target.KIND != spec.ref_kind:
                raise ValueError(f"{self.attr}: {new!r} is not a {spec.ref_kind}")
        if self.attr == "pivot_parent_id" and new:
            _check_no_cycle(project, node.id, new)
        self.old = copy.deepcopy(getattr(node, self.attr))
        setattr(node, self.attr, new)
        # a survey position typed in no longer comes from where it came from
        self.old_source = None
        if self.attr == "survey_pos" and hasattr(node, "survey_source") and new != self.old:
            self.old_source = node.survey_source
            node.survey_source = ""

    def undo(self, project: Project) -> None:
        node = project.find(self.node_id)
        setattr(node, self.attr, self.old)
        if getattr(self, "old_source", None) is not None:
            node.survey_source = self.old_source


class SetCurve(Command):
    """Set (or remove, with None) an animation curve on a node channel."""

    def __init__(self, node_id: str, channel: str, curve: "Curve | None"):
        self.node_id, self.channel = node_id, channel
        self.curve = None if curve is None else curve.copy()
        self.old = None
        self.label = f"Set curve {channel}"

    def do(self, project: Project) -> None:
        node = project.find(self.node_id)
        self.old = node.curves.get(self.channel)
        if self.curve is None:
            node.curves.pop(self.channel, None)
        else:
            node.curves[self.channel] = self.curve.copy()

    def undo(self, project: Project) -> None:
        node = project.find(self.node_id)
        if self.old is None:
            node.curves.pop(self.channel, None)
        else:
            node.curves[self.channel] = self.old


class SetLocked(Command):
    """Lock or unlock channels on a node (locked channels are never changed by
    the solver or by curve filters)."""

    def __init__(self, node_id: str, channels: list[str], locked: bool):
        self.node_id, self.channels, self.locked = node_id, list(channels), locked
        self.old: set[str] = set()
        self.label = ("Lock " if locked else "Unlock ") + ", ".join(channels)

    def do(self, project: Project) -> None:
        node = project.find(self.node_id)
        self.old = set(node.locked)
        if self.locked:
            node.locked |= set(self.channels)
        else:
            node.locked -= set(self.channels)

    def undo(self, project: Project) -> None:
        project.find(self.node_id).locked = set(self.old)


class SetTrack(Command):
    """Set (or remove, with None) a point's 2D track in one camera."""

    def __init__(self, point_id: str, camera_id: str, track: "Track2D | None", label: str = "Edit track"):
        self.point_id, self.camera_id = point_id, camera_id
        self.track = None if track is None else track.copy()
        self.old = None
        self.label = label

    def do(self, project: Project) -> None:
        p = project.find(self.point_id)
        self.old = p.tracks.get(self.camera_id)
        if self.track is None:
            p.tracks.pop(self.camera_id, None)
        else:
            p.tracks[self.camera_id] = self.track.copy()

    def undo(self, project: Project) -> None:
        p = project.find(self.point_id)
        if self.old is None:
            p.tracks.pop(self.camera_id, None)
        else:
            p.tracks[self.camera_id] = self.old


class SetData(Command):
    """Replace a non-attribute field of a node (point errors, constraint point
    ids, mesh lineup points, project extra settings...). Value is deep-copied."""

    def __init__(self, node_id: str, field: str, value, label: str = ""):
        self.node_id, self.field = node_id, field
        self.value = copy.deepcopy(value)
        self.old = None
        self.label = label or f"Set {field}"

    def do(self, project: Project) -> None:
        node = project.find(self.node_id)
        if not hasattr(node, self.field):
            raise KeyError(f"{node.KIND} has no field {self.field!r}")
        self.old = copy.deepcopy(getattr(node, self.field))
        setattr(node, self.field, copy.deepcopy(self.value))

    def undo(self, project: Project) -> None:
        setattr(project.find(self.node_id), self.field, self.old)


class SetResult(Command):
    """Write a solver result to a node, bypassing read-only flags (pos, solved,
    error_px on points; attributes the solver owns). Value is validated by the spec."""

    def __init__(self, node_id: str, attr: str, value):
        self.node_id, self.attr, self.value = node_id, attr, value
        self.old = None
        self.label = f"Solve {attr}"

    def do(self, project: Project) -> None:
        node = project.find(self.node_id)
        new = node.spec(self.attr).coerce(self.value)
        self.old = copy.deepcopy(getattr(node, self.attr))
        setattr(node, self.attr, new)

    def undo(self, project: Project) -> None:
        setattr(project.find(self.node_id), self.attr, self.old)


class Macro(Command):
    """Several commands as one undo step. A failure part-way rolls back what ran."""

    def __init__(self, label: str, commands: list[Command]):
        self.label = label
        self.commands = list(commands)

    def do(self, project: Project) -> None:
        done: list[Command] = []
        try:
            for c in self.commands:
                c.do(project)
                done.append(c)
        except Exception:
            for c in reversed(done):
                c.undo(project)
            raise

    def undo(self, project: Project) -> None:
        for c in reversed(self.commands):
            c.undo(project)


class UndoStack:
    """Linear undo history with a clean (saved) marker and change listeners."""

    def __init__(self, project: Project, limit: int = 1000):
        self.project = project
        self.limit = max(1, int(limit))
        self._done: list[Command] = []
        self._undone: list[Command] = []
        self._clean: int | None = 0  # len(_done) at last save; None = unreachable
        self._listeners: list[Callable[[], None]] = []

    # ---------------------------------------------------------------- listeners

    def subscribe(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def _notify(self) -> None:
        for fn in list(self._listeners):
            try:
                fn()
            except RuntimeError as e:
                # a listener on a window that has been closed and deleted (Qt says
                # "already deleted"): drop it instead of failing every later change
                if "already deleted" not in str(e):
                    raise
                self._listeners = [f for f in self._listeners if f is not fn]

    # ------------------------------------------------------------------- stack

    def push(self, cmd: Command) -> Command:
        cmd.do(self.project)  # raises before anything is recorded
        self._done.append(cmd)
        if self._clean is not None and self._clean >= len(self._done):
            self._clean = None  # the saved state was in the redo branch
        self._undone.clear()
        if len(self._done) > self.limit:
            drop = len(self._done) - self.limit
            del self._done[:drop]
            if self._clean is not None:
                self._clean = self._clean - drop if self._clean >= drop else None
        self._notify()
        return cmd

    def undo(self) -> bool:
        if not self._done:
            return False
        cmd = self._done.pop()
        cmd.undo(self.project)
        self._undone.append(cmd)
        self._notify()
        return True

    def redo(self) -> bool:
        if not self._undone:
            return False
        cmd = self._undone.pop()
        cmd.do(self.project)
        self._done.append(cmd)
        self._notify()
        return True

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()
        self._clean = 0
        self._notify()

    # ------------------------------------------------------------------- state

    @property
    def can_undo(self) -> bool:
        return bool(self._done)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    @property
    def undo_label(self) -> str:
        return self._done[-1].label if self._done else ""

    @property
    def redo_label(self) -> str:
        return self._undone[-1].label if self._undone else ""

    @property
    def depth(self) -> int:
        return len(self._done)

    def set_clean(self) -> None:
        self._clean = len(self._done)
        self._notify()

    @property
    def is_clean(self) -> bool:
        return self._clean == len(self._done)
