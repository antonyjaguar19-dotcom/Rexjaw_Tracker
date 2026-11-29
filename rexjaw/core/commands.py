"""Undoable commands and the undo stack. Every change to a Project goes through here."""
from __future__ import annotations

import copy
from typing import Any, Callable

from rexjaw.core.scene import Node, Project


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
            fn()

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
