"""Solve range: the frames the solver should use, separate from the playback
In/Out. Stored as ``Project.extra["solve_range"] = [first, last]`` (shot
frames, inclusive). No entry means "the whole shot" (the active camera's
footage range). The solver team reads it with ``solve_range(project, camera)``.
"""
from __future__ import annotations

import copy

from rexjaw.core.commands import Command
from rexjaw.core.scene import Project

KEY = "solve_range"


class SetExtraKey(Command):
    """Set (or remove, with None) one key of Project.extra; undo restores only that key."""

    def __init__(self, key: str, value, label: str = ""):
        self.key, self.value = key, copy.deepcopy(value)
        self.had, self.old = False, None
        self.label = label or f"Set {key}"

    def do(self, project: Project) -> None:
        self.had = self.key in project.extra
        self.old = copy.deepcopy(project.extra.get(self.key))
        if self.value is None:
            project.extra.pop(self.key, None)
        else:
            project.extra[self.key] = copy.deepcopy(self.value)

    def undo(self, project: Project) -> None:
        if self.had:
            project.extra[self.key] = self.old
        else:
            project.extra.pop(self.key, None)


def solve_range(project: Project, camera=None) -> tuple[int, int]:
    """(first, last) solve frames; the camera's range when none is set."""
    r = project.extra.get(KEY)
    if isinstance(r, (list, tuple)) and len(r) == 2:
        a, b = int(r[0]), int(r[1])
        return (a, b) if a <= b else (b, a)
    if camera is not None:
        return int(camera.first_frame), int(camera.last_frame)
    return 1, 100


def has_solve_range(project: Project) -> bool:
    return KEY in project.extra


def set_solve_range_cmd(first: int | None, last: int | None = None) -> SetExtraKey:
    """Command setting the solve range; first=None clears it (whole shot)."""
    if first is None:
        return SetExtraKey(KEY, None, "Clear solve range")
    a, b = sorted((int(first), int(last if last is not None else first)))
    return SetExtraKey(KEY, [a, b], "Solve range")
