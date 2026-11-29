"""Run a key edit or filter over many channels: preview, then one undo step.

    changes, skipped = edit.compute(project, refs, lambda ref, d: filters.apply(d, "gaussian"))
    # draw `changes` as a preview; nothing in the project has changed
    edit.run(session, refs, fn, "Gaussian smooth")    # apply: one undo step

Locked and read-only channels are never handed to `fn`; they come back in
`skipped`. `fn` may return None to leave a channel alone.
"""
from __future__ import annotations

from typing import Callable, Iterable

from rexjaw.core.curves.channels import ChannelData, ChannelRef, CommitResult, commit, is_writable, read

EditFn = Callable[[ChannelRef, ChannelData | None], "ChannelData | None"]


def compute(project, refs: Iterable[ChannelRef], fn: EditFn, include_empty: bool = False
            ) -> tuple[dict[ChannelRef, ChannelData], list[ChannelRef]]:
    changes: dict[ChannelRef, ChannelData] = {}
    skipped: list[ChannelRef] = []
    for ref in dict.fromkeys(refs):
        if not is_writable(project, ref):
            skipped.append(ref)
            continue
        d = read(project, ref)
        if d is None and not include_empty:
            continue
        new = fn(ref, d)
        if new is not None:
            changes[ref] = new
    return changes, skipped


def run(session, refs: Iterable[ChannelRef], fn: EditFn, label: str, include_empty: bool = False) -> CommitResult:
    changes, skipped = compute(session.project, refs, fn, include_empty)
    res = commit(session, changes, label)
    res.skipped = skipped + res.skipped
    return res
