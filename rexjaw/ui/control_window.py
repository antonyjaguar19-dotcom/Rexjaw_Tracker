"""Shared machinery of RexJaw's copies of 3DE's view windows (Manual
Tracking, Lineup, 3D Orientation, ...): each window owns its options object,
registers its menu entries as actions (so shortcuts work while the menus are
hidden), builds its header menus from nested lists and keeps the check marks
of its exclusive choices in step with the options.

An entry RexJaw cannot do yet is registered without a slot: it stays in its
place, greyed out, with ``NOT_YET`` as its tooltip, and its id is listed in
``pending``. Proxies show 3DE's wording for an action RexJaw already has
(same function, shortcut and check state).
"""
from __future__ import annotations

import re

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QMenu

from rexjaw.ui.menu_look import orange

NOT_YET = "Not in RexJaw yet"


def _plain(text: str) -> str:
    """3DE's names have no keyboard mnemonics: an "&" in them ("Scale & Offset")
    is a character, written "&&" for Qt."""
    return re.sub(r"&&?", "&&", text)


class ControlWindow(QObject):
    """Base of a 3DE view window: ``o`` holds its options."""

    title = ""
    kinds = ("2d",)      # the view kinds whose header shows this window's menus

    def __init__(self, window, options):
        super().__init__(window)
        self.w = window
        self.reg = window.reg
        self.o = options
        self.pending: list[str] = []          # action ids shown greyed out (not in RexJaw yet)
        self._proxies: list[tuple[QAction, QAction]] = []
        self._choices: list[tuple[str, str]] = []   # (action id prefix, option field)
        self._toggles: list[tuple[str, str]] = []   # (action id, option field)

    # ------------------------------------------------------------- actions

    def _changed(self) -> None:
        self.w.viewport.update()

    def _add(self, aid, text, slot=None, checkable=False, key="", tip="", script=False) -> QAction:
        text = _plain(text)
        act = self.reg.add(aid, text, slot or (lambda: None), tip, default=key)
        act.setCheckable(checkable)
        if slot is None:
            act.setEnabled(False)
            act.setToolTip(NOT_YET)
            act.setStatusTip(f"{text.rstrip('.')}: {NOT_YET.lower()}")
            self.pending.append(aid)
        if script:
            orange(act)
        return act

    def _toggle(self, aid, text, field, slot=None, script=False) -> QAction:
        act = self._add(aid, text, lambda: self._set(field, act.isChecked(), slot), checkable=True, script=script)
        act.setChecked(bool(getattr(self.o, field)))
        self._toggles.append((aid, field))
        return act

    def _choice(self, prefix, field, items, slot=None) -> QActionGroup:
        """Exclusive toggles ``prefix + value`` for one option (3DE's radio toggles).
        An item ``(value, text, False)`` is shown but not in RexJaw yet."""
        g = QActionGroup(self)
        g.setExclusive(True)
        for value, text, *rest in items:
            enabled = not rest or rest[0]
            act = self._add(prefix + value, text, (lambda v=value: self._set(field, v, slot)) if enabled else None,
                            checkable=True)
            act.setChecked(getattr(self.o, field) == value)
            g.addAction(act)
        self._choices.append((prefix, field))
        return g

    def _set(self, field, value, slot=None) -> None:
        setattr(self.o, field, value)
        if slot is not None:
            slot()
        self._sync_checks()
        self._changed()

    def _sync_checks(self) -> None:
        a = self.reg.actions
        for prefix, field in self._choices:
            act = a.get(prefix + str(getattr(self.o, field)))
            if act is not None and not act.isChecked():
                act.setChecked(True)
        for aid, field in self._toggles:      # two entries on one option (menu and button) agree
            act = a.get(aid)
            if act is not None and act.isChecked() != bool(getattr(self.o, field)):
                act.setChecked(bool(getattr(self.o, field)))

    def _proxy(self, text: str, aid: str) -> QAction | None:
        """A menu entry with 3DE's wording for an action RexJaw already has
        (same function, same shortcut, same on/off state)."""
        src = self.reg.actions.get(aid)
        if src is None:
            return None
        p = QAction(_plain(text), self)
        p.setCheckable(src.isCheckable())
        p.triggered.connect(lambda _c=False, s=src: s.trigger())
        p.setObjectName(aid)
        self._proxies.append((p, src))
        return p

    def _refresh_proxies(self) -> None:
        for p, src in self._proxies:
            base = p.text().split("\t")[0]
            key = src.shortcut().toString()
            ver = p.property("script_version") or ""
            if ver and key:
                p.setText(f"{base}\t{ver}  ({key})")
            elif ver:
                p.setText(f"{base}\t{ver}")
            elif key:
                p.setText(f"{base}\t{key}")
            else:
                p.setText(base)
            p.setEnabled(src.isEnabled())
            if p.isCheckable():
                p.setChecked(src.isChecked())

    # --------------------------------------------------------------- menus

    def _menu(self, title: str, items, parent=None, script=False) -> QMenu:
        """A menu from a list: action ids, QActions, None (separator) and
        ``(title, items[, orange])`` submenus."""
        m = QMenu(_plain(title), parent or self.w)
        if script:
            orange(m)
        for it in items:
            if it is None:
                m.addSeparator()
            elif isinstance(it, QAction):
                m.addAction(it)
            elif isinstance(it, tuple):
                sub = self._menu(it[0], it[1], m, script=len(it) > 2 and it[2])
                m.addMenu(sub)
            else:
                act = self.reg.actions.get(it)
                if act is not None:
                    m.addAction(act)
        m.aboutToShow.connect(self._refresh_proxies)
        m.aboutToShow.connect(self._sync_checks)
        return m
