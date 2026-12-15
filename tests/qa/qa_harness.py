"""QA harness: drive the real MainWindow and check every control.

Used by tests/qa/test_ui_sweep.py (offscreen) and tools/qa_gui_check.py (desktop).

Pieces:
  ErrorTrap   - collects exceptions raised inside Qt slots (sys.excepthook),
                ERROR/CRITICAL log records and Qt critical messages.
  Dialogs     - replaces every blocking dialog (file, message, input, colour,
                QDialog.exec, QMenu.exec) with scripted answers and records
                what was asked.
  Driver      - runs one interaction, then checks: nothing raised, and if the
                project changed there is exactly one new undo step, undo
                restores the previous state and redo restores the new one.
  discover_*  - lists registered actions, menu entries and the interactive
                widgets of a panel, so new features are covered automatically.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QPointF, Qt, qInstallMessageHandler, QtMsgType
from PySide6.QtGui import QAction, QColor, QKeySequence, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QKeySequenceEdit,
    QLineEdit,
    QListWidget,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTabBar,
    QTextEdit,
    QTreeWidget,
    QWidget,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rexjaw.ui.qt_safe import top_level_widgets  # noqa: E402

# Errors that are expected in the offscreen test platform (no OpenGL there).
OFFSCREEN_IGNORE = (
    r"OpenGL 3\.3 is not available",
    r"could not create.*(GL|context)",
    r"QOpenGLWidget",
)


# ============================================================== error capture


class ErrorTrap(logging.Handler):
    def __init__(self, ignore: tuple[str, ...] = ()):
        super().__init__(level=logging.ERROR)
        self.items: list[str] = []
        self.qt_warnings: list[str] = []
        self.ignore = [re.compile(p, re.I) for p in ignore]
        self._old_hook = None

    def _ignored(self, msg: str) -> bool:
        return any(p.search(msg) for p in self.ignore)

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        kind = record.levelname
        if record.exc_info:
            msg += "\n" + "".join(traceback.format_exception(*record.exc_info))
            kind = "EXCEPTION"
        if not self._ignored(msg):
            self.items.append(f"log {kind} {record.name}: {msg}")

    def _hook(self, et, ev, tb) -> None:
        msg = "".join(traceback.format_exception(et, ev, tb))
        if not self._ignored(msg):
            self.items.append("uncaught exception in a Qt slot:\n" + msg)

    def _qt(self, mode, _ctx, msg) -> None:
        if mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            if not self._ignored(msg):
                self.items.append(f"Qt critical: {msg}")
        elif mode == QtMsgType.QtWarningMsg:
            self.qt_warnings.append(msg)

    def install(self) -> "ErrorTrap":
        self._old_hook = sys.excepthook
        sys.excepthook = self._hook
        logging.getLogger().addHandler(self)
        qInstallMessageHandler(self._qt)
        return self

    def uninstall(self) -> None:
        if self._old_hook is not None:
            sys.excepthook = self._old_hook
        logging.getLogger().removeHandler(self)
        qInstallMessageHandler(None)

    def take(self) -> list[str]:
        out, self.items = self.items, []
        return out


def log_panel_errors(win, since: int = 0) -> tuple[list[str], int]:
    """Error lines the Log panel shows after line `since`, and the new line count."""
    lines = win.log_panel.view.toPlainText().splitlines()
    if len(lines) < since:   # cleared
        since = 0
    new = [l for l in lines[since:] if re.search(r"\b(ERROR|CRITICAL)\b", l)]
    return new, len(lines)


# =============================================================== dialogs


def _has(buttons, b) -> bool:
    try:
        return bool(buttons & b)
    except TypeError:
        return int(buttons) & int(b) != 0


class Dialogs:
    """Scripted answers for every blocking dialog.

    file_answers: list of (regex over 'caption | filter', path) for open dialogs.
    Unmatched open dialogs are cancelled (and recorded as 'unscripted').
    Save dialogs get a fresh path in `workdir/saved` with the filter's extension.
    """

    def __init__(self, workdir: Path):
        self.workdir = Path(workdir)
        (self.workdir / "saved").mkdir(parents=True, exist_ok=True)
        (self.workdir / "dirs").mkdir(parents=True, exist_ok=True)
        self.file_answers: list[tuple[str, str]] = []
        self.dir_answers: list[tuple[str, str]] = []
        self.cancel_all = False
        self.button_policy = ["Discard", "Yes", "Ok", "Save", "Open", "Apply"]
        self.title_answers: list[tuple[str, Any]] = []   # (regex on title, StandardButton)
        self.text_answer: str | None = None
        self.dialog_handlers: dict[str, Callable[[QDialog], int]] = {}
        self.exercise = True          # poke the controls of unknown dialogs before accepting
        self.exercise_fn: Callable[[QDialog], None] | None = None
        self.accept_unknown = True
        self.seen: list[dict] = []
        self.saved_files: list[Path] = []
        self._orig: list[tuple[type, str, Any]] = []
        self._n = 0
        self._depth = 0

    # ---------------------------------------------------------------- helpers
    def _rec(self, kind: str, **kw) -> None:
        self.seen.append({"kind": kind, **{k: str(v) for k, v in kw.items()}})

    def take(self) -> list[dict]:
        out, self.seen = self.seen, []
        return out

    @staticmethod
    def _args(args, kwargs, names):
        vals = dict(zip(names, args))
        vals.update(kwargs)
        return vals

    def _pick_open(self, caption: str, filt: str) -> str:
        if self.cancel_all:
            return ""
        key = f"{caption} | {filt}"
        for rx, path in self.file_answers:
            if re.search(rx, key, re.I):
                return str(path)
        self._rec("unscripted_open", caption=caption, filter=filt)
        return ""

    def _save_path(self, caption: str, filt: str, start: str) -> str:
        if self.cancel_all:
            return ""
        self._n += 1
        m = re.search(r"\*(\.[A-Za-z0-9_.]+)", filt or "")
        ext = m.group(1) if m else (Path(start).suffix if start and Path(start).suffix else ".dat")
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", caption or "file").strip("_").lower() or "file"
        p = self.workdir / "saved" / f"qa_{self._n:03d}_{stem}{ext}"
        self.saved_files.append(p)
        return str(p)

    def _button(self, title: str, buttons, default=None):
        for rx, ans in self.title_answers:
            if re.search(rx, title or "", re.I):
                return ans
        for name in self.button_policy:
            b = getattr(QMessageBox.StandardButton, name)
            if _has(buttons, b):
                return b
        return default if default not in (None, QMessageBox.NoButton) else QMessageBox.Ok

    # ---------------------------------------------------------------- patches
    def _patch(self, cls, name, fn, static=True) -> None:
        self._orig.append((cls, name, cls.__dict__.get(name, getattr(cls, name, None))))
        setattr(cls, name, staticmethod(fn) if static else fn)

    def install(self) -> "Dialogs":
        D = self

        def get_open(*a, **k):
            v = D._args(a, k, ("parent", "caption", "dir", "filter"))
            D._rec("open_file", caption=v.get("caption", ""), filter=v.get("filter", ""))
            p = D._pick_open(v.get("caption", ""), v.get("filter", ""))
            return p, v.get("filter", "")

        def get_opens(*a, **k):
            p, f = get_open(*a, **k)
            return ([p] if p else []), f

        def get_save(*a, **k):
            v = D._args(a, k, ("parent", "caption", "dir", "filter"))
            D._rec("save_file", caption=v.get("caption", ""), filter=v.get("filter", ""))
            return D._save_path(v.get("caption", ""), v.get("filter", ""), v.get("dir", "")), v.get("filter", "")

        def get_dir(*a, **k):
            v = D._args(a, k, ("parent", "caption", "dir"))
            D._rec("open_dir", caption=v.get("caption", ""))
            if D.cancel_all:
                return ""
            for rx, path in D.dir_answers:
                if re.search(rx, v.get("caption", ""), re.I):
                    return str(path)
            D._n += 1
            d = D.workdir / "dirs" / f"dir_{D._n:03d}"
            d.mkdir(parents=True, exist_ok=True)
            return str(d)

        for name, fn in (("getOpenFileName", get_open), ("getOpenFileNames", get_opens),
                         ("getSaveFileName", get_save), ("getExistingDirectory", get_dir)):
            self._patch(QFileDialog, name, fn)

        def mb(kind):
            def f(*a, **k):
                v = D._args(a, k, ("parent", "title", "text", "buttons", "defaultButton"))
                D._rec(kind, title=v.get("title", ""), text=v.get("text", ""))
                if kind == "question":
                    btns = v.get("buttons", QMessageBox.Yes | QMessageBox.No)
                else:
                    btns = v.get("buttons", QMessageBox.Ok)
                return D._button(v.get("title", ""), btns, v.get("defaultButton"))
            return f

        for kind in ("question", "information", "warning", "critical"):
            self._patch(QMessageBox, kind, mb(kind))
        self._patch(QMessageBox, "about", lambda *a, **k: D._rec("about"))
        self._patch(QMessageBox, "aboutQt", lambda *a, **k: D._rec("aboutQt"))

        def mb_exec(box):
            D._rec("messagebox", title=box.windowTitle(), text=box.text())
            b = D._button(box.windowTitle(), box.standardButtons())
            btn = box.button(b) if b is not None else None
            if btn is not None:
                box.setProperty("_qa_clicked", int(b.value) if hasattr(b, "value") else int(b))
            return b

        self._patch(QMessageBox, "exec", mb_exec, static=False)

        def text_ans(default):
            return D.text_answer if D.text_answer is not None else (default or "QA text")

        def get_text(*a, **k):
            v = D._args(a, k, ("parent", "title", "label", "echo", "text"))
            D._rec("input_text", title=v.get("title", ""), label=v.get("label", ""))
            return ("", False) if D.cancel_all else (text_ans(v.get("text", "")), True)

        def get_int(*a, **k):
            v = D._args(a, k, ("parent", "title", "label", "value", "minValue", "maxValue", "step"))
            D._rec("input_int", title=v.get("title", ""), label=v.get("label", ""))
            return (int(v.get("value", 0)), not D.cancel_all)

        def get_double(*a, **k):
            v = D._args(a, k, ("parent", "title", "label", "value", "minValue", "maxValue", "decimals"))
            D._rec("input_double", title=v.get("title", ""), label=v.get("label", ""))
            return (float(v.get("value", 0.0)), not D.cancel_all)

        def get_item(*a, **k):
            v = D._args(a, k, ("parent", "title", "label", "items", "current", "editable"))
            D._rec("input_item", title=v.get("title", ""), label=v.get("label", ""))
            items = list(v.get("items", []) or [""])
            cur = int(v.get("current", 0) or 0)
            return (items[min(cur, len(items) - 1)], not D.cancel_all)

        def get_multi(*a, **k):
            v = D._args(a, k, ("parent", "title", "label", "text"))
            D._rec("input_multiline", title=v.get("title", ""))
            return (text_ans(v.get("text", "")), not D.cancel_all)

        for name, fn in (("getText", get_text), ("getInt", get_int), ("getDouble", get_double),
                         ("getItem", get_item), ("getMultiLineText", get_multi)):
            self._patch(QInputDialog, name, fn)

        def get_color(*a, **k):
            D._rec("color")
            return QColor() if D.cancel_all else QColor("#33aa77")

        self._patch(QColorDialog, "getColor", get_color)

        def dlg_exec(dlg):
            name = type(dlg).__name__
            D._rec("dialog", cls=name, title=dlg.windowTitle())
            if D.cancel_all:
                return QDialog.Rejected
            h = D.dialog_handlers.get(name)
            if h is not None:
                return h(dlg)
            if D.exercise and D.exercise_fn is not None and D._depth < 1:
                D._depth += 1
                try:
                    D.exercise_fn(dlg)
                finally:
                    D._depth -= 1
            if not shiboken6.isValid(dlg):
                return QDialog.Rejected
            return QDialog.Accepted if D.accept_unknown else QDialog.Rejected

        self._patch(QDialog, "exec", dlg_exec, static=False)
        if hasattr(QDialog, "exec_"):
            self._patch(QDialog, "exec_", dlg_exec, static=False)

        def menu_exec(*a, **k):
            m = a[0] if a and isinstance(a[0], QMenu) else None
            acts = m.actions() if m is not None else (a[0] if a else [])
            D._rec("menu", items=" | ".join(x.text() for x in acts if not x.isSeparator()))
            return None

        self._patch(QMenu, "exec", menu_exec, static=False)
        if hasattr(QMenu, "exec_"):
            self._patch(QMenu, "exec_", menu_exec, static=False)

        # A class-attribute patch does not reach QMenu.exec on plain QMenu instances in
        # this PySide6 (the C++ overload set wins), so the app modules get a QMenu
        # subclass whose Python exec() records the menu instead of blocking.
        class ScriptedMenu(QMenu):
            def exec(self, *a, **k):
                return menu_exec(self, *a, **k)

            exec_ = exec

        self._menu_cls = ScriptedMenu
        self.patch_menu_modules()
        return self

    def patch_menu_modules(self) -> None:
        """Swap QMenu for the scripted subclass in every loaded rexjaw module (call again
        after the main window has loaded its extensions)."""
        for name, mod in list(sys.modules.items()):
            if name.startswith("rexjaw") and getattr(mod, "QMenu", None) is QMenu:
                self._orig.append((mod, "QMenu", QMenu))
                setattr(mod, "QMenu", self._menu_cls)

    def uninstall(self) -> None:
        for cls, name, orig in reversed(self._orig):
            setattr(cls, name, orig)
        self._orig.clear()


# ============================================================ project state


def fingerprint(project) -> str:
    """Everything a project holds, as one comparable string."""
    from rexjaw.core.scene import Point

    d = project.to_dict()
    arrays: dict[str, Any] = {}
    for n in project.iter_nodes():
        for ch, c in sorted(n.curves.items()):
            arrays[f"c:{n.id}:{ch}"] = [c.frames.tolist(), np.round(c.values, 9).tolist(), c.interp]
            for extra in ("tangents", "tan_in", "tan_out", "modes"):
                if hasattr(c, extra):
                    arrays[f"c:{n.id}:{ch}:{extra}"] = repr(getattr(c, extra))
        if isinstance(n, Point):
            for cam, t in sorted(n.tracks.items()):
                arrays[f"t:{n.id}:{cam}"] = [t.frames.tolist(), np.round(t.xy, 9).tolist(), t.valid.tolist(),
                                            t.keyed.tolist()]
            for cam, c in sorted(n.errors.items()):
                arrays[f"e:{n.id}:{cam}"] = [c.frames.tolist(), np.round(c.values, 9).tolist()]
    return json.dumps([d, arrays], sort_keys=True, default=repr)


# ================================================================ results


@dataclass
class Check:
    area: str
    control: str
    status: str            # pass | fail | warn | skip
    detail: str = ""
    dialogs: list = field(default_factory=list)


class Report:
    def __init__(self):
        self.checks: list[Check] = []

    def add(self, c: Check) -> Check:
        self.checks.append(c)
        return c

    def by(self, status: str) -> list[Check]:
        return [c for c in self.checks if c.status == status]

    def summary(self) -> str:
        n = {s: len(self.by(s)) for s in ("pass", "fail", "warn", "skip")}
        lines = [f"{len(self.checks)} checks: {n['pass']} pass, {n['fail']} fail, {n['warn']} warn, {n['skip']} skip"]
        for c in self.checks:
            if c.status in ("fail", "warn"):
                lines.append(f"  [{c.status.upper()}] {c.area} :: {c.control}: {c.detail[:900]}")
        return "\n".join(lines)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(c) for c in self.checks], indent=1), encoding="utf-8")


# ================================================================= driver


def settle(ms: int = 0) -> None:
    QCoreApplication.processEvents()
    if ms:
        QTest.qWait(ms)
    QCoreApplication.processEvents()


class Driver:
    """Runs interactions on a window and checks errors and undo/redo."""

    def __init__(self, win, trap: ErrorTrap, dialogs: Dialogs, report: Report | None = None):
        self.win = win
        self.trap = trap
        self.dialogs = dialogs
        self.report = report or Report()
        self._log_line = 0
        self.wait_ms = 30
        self.max_steps_warn = 1

    def errors(self) -> list[str]:
        errs = self.trap.take()
        try:
            new, self._log_line = log_panel_errors(self.win, self._log_line)
        except RuntimeError:
            new = []
        # The trap already holds the same records; only add panel lines it missed.
        for line in new:
            if not any(line.split("  ", 1)[-1].strip()[:60] in e for e in errs):
                errs.append("Log panel: " + line)
        return errs

    @staticmethod
    def _split(errs: list[str], warns: list[str]) -> list[str]:
        """Plain ERROR log lines are errors the app reported to the user (bad input, a solve
        that cannot start): warnings. Exceptions, tracebacks and Qt criticals are failures."""
        out = []
        for e in errs:
            if e.startswith("log ERROR") or (e.startswith("Log panel:") and "Traceback" not in e):
                warns.append("reported error: " + e.splitlines()[0][:240])
            else:
                out.append(e)
        return out

    def stop_background(self) -> None:
        w = self.win
        try:
            if w.playback.playing:
                w.playback.stop()
        except RuntimeError:
            pass

    def run(self, area: str, control: str, fn: Callable[[], Any], check_undo: bool = True,
            expect_change: bool | None = None) -> Check:
        s = self.win.session
        self.errors()
        self.dialogs.take()
        proj0, fp0, d0 = s.project, fingerprint(s.project), s.undo_stack.depth
        problems: list[str] = []
        warns: list[str] = []
        try:
            fn()
        except Exception:
            problems.append("raised:\n" + traceback.format_exc())
        settle(self.wait_ms)
        self.stop_background()
        problems += self._split(self.errors(), warns)
        dialogs = self.dialogs.take()
        for d in dialogs:
            if d["kind"] == "critical":
                warns.append(f"critical dialog shown: {d.get('title')}: {d.get('text', '')[:200]}")
            if d["kind"] == "unscripted_open":
                warns.append(f"open-file dialog not scripted, cancelled: {d.get('caption')} [{d.get('filter')}]")
        if check_undo and not problems and s.project is proj0:
            fp1, d1 = fingerprint(s.project), s.undo_stack.depth
            changed = fp1 != fp0
            if changed and d1 <= d0:
                problems.append("project changed but no undo step was recorded")
            elif d1 > d0:
                steps = d1 - d0
                if steps > self.max_steps_warn:
                    warns.append(f"{steps} undo steps for one interaction")
                if not changed:
                    warns.append("undo step recorded but the project did not change")
                try:
                    for _ in range(steps):
                        s.undo()
                    settle()
                    if fingerprint(s.project) != fp0:
                        problems.append("undo did not restore the previous state")
                    for _ in range(steps):
                        s.redo()
                    settle()
                    if fingerprint(s.project) != fp1:
                        problems.append("redo did not restore the edited state")
                except Exception:
                    problems.append("undo/redo raised:\n" + traceback.format_exc())
                problems += self._split(self.errors(), warns)
            elif expect_change:
                warns.append("no change to the project")
        status = "fail" if problems else ("warn" if warns else "pass")
        return self.report.add(Check(area, control, status, "\n".join(problems + warns), dialogs))


# ============================================================== discovery


def walk_menus(menu_bar_or_menu, path: str = "") -> list[tuple[str, QAction]]:
    """(path, action) for every entry, filling dynamic menus via aboutToShow."""
    out: list[tuple[str, QAction]] = []
    if isinstance(menu_bar_or_menu, QMenu):
        try:
            menu_bar_or_menu.aboutToShow.emit()
        except Exception:
            pass
        settle()
    for act in list(menu_bar_or_menu.actions()):
        if act.isSeparator():
            continue
        name = act.text().replace("&", "")
        p = f"{path}/{name}" if path else name
        sub = act.menu()
        if sub is not None:
            out.append((p + "/", act))
            out += walk_menus(sub, p)
        else:
            out.append((p, act))
    return out


def label_of(w: QWidget) -> str:
    """Best human name for a widget: text, its form label, tooltip or object name."""
    parts = []
    for getter in ("text", "title", "placeholderText"):
        fn = getattr(w, getter, None)
        if callable(fn):
            try:
                t = fn()
            except TypeError:
                continue
            if t:
                parts.append(str(t).replace("&", ""))
                break
    p = w.parentWidget()
    while p is not None and not parts:
        lay = p.layout()
        if isinstance(lay, QFormLayout):
            lbl = lay.labelForField(w)
            if lbl is not None and hasattr(lbl, "text"):
                parts.append(lbl.text())
            break
        p = p.parentWidget()
    if not parts and w.toolTip():
        parts.append(w.toolTip()[:40])
    if not parts and w.objectName():
        parts.append(w.objectName())
    return f"{type(w).__name__}[{' '.join(parts)[:60]}]"


INTERACTIVE = (QAbstractButton, QComboBox, QAbstractSpinBox, QSlider, QLineEdit, QAbstractItemView,
               QPlainTextEdit, QTextEdit, QTabBar)


def interactive_children(root: QWidget) -> list[QWidget]:
    out = []
    for w in root.findChildren(QWidget):
        if not isinstance(w, INTERACTIVE):
            continue
        if isinstance(w, QLineEdit) and isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
            continue            # the editor inside a spin box or combo box
        if isinstance(w, QKeySequenceEdit) or isinstance(w.parentWidget(), QKeySequenceEdit):
            continue
        if type(w).__name__ in ("QScrollBar",):
            continue
        if isinstance(w, QAbstractButton) and isinstance(w.parentWidget(), QDialogButtonBox):
            continue
        out.append(w)
    return out


def _usable(w: QWidget, root: QWidget) -> bool:
    return shiboken6.isValid(w) and shiboken6.isValid(root) and w.isVisibleTo(root) and w.isEnabled()


def poke_widget(w: QWidget) -> list[Callable[[], None]]:
    """Interactions that exercise one widget the way a user would (each one checked separately)."""
    acts: list[Callable[[], None]] = []
    if isinstance(w, QAbstractButton):
        acts.append(w.click)
        if w.isCheckable():
            acts.append(w.click)          # and back
    elif isinstance(w, QComboBox):
        n = w.count()
        cur = w.currentIndex()
        idx = [i for i in range(n) if i != cur][:4]
        if w.isEditable() and n == 0:
            idx = []
        for i in idx:
            def pick(i=i):
                if i < w.count():
                    w.setCurrentIndex(i)
                    w.activated.emit(i)
                    if hasattr(w, "textActivated"):
                        w.textActivated.emit(w.itemText(i))
            acts.append(pick)
        if cur >= 0 and idx:
            def back(cur=cur):
                if cur < w.count():
                    w.setCurrentIndex(cur)
                    w.activated.emit(cur)
            acts.append(back)
    elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
        if not w.isReadOnly():
            def bump():
                v, step = w.value(), w.singleStep() or 1
                nv = v + step if v + step <= w.maximum() else v - step
                w.setValue(nv)
                w.editingFinished.emit()
            acts.append(bump)
    elif isinstance(w, QAbstractSpinBox):
        if not w.isReadOnly():
            def step():
                w.stepBy(1)
                w.editingFinished.emit()
            acts.append(step)
    elif isinstance(w, QSlider):
        def slide():
            mid = (w.minimum() + w.maximum()) // 2
            w.setValue(mid if mid != w.value() else w.maximum())
            w.sliderReleased.emit()
        acts.append(slide)
    elif isinstance(w, QLineEdit):
        if not w.isReadOnly():
            def type_text():
                old = w.text()
                w.setFocus()
                w.setText((old + "1") if re.fullmatch(r"[-0-9.,\s]+", old or "x") else (old + " qa" if old else "qa"))
                w.editingFinished.emit()
                w.returnPressed.emit()
            acts.append(type_text)
    elif isinstance(w, QTabBar):
        for i in range(min(w.count(), 6)):
            acts.append(lambda i=i: w.setCurrentIndex(i) if i < w.count() else None)
    elif isinstance(w, (QTreeWidget, QTableWidget, QListWidget, QAbstractItemView)):
        model = w.model()
        if model is not None:
            rows = min(model.rowCount(), 3)
            for r in range(rows):
                def sel(r=r):
                    m = w.model()
                    if m is not None and r < m.rowCount():
                        idx = m.index(r, 0)
                        w.setCurrentIndex(idx)
                        rect = w.visualRect(idx)
                        if rect.isValid():
                            QTest.mouseClick(w.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
                acts.append(sel)
    elif isinstance(w, (QPlainTextEdit, QTextEdit)):
        if not w.isReadOnly():
            acts.append(lambda: w.insertPlainText(" "))
    return acts


def sweep_widget_tree(driver: Driver, root: QWidget, area: str, skip: Callable[[QWidget], bool] | None = None,
                      reset: Callable[[], None] | None = None, limit: int = 400) -> int:
    """Poke every interactive child of `root`. Returns the number of interactions run."""
    n = 0
    widgets = interactive_children(root)
    seen_labels: dict[str, int] = {}
    for w in widgets:
        if n >= limit:
            break
        if not _usable(w, root) or (skip is not None and skip(w)):
            continue
        name = label_of(w)
        k = seen_labels.get(name, 0)
        seen_labels[name] = k + 1
        if k:
            name = f"{name}#{k + 1}"
        for i, act in enumerate(poke_widget(w)):
            if not shiboken6.isValid(w) or not shiboken6.isValid(root):
                break
            if reset is not None:
                reset()
            suffix = f" ({i + 1})" if i else ""
            driver.run(area, name + suffix, act)
            n += 1
    return n


def close_stray_windows(win) -> list[str]:
    """Close top-level windows other than the main window. Returns their names."""
    names = []
    for w in top_level_widgets():
        if w is win or not w.isVisible() or isinstance(w, QMenu):
            continue
        if type(w).__name__ in ("QDockWidget",) and w.parent() is win:
            continue
        names.append(f"{type(w).__name__}[{w.windowTitle()}]")
        try:
            w.close()
        except RuntimeError:
            pass
    return names


# =========================================================== input helpers


def wheel(widget: QWidget, pos: QPointF, steps: float = 1.0, modifiers=Qt.NoModifier) -> None:
    gp = QPointF(widget.mapToGlobal(pos.toPoint()))
    ev = QWheelEvent(pos, gp, QPoint(0, 0), QPoint(0, int(120 * steps)), Qt.NoButton, modifiers,
                     Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, ev)


def drag(widget: QWidget, button, a: QPoint, b: QPoint, modifiers=Qt.NoModifier, steps: int = 4) -> None:
    QTest.mousePress(widget, button, modifiers, a)
    for i in range(1, steps + 1):
        p = QPoint(a.x() + (b.x() - a.x()) * i // steps, a.y() + (b.y() - a.y()) * i // steps)
        QTest.mouseMove(widget, p)
    QTest.mouseRelease(widget, button, modifiers, b)


class ShortcutSpy(QObject):
    """Counts QEvent.Shortcut deliveries to actions and swallows them, so a
    hotkey can be checked without running its slot."""

    def __init__(self, actions: dict[str, QAction]):
        super().__init__()
        self.actions = actions
        self.hits: dict[str, int] = {k: 0 for k in actions}
        self.ambiguous: dict[str, int] = {k: 0 for k in actions}
        self._by_obj = {id(a): k for k, a in actions.items()}
        for a in actions.values():
            a.installEventFilter(self)

    def eventFilter(self, obj, ev) -> bool:
        if ev.type() == QEvent.Shortcut:
            k = self._by_obj.get(id(obj))
            if k is not None:
                if ev.isAmbiguous():
                    self.ambiguous[k] += 1
                else:
                    self.hits[k] += 1
                return True
        return False

    def reset(self) -> None:
        for k in self.hits:
            self.hits[k] = 0
            self.ambiguous[k] = 0

    def remove(self) -> None:
        for a in self.actions.values():
            if shiboken6.isValid(a):
                a.removeEventFilter(self)


def send_shortcut(widget: QWidget, seq: QKeySequence) -> None:
    QTest.keySequence(widget, seq)


# ============================================================ fixture data


def write_image(path: Path, rgba: np.ndarray) -> None:
    """Write an image with OpenImageIO directly (not through rexjaw)."""
    import OpenImageIO as oiio

    rgba = np.ascontiguousarray(rgba, np.float32)
    h, w, c = rgba.shape
    out = oiio.ImageOutput.create(str(path))
    fmt = oiio.HALF if str(path).lower().endswith(".exr") else oiio.UINT8
    if not out.open(str(path), oiio.ImageSpec(w, h, c, fmt)):
        raise OSError(out.geterror())
    out.write_image(np.clip(rgba, 0, None) if fmt == oiio.HALF else np.clip(rgba, 0, 1))
    out.close()


def make_footage(folder: Path, name: str = "plate", frames=range(1001, 1013), missing=(1007,),
                 w: int = 160, h: int = 90, ext: str = "exr", seed: int = 1) -> Path:
    """A small textured sequence that slides 1 px per frame, with a gap."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = rng.random((h + 40, w + 40, 3)).astype(np.float32)
    k = np.ones(3, np.float32) / 3
    for ax in (0, 1):
        base = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), ax, base)
    first = None
    for f in frames:
        if f in missing:
            continue
        o = f - frames[0]
        img = base[10 + o // 2: 10 + o // 2 + h, 10 + o: 10 + o + w]
        rgba = np.concatenate([img * 0.8, np.ones((h, w, 1), np.float32)], -1)
        p = folder / f"{name}.{f:04d}.{ext}"
        write_image(p, rgba)
        first = first or p
    return first


def build_fixture_project(path: Path, footage: Path, footage2: Path | None = None) -> Path:
    """A project with every node kind and some data on each, saved to `path`."""
    from rexjaw.api import Session
    from rexjaw.core.scene import Curve, Track2D

    s = Session()
    lens = s.add_lens(focal_mm=35)
    cam = s.add_camera(lens_id=lens.id)
    s.set_footage(cam.id, str(footage))
    cam2 = s.add_camera(name="Witness", lens_id=lens.id, frame_offset=2)
    if footage2 is not None:
        s.set_footage(cam2.id, str(footage2))
    gc = s.add_group("camera", camera_id=cam.id)
    go = s.add_group("object", pivot_pos=(1, 2, 3))
    s.add_group("mocap")
    frames = np.arange(cam.first_frame, cam.last_frame + 1)
    rng = np.random.default_rng(3)
    pts = []
    for g, n in ((gc, 4), (go, 3)):
        for i in range(n):
            p = s.add_point(g.id)
            pts.append(p)
            xy = np.stack([20 + 25 * i + (frames - frames[0]), 30 + 10 * i + 0 * frames], -1).astype(float)
            xy += rng.normal(0, 0.05, xy.shape)
            valid = np.ones(len(frames), bool)
            valid[-2:] = i % 2 == 0
            keyed = np.zeros(len(frames), bool)
            keyed[[0, len(frames) // 2]] = True
            s.set_track(p.id, cam.id, Track2D(frames, xy, valid, keyed))
    s.set_curve(cam.id, "tx", Curve(frames[[0, -1]], [0.0, 10.0], "spline"))
    s.set_curve(cam.id, "ry", Curve(frames[[0, 5, -1]], [0.0, 2.0, 1.0]))
    s.add_constraint("distance", [pts[0].id, pts[1].id], value=100.0)
    s.add_mesh("primitive:cube")
    return s.save(path)


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def now() -> float:
    return time.perf_counter()
