"""Script Editor panel: run Python with `session` and `window` in scope.

    Window > Panels > Script Editor, or Tools > Script Editor (F9)
    Tools > Run Script File... (Shift+F9)

The top pane is the code, the bottom pane the output console (print output,
the value of a final expression, tracebacks).  Ctrl+Enter runs the selection,
or everything when nothing is selected.  Ctrl+Up / Ctrl+Down walk the history
of run snippets, which is kept between sessions in the config folder.

Names available to scripts: session, window, project (session.project),
api (rexjaw.api), export (rexjaw.core.export), render (rexjaw.core.render.jobs),
np (numpy).  Code runs on the UI thread, so a script can drive dialogs too;
long work should use the render jobs or BackgroundJob.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.config import config_dir

log = logging.getLogger(__name__)
HISTORY_LIMIT = 200


def script_namespace(window) -> dict:
    import numpy as np

    import rexjaw.api as api
    import rexjaw.core.export as export
    import rexjaw.core.render.jobs as render

    return {"session": window.session, "window": window, "project": window.session.project,
            "api": api, "export": export, "render": render, "np": np, "__name__": "__rexjaw_script__"}


def run_code(code: str, namespace: dict, filename: str = "<script>") -> tuple[bool, str]:
    """Run code; returns (ok, output).  A final bare expression's value is printed."""
    import ast

    buf = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code, filename, "exec")
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, filename, "exec"), namespace)
            if last is not None:
                v = eval(compile(last, filename, "eval"), namespace)
                if v is not None:
                    print(repr(v))
        except SystemExit:
            pass
        except Exception:
            ok = False
            traceback.print_exc()
    return ok, buf.getvalue()


class ScriptEditor(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.namespace = script_namespace(window)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.code = QPlainTextEdit()
        self.code.setFont(mono)
        self.code.setPlaceholderText("# Python. session, window, project, api, export, render, np are defined.\n"
                                     "# Ctrl+Enter runs the selection (or everything).")
        self.output = QPlainTextEdit()
        self.output.setFont(mono)
        self.output.setReadOnly(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.code)
        split.addWidget(self.output)
        split.setSizes([300, 200])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(split, 1)
        row = QHBoxLayout()
        for text, slot in (("Run", self.run), ("Open...", self.open_file), ("Save...", self.save_file),
                           ("Clear Output", self.output.clear)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        QShortcut(QKeySequence("Ctrl+Return"), self.code, self.run, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence("Ctrl+Enter"), self.code, self.run, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence("Ctrl+Up"), self.code, lambda: self.walk(-1), context=Qt.WidgetShortcut)
        QShortcut(QKeySequence("Ctrl+Down"), self.code, lambda: self.walk(1), context=Qt.WidgetShortcut)
        self.history = self._load_history()
        self._pos = len(self.history)

    # history ------------------------------------------------------------
    @staticmethod
    def _history_file():
        return config_dir() / "script_history.json"

    def _load_history(self) -> list[str]:
        try:
            return list(json.loads(self._history_file().read_text(encoding="utf-8")))[-HISTORY_LIMIT:]
        except (OSError, ValueError):
            return []

    def _remember(self, code: str) -> None:
        if not self.history or self.history[-1] != code:
            self.history.append(code)
            self.history = self.history[-HISTORY_LIMIT:]
            try:
                self._history_file().write_text(json.dumps(self.history), encoding="utf-8")
            except OSError:
                pass
        self._pos = len(self.history)

    def walk(self, step: int) -> None:
        if not self.history:
            return
        self._pos = max(0, min(len(self.history), self._pos + step))
        self.code.setPlainText(self.history[self._pos] if self._pos < len(self.history) else "")

    # running ------------------------------------------------------------
    def write(self, text: str) -> None:
        from PySide6.QtGui import QTextCursor

        self.output.moveCursor(QTextCursor.End)
        self.output.insertPlainText(text)
        self.output.ensureCursorVisible()

    def run(self, code: str | None = None, filename: str = "<script editor>") -> bool:
        if code is None:
            cur = self.code.textCursor()
            code = cur.selectedText().replace(" ", "\n") if cur.hasSelection() else self.code.toPlainText()
            if not code.strip():
                return True
            self._remember(code)
        self.namespace["project"] = self.win.session.project
        self.write(f">>> {filename}\n")
        ok, out = run_code(code, self.namespace, filename)
        self.write(out if out.endswith("\n") or not out else out + "\n")
        return ok

    def run_file(self, path: str) -> bool:
        with open(path, encoding="utf-8") as fh:
            code = fh.read()
        ns_file = self.namespace.get("__file__")
        self.namespace["__file__"] = path
        try:
            return self.run(code, path)
        finally:
            if ns_file is None:
                self.namespace.pop("__file__", None)
            else:
                self.namespace["__file__"] = ns_file

    def open_file(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Open script", "", "Python (*.py)")
        if p:
            with open(p, encoding="utf-8") as fh:
                self.code.setPlainText(fh.read())

    def save_file(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save script", "", "Python (*.py)")
        if p:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(self.code.toPlainText())


def show_editor(window, editor, dock) -> None:
    dock.show()
    dock.raise_()
    editor.code.setFocus()


def run_script_file(window, editor, dock) -> None:
    p, _ = QFileDialog.getOpenFileName(window, "Run Python script", "", "Python (*.py)")
    if p:
        show_editor(window, editor, dock)
        editor.run_file(p)


def install(window):
    editor = ScriptEditor(window)
    dock = window.add_dock(editor, "Script Editor", "dock.script_editor", Qt.BottomDockWidgetArea, layouts=())
    reg = window.reg
    m = window.tools_menu
    m.addAction(reg.add("pipeline.script_editor", "&Script Editor", lambda: show_editor(window, editor, dock),
                        "Python script editor with session and window in scope", default="F9"))
    m.addAction(reg.add("pipeline.run_script", "Run Script &File...", lambda: run_script_file(window, editor, dock),
                        "Run a Python file with session and window in scope", default="Shift+F9"))
    m.addSeparator()
    return {"editor": editor, "dock": dock}
