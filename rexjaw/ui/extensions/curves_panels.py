"""Phase 4 extension: the Graph Editor and Timeline panels and their actions.

Adds ``window.curves`` (this module's ``CurvesController``), the docks
``dock.graph_editor`` and ``dock.timeline`` (both at the bottom), and a
"Curves" submenu in the View menu. Default hotkeys (Window > Hotkeys edits them):

    Ctrl+G        show the Graph Editor
    Alt+G         frame the selection in the graph editor
    Ctrl+L        lock the selected channels
    Ctrl+Shift+L  unlock the selected channels
    Ctrl+Shift+I  isolate the selected channels (again: show all)
    Alt+B         insert a key at the current frame on the channels shown
    Ctrl+B        bake the targets to per-frame keys
    Ctrl+Shift+F  Gaussian smooth with preview (Apply / Cancel in the panel)
    Ctrl+Shift+D  reduce keys with preview
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt

from rexjaw.ui.curves.graph_editor import GraphEditor


class CurvesController(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.graph = GraphEditor(window.session, lambda: window.playback.frame)
        self.dock_graph = window.add_dock(self.graph, "Graph Editor", "dock.graph_editor", Qt.BottomDockWidgetArea,
                                          layouts=("Solving",))
        window.playback.frame_changed.connect(self._frame)
        window.browser.selection_changed.connect(self.graph.tree.set_browser_selection)
        self.graph.view.frame_requested.connect(window.playback.seek)
        self.graph.status.connect(lambda m: window.statusBar().showMessage(m, 4000))
        self.graph.set_frame(window.playback.frame)
        self.timeline = None
        try:
            from rexjaw.ui.curves.timeline import Timeline

            self.timeline = Timeline(window, self.graph)
            self.dock_timeline = window.add_dock(self.timeline, "Timeline", "dock.timeline",
                                                 Qt.BottomDockWidgetArea)
        except ImportError:
            self.dock_timeline = None
        self._actions()

    def _frame(self, f: int) -> None:
        self.graph.set_frame(f)

    def show_graph(self) -> None:
        self.dock_graph.show()
        self.dock_graph.raise_()
        self.graph.view.setFocus()

    def _actions(self) -> None:
        w = self.window
        g = self.graph
        menu = w.view_menu.addMenu("Curves")
        items = (
            ("curves.show_graph", "Graph Editor", self.show_graph, "Ctrl+G"),
            ("curves.frame", "Frame Selection in Graph", g.frame_selected, "Alt+G"),
            ("curves.lock", "Lock Selected Channels", lambda: g.lock_targets(True), "Ctrl+L"),
            ("curves.unlock", "Unlock Selected Channels", lambda: g.lock_targets(False), "Ctrl+Shift+L"),
            ("curves.isolate", "Isolate Selected Channels", g.tree.toggle_isolate, "Ctrl+Shift+I"),
            ("curves.insert_key", "Insert Key at Current Frame", g.insert_key, "Alt+B"),
            ("curves.bake", "Bake to Per-Frame Keys", lambda: g.run_filter("bake"), "Ctrl+B"),
            ("curves.smooth", "Smooth Curves (Preview)...", lambda: self._preview("gaussian"), "Ctrl+Shift+F"),
            ("curves.reduce", "Reduce Keys (Preview)...", lambda: self._preview("reduce"), "Ctrl+Shift+D"),
        )
        for aid, text, slot, key in items:
            menu.addAction(w.reg.add(aid, text, slot, default=key))
        if self.dock_timeline is not None:
            menu.addSeparator()
            menu.addAction(self.dock_timeline.toggleViewAction())

    def _preview(self, name: str) -> None:
        self.show_graph()
        self.graph.select_filter(name, preview=True)


def install(window):
    ctl = CurvesController(window)
    window.curves = ctl
    return ctl
