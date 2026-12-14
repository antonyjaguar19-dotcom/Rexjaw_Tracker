"""Phase 4 extension: the Graph Editor and Timeline panels and their actions.

Adds ``window.curves`` (this module's ``CurvesController``), the docks
``dock.graph_editor``, ``dock.deviation_browser`` (3DE's Deviation Browser,
rexjaw.ui.curves.deviation_browser; its menus are in pane_menus) and
``dock.timeline``, and a "Curves" submenu in the View menu. Default hotkeys (Window > Hotkeys edits them):

    Ctrl+G        show the Graph Editor
    Alt+G         frame the selection in the graph editor
    Ctrl+L        lock the selected channels
    Ctrl+Shift+L  unlock the selected channels
    Ctrl+Shift+I  isolate the selected channels (again: show all)
    Alt+B         insert a key at the current frame on the channels shown
    Ctrl+Shift+B  bake the targets to per-frame keys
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
        self.dock_graph = window.add_dock(self.graph, "Curve Editor / Deviation Browser", "dock.graph_editor", Qt.BottomDockWidgetArea,
                                          layouts=("Solving",))
        # one panel, named as 3DE names the window it is showing
        self.graph.mode.currentIndexChanged.connect(lambda _i: self.dock_graph.setWindowTitle(
            "Deviation Browser" if self.graph.mode.currentData() == "deviation" else "Curve Editor"))
        window.playback.frame_changed.connect(self._frame)
        window.browser.selection_changed.connect(self.graph.tree.set_browser_selection)
        self.graph.view.frame_requested.connect(window.playback.seek)
        self.graph.status.connect(lambda m: window.statusBar().showMessage(m, 4000))
        self.graph.set_frame(window.playback.frame)
        # 3DE's Motion Curves and Lineup environments show two Curve Editors
        self.graph2 = GraphEditor(window.session, lambda: window.playback.frame)
        self.dock_graph2 = window.add_dock(self.graph2, "Curve Editor", "dock.graph_editor2", Qt.BottomDockWidgetArea,
                                           layouts=())
        window.browser.selection_changed.connect(self.graph2.tree.set_browser_selection)
        self.graph2.view.frame_requested.connect(window.playback.seek)
        self.graph2.status.connect(lambda m: window.statusBar().showMessage(m, 4000))
        self.graph2.set_frame(window.playback.frame)
        self._deviation_browser()
        self.timeline = None
        try:
            from rexjaw.ui.curves.timeline import Timeline

            self.timeline = Timeline(window, self.graph)
            self.dock_timeline = window.add_dock(self.timeline, "Timeline Editor", "dock.timeline",
                                                 Qt.BottomDockWidgetArea)
        except ImportError:
            self.dock_timeline = None
        self._actions()

    def _frame(self, f: int) -> None:
        self.graph.set_frame(f)
        self.graph2.set_frame(f)
        self.deviation.set_frame(f)

    # ------------------------------------------------------- Deviation Browser

    def _deviation_browser(self) -> None:
        from PySide6.QtGui import QActionGroup

        from rexjaw.ui.curves import deviation_browser as DB

        w = self.window
        b = self.deviation = DB.DeviationBrowser(w.session, w)
        self.dock_deviation = w.add_dock(b, "Deviation Browser", "dock.deviation_browser", Qt.BottomDockWidgetArea,
                                         layouts=("Solving",))
        b.view.frame_requested.connect(w.playback.seek)
        b.points_picked.connect(self.pick_points)
        b.status.connect(lambda m: w.statusBar().showMessage(m, 4000))
        b.view.context_menu_requested.connect(self._deviation_menu)     # right click: the panel's menu
        w.browser.selection_changed.connect(lambda _ids: b._changed())
        if hasattr(w, "active_camera_changed"):
            w.active_camera_changed.connect(lambda _c: b._changed())
        b.set_frame(w.playback.frame)
        reg = w.reg
        reg.add("devb.show", "Deviation Browser", self.show_deviation, "Show the Deviation Browser")
        reg.add("devb.reset_view", "Reset View", b.reset_view, "The shot's frames, 0.00 .. 0.10 px")
        groups = []
        for prefix, choices, labels, current, setter in (
                ("devb.points.", DB.POINT_CURVES, DB.POINT_CURVE_LABELS, b.point_curves, b.set_point_curves),
                ("devb.weights.", DB.WEIGHT_CURVES, DB.WEIGHT_CURVE_LABELS, b.weight_curves, b.set_weight_curves)):
            grp = QActionGroup(w)
            grp.setExclusive(True)
            for c in choices:
                a = reg.add(prefix + c, labels[c], lambda c=c, s=setter: s(c),
                            ("Point deviation curves: " if prefix == "devb.points." else "Point weight curves: ")
                            + labels[c].lower())
                a.setCheckable(True)
                a.setChecked(c == current)
                grp.addAction(a)
            groups.append(grp)
        self.deviation_groups = groups

        def toggle(aid, text, tip, slot, on, default: str = ""):
            a = reg.add(aid, text, lambda: slot(reg[aid].isChecked()), tip, default=default)
            a.setCheckable(True)
            a.setChecked(on)

        toggle("devb.show_average", "Show Average Deviation Curve",
               "The (green) average deviation curve of the current point group in the current camera",
               b.set_show_average, b.view.show_average)
        toggle("devb.show_value", "Show Deviation Value",
               "The average deviation of the current frame, left of the yellow frame cursor",
               b.set_show_value, b.view.show_value)
        reg.add("devb.delete_cvs", "Delete CVs", b.delete_cvs,
                "Delete the selected CVs of the weight curves (dynamic weighting)", default="Backspace")
        for mode, text in (("smooth", "Smooth"), ("broken", "Broken"), ("linear", "Linear")):
            reg.add(f"devb.cv_{mode}", text, lambda m=mode: b.set_cvs(m), f"Set the selected CVs to {text.lower()}")
        reg.add("devb.flatten_tangents", "Flatten Tangents", b.flatten_tangents,
                "Make the tangents of the selected CVs parallel to the frame axis")
        reg.add("devb.smooth_tangents", "Smooth Tangents", b.smooth_tangents,
                "Orient the tangents of the selected CVs from their neighbours, so the curve runs smoothly")
        reg.add("devb.view_all", "View All", b.view_all,
                "Scale and move the display so the whole graph is visible", default="F")
        toggle("devb.sync_panes", "Synchronize With Other Panes",
               "The frame range of the Deviation Browser, Curve Editor and Timeline Editor follow each other",
               b.set_sync_panes, b.sync_panes, default="S")
        toggle("devb.auto_view_all", "View All",
               "Keep the whole graph visible: the display follows every change", b.set_auto_view_all,
               b.auto_view_all)
        # 3DE's bundled scripts of this window (orange in its menus)
        reg.add("devb.recalc", "Recalculate Point Deviation...", self._recalc_deviation,
                "The deviation curves again, from the current camera and point values (no calc)")
        reg.add("devb.reset_curves", "Reset Deviation Curves...", self._reset_deviation,
                "Remove every point's deviation curves")
        reg.add("devb.edit_keys", "Edit Curve Keys...", b.edit_keys, "The selected weight CVs as numbers")
        reg.add("devb.find_max", "Point Max Deviation", b.find_max,
                "Select the point with the largest deviation and go to its frame")
        reg.add("devb.select_all", "Select All", self._devb_select_all,
                "Select all editable weight CVs or visible points in the Deviation Browser", default="Ctrl+A")
        reg.add("devb.deselect_all", "Deselect All", self._devb_deselect_all,
                "Clear CV and point selection from the Deviation Browser", default="Ctrl+Shift+A")
        reg.add("devb.invert_selection", "Invert Selection", self._devb_invert_selection,
                "Invert weight CV or point selection in the Deviation Browser", default="Ctrl+I")

    def _devb_select_all(self) -> None:
        b = self.deviation
        if any(b.view.editable(r) for r in b.view._visible_refs()):
            b.view.select_all()
        ids = list(dict.fromkeys(r.node_id for r in b.view.deviation_refs if r.node_id))
        if ids:
            self.window.browser.select(ids)

    def _devb_deselect_all(self) -> None:
        self.deviation.view.clear_selection()
        self.window.browser.select([])

    def _devb_invert_selection(self) -> None:
        b = self.deviation
        if any(b.view.editable(r) for r in b.view._visible_refs()):
            b.view.invert_selection()
            return
        shown = list(dict.fromkeys(r.node_id for r in b.view.deviation_refs if r.node_id))
        cur = set(self.window.browser.selected_ids())
        self.window.browser.select([i for i in shown if i not in cur])

    def _recalc_deviation(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if QMessageBox.question(self.window, "Recalculate Point Deviation",
                                "Recalculate the deviation curves of all solved points?") == QMessageBox.Yes:
            self.deviation.recalc_deviation()

    def _reset_deviation(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if QMessageBox.question(self.window, "Reset Deviation Curves",
                                "Remove the deviation curves of all points?") == QMessageBox.Yes:
            self.deviation.reset_deviation()

    def _deviation_menu(self, pos) -> None:
        menu = getattr(self.dock_deviation, "title_menu", None)
        if menu is not None:
            menu.exec(pos)

    def show_deviation(self) -> None:
        self.window.open_dock(self.dock_deviation)
        self.dock_deviation.raise_()
        self.deviation.refresh()
        self.deviation.view.setFocus()

    def show_graph(self) -> None:
        self.window.open_dock(self.dock_graph)
        self.dock_graph.raise_()
        self.graph.view.setFocus()

    def _actions(self) -> None:
        w = self.window
        g = self.graph
        g.view.points_picked.connect(self.pick_points)
        menu = w.view_menu.addMenu("Curves")
        items = (
            ("curves.show_graph", "Graph Editor", self.show_graph, "Ctrl+G"),
            ("curves.frame", "Frame Selection in Graph", g.frame_selected, "Alt+G"),
            # F over the Curve Editor (over the image F is Full Frame)
            ("curves.frame_all", "View All Curves", g.view.frame_all, "F"),
            ("curves.lock", "Lock Selected Channels", lambda: g.lock_targets(True), "Ctrl+L"),
            ("curves.unlock", "Unlock Selected Channels", lambda: g.lock_targets(False), "Ctrl+Shift+L"),
            ("curves.isolate", "Isolate Selected Channels", g.tree.toggle_isolate, "Ctrl+Shift+I"),
            ("curves.insert_key", "Insert Key at Current Frame", g.insert_key, "Alt+B"),
            ("curves.bake", "Bake to Per-Frame Keys", lambda: g.run_filter("bake"), "Ctrl+Shift+B"),
            ("curves.smooth", "Smooth Curves (Preview)...", lambda: self._preview("gaussian"), "Ctrl+Shift+F"),
            ("curves.reduce", "Reduce Keys (Preview)...", lambda: self._preview("reduce"), "Ctrl+Shift+D"),
        )
        for aid, text, slot, key in items:
            menu.addAction(w.reg.add(aid, text, slot, default=key))
        menu.addAction(w.reg.add("curves.deviation", "View All Deviation Curves", self.view_all_deviation,
                                 "Deviation of every solved point, with the average"))
        if self.dock_timeline is not None:
            menu.addSeparator()
            menu.addAction(self.dock_timeline.toggleViewAction())
            menu.addAction(w.reg.add("timeline.reset_view", "Reset View", self.timeline.fit,
                                     "The Timeline Editor shows the whole shot again"))

    def view_all_deviation(self) -> None:
        """Deviation Browser: every point of the group, the average, all in view."""
        self.window.reg["devb.points.all"].setChecked(True)
        self.deviation.set_point_curves("all")
        self.show_deviation()
        self.deviation.view_all()

    def pick_points(self, ids: list, add: bool) -> None:
        """Alt+left in the Deviation Browser selects the points of those curves."""
        b = self.window.browser
        b.select(list(dict.fromkeys((b.selected_ids() if add else []) + list(ids))))

    def _preview(self, name: str) -> None:
        self.show_graph()
        self.graph.select_filter(name, preview=True)


def install(window):
    ctl = CurvesController(window)
    window.curves = ctl
    return ctl
