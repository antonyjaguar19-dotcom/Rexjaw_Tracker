"""3DE's Curve Editor, Timeline Editor and Object Browser windows: their
header menus entry for entry as 3DEqualizer4 has them.

The entries are actions (``ce.*``, ``tl.*``, ``ob.*``) so shortcuts work and
the panel headers (pane_menus.PANE_MENUS) can hold them. Where RexJaw already
has the function under its own name, the entry runs that action ("alias");
an entry RexJaw cannot do yet stays in place, greyed out ("Not in RexJaw
yet"). Orange entries are 3DE's bundled scripts. RexJaw's own tools that 3DE
does not have stay at the bottom of a menu, under a separator.

In the studio look the Curve Editor shows what 3DE shows: the curves, the
curve list and View All; RexJaw's tool rows open from Edit > Filter Curves...
and Edit > Transform Curves....
"""
from __future__ import annotations

from dataclasses import dataclass

from rexjaw.ui import pane_menus, theme
from rexjaw.ui.control_window import ControlWindow


@dataclass
class PanelOptions:
    browser_show: str = "all"


class Panels(ControlWindow):
    """Actions of the Curve Editor, Timeline Editor and Object Browser."""

    def __init__(self, window):
        super().__init__(window, PanelOptions())
        cp = window.extensions.get("curves_panels")
        self.graph = getattr(cp, "graph", None)
        self.dock_graph = getattr(cp, "dock_graph", None)
        self._register()
        self._menus()
        if self.graph is not None:
            self._curve_editor_look()

    def _alias(self, aid: str, text: str, src: str, script: bool = False, checkable: bool = False):
        """An entry with 3DE's wording that runs an action RexJaw has (greyed when it is missing)."""
        a = self.reg.actions.get(src)
        act = self._add(aid, text, (lambda s=src: self.reg.actions[s].trigger()) if a is not None else None,
                        script=script)
        if a is not None:
            act.setToolTip(a.toolTip() or a.text().replace("&", ""))
        return act

    # ------------------------------------------------------------- actions

    def _register(self) -> None:
        g, s = self.graph, dict(script=True)
        ok = g is not None

        def gfn(fn):
            return fn if ok else None

        # Curve Editor
        self._add("ce.reset_view", "Reset View", gfn(lambda: g.view.frame_all()))
        self._alias("ce.undo", "Undo", "edit.undo")
        self._alias("ce.redo", "Redo", "edit.redo")
        self._add("ce.select_all", "Select All CVs", gfn(self.select_all_cvs))
        self._add("ce.deselect_all", "Deselect All CVs", gfn(self.deselect_all_cvs))
        self._add("ce.delete_cvs", "Delete CVs", gfn(lambda: g.delete_keys()))
        self._add("ce.cv_smooth", "Smooth", gfn(self.cvs_smooth))
        self._add("ce.cv_broken", "Broken", gfn(lambda: g.set_tangent("broken")))
        self._add("ce.cv_linear", "Linear", gfn(lambda: g.set_tangent("linear")))
        self._add("ce.flatten", "Flatten Tangents", gfn(lambda: g.set_tangent("flat")))
        self._add("ce.smooth_tangents", "Smooth Tangents", gfn(lambda: g.set_tangent("smooth")))
        self._add("ce.fix_v", "Fix CVs Vertically", gfn(lambda: g.lock_frames(True)))
        self._add("ce.unfix_v", "Unfix CVs Vertically", gfn(lambda: g.lock_frames(False)))
        self._add("ce.copy", "Clipboard - Copy Selected CVs", gfn(lambda: g.copy()), **s)
        self._add("ce.paste", "Clipboard - Paste CVs", gfn(lambda: g.paste_in_place()), **s)
        self._add("ce.dyn_keys", "Create Dynamic Distortion Keys", **s)
        self._add("ce.edit_keys", "Edit Curve Keys...", **s)
        self._add("ce.euler", "Euler Flipping Filter", **s)
        self._add("ce.filter", "Filter Curves...", gfn(lambda: g.tool_dialog("filter")), **s)
        self._add("ce.patch", "Patch CVs...", **s)
        self._alias("ce.resample", "Resample Curves...", "curves.bake", **s)
        self._add("ce.reverse", "Reverse Curves...", **s)
        self._add("ce.transform", "Transform Curves...", gfn(lambda: g.tool_dialog("maths")), **s)
        self._add("ce.export", "Export Curves...", **s)
        self._add("ce.import_csv", "Import CSV File...", **s)
        self._add("ce.import", "Import Curves...", **s)
        self._add("ce.show_list", "Show Curve List", gfn(self.toggle_list), checkable=True).setChecked(True)
        for k, text in (("raw", "Show Raw Curves"), ("filtered", "Show Filtered Curves"),
                        ("global", "Show Curves in Global Space")):
            self._add(f"ce.rotpos_{k}", text, checkable=True)
        self._add("ce.show_value", "Show Curve Value", checkable=True)
        self._add("ce.show_tangents", "Show Tangents", checkable=True)
        self._add("ce.va_grid", "Frame Entire Grid", checkable=True)
        a = self._add("ce.va_cvs", "Frame All CVs", gfn(lambda: g.view.frame_all()), checkable=True)
        a.setChecked(True)
        self._add("ce.sync", "Synchronize With Other Panes", checkable=True)
        self._add("ce.rot_consistent", "Make Rotation Curves Consistent")
        self._add("ce.pos_consistent", "Make Position Curves Consistent")
        self._alias("ce.postfilter", "Apply Postfilter", "solve.filter_all", **s)
        self._add("ce.zoom_calc", "Calculate Zoom Curve...")
        self._add("ce.zoom_classic", "Classic 'Frame by Frame' Zoom Curve Fintuning")
        self._add("ce.zoom_consistent", "Make 3D Rot/Pos Curves Consistent")
        self._add("ce.focus_calc", "Calculate Custom Focus Curve...")
        self._add("ce.io_calc", "Calculate Interocular Distance Curve...")
        self._alias("ce.optimize", "Optimize CVs...", "curves.reduce", **s)

        # Timeline Editor
        self._alias("tl.hide_selected", "Hide Selected Points", "mt.hide_selected")
        self._alias("tl.show_selected", "Show Selected Points", "mt.unhide_selected")
        self._alias("tl.show_all", "Show All Points", "mt.unhide_all")
        self._alias("tl.undo", "Undo Curve Editing", "edit.undo")
        self._alias("tl.redo", "Redo Curve Editing", "edit.redo")
        self._alias("tl.delete", "Delete Selected Curves Entirely", "track.delete_curve")
        self._alias("tl.merge", "Merge Curves", "mt.merge_points")
        self._add("tl.split", "Split Curves")
        self._alias("tl.spline", "Spline Curve Segments", "track.interpolate")
        self._alias("tl.delete_segs", "Delete Curve Segments", "track.delete_frame")
        self._alias("tl.set_tracked", "Set Curve Segments To Tracked", "mt.set_tracked")
        self._alias("tl.remove_keys", "Remove Keyframes", "track.delete_key")
        self._alias("tl.toggle_end", "Toggle Endframes", "track.end_here")
        self._add("tl.shift", "Shift Curves...", **s)
        self._add("tl.auto_center", "Auto Center", checkable=True)

        # Object Browser
        self._choice("ob.show.", "browser_show", (
            ("all", "Show All"), ("points", "Show Points of Current Pointgroup Only"),
            ("cameras", "Show Cameras Only"), ("groups", "Show Point Groups Only"),
            ("lenses", "Show Lens Objects Only")), lambda: self.w.browser.set_show_only(self.o.browser_show))
        self._alias("ob.add_camera", "Add Sequence Camera...", "create.camera")
        self._alias("ob.add_reference", "Add Reference Camera...", "create.reference")
        self._alias("ob.add_group", "Add Point Group...", "create.group_camera")
        self._alias("ob.add_lens", "Add Lens...", "create.lens")
        self._alias("ob.delete", "Delete...", "edit.delete")
        self._alias("ob.to_surveyed", "Convert To Surveyed", "or.to_surveyed", **s)
        for aid, text in (("ob.copy_ref", "Copy Current Frame to Reference Frame"),
                          ("ob.dup_camera", "Duplicate Camera..."), ("ob.dup_lens", "Duplicate Lens"),
                          ("ob.dup_group", "Duplicate Point Group..."), ("ob.dup_point", "Duplicate Point..."),
                          ("ob.move_points", "Move Points To Another Point Group"),
                          ("ob.rename", "Rename Points...")):
            self._add(aid, text, **s)
        for k, text in (("calc", "Show Calculation Mode"), ("survey", "Show Survey Mode"),
                        ("tracking", "Show Tracking Modes"), ("weight", "Show Weighting"),
                        ("lock", "Show Locking Status"), ("infinite", "Show Infinite Distant Flag"),
                        ("fov", "Show Valid Outside FOV Flag"), ("blend", "Show Blending Flags"),
                        ("autotrack", "Show Autotracking Flag")):
            self._add(f"ob.info.{k}", text, checkable=True)

    def _menus(self) -> None:
        """The headers of the three panels (pane_menus builds them after the extensions)."""
        pane_menus.PANE_MENUS["dock.graph_editor"] = (
            ("@", ("ce.reset_view",)),
            ("Edit", ("ce.undo", "ce.redo", None, "ce.select_all", "ce.deselect_all", "ce.delete_cvs",
                      ("Set CVs to", ("ce.cv_smooth", "ce.cv_broken", "ce.cv_linear")), "ce.flatten",
                      "ce.smooth_tangents", "ce.fix_v", "ce.unfix_v", None,
                      "*ce.copy", "*ce.paste", "*ce.dyn_keys", "*ce.edit_keys", "*ce.euler", "*ce.filter",
                      "*ce.patch", "*ce.resample", "*ce.reverse", "*ce.transform",
                      ("*File", ("*ce.export", "*ce.import_csv", "*ce.import")), None,
                      "curves.insert_key", "curves.smooth", "curves.lock", "curves.unlock")),
            ("View", ("ce.show_list", ("3D Rot/Pos Curves", ("ce.rotpos_raw", "ce.rotpos_filtered",
                                                             "ce.rotpos_global")),
                      "ce.show_value", "ce.show_tangents", ("View All", ("ce.va_grid", "ce.va_cvs")), None,
                      "curves.frame", "curves.isolate")),
            ("Options", ("ce.sync",)),
            ("Calc", (("3D Rot/Pos Curves", ("ce.rot_consistent", "ce.pos_consistent", "*ce.postfilter")),
                      ("Zoom Curve", ("ce.zoom_calc", "ce.zoom_classic", "ce.zoom_consistent")),
                      ("Focus Curve", ("ce.focus_calc",)), ("Interocular Distance Curve", ("ce.io_calc",)),
                      "*ce.optimize")),
            ("Config", "@config"),
        )
        pane_menus.PANE_MENUS["dock.timeline"] = (
            ("@", ("timeline.reset_view", None, "tl.hide_selected", "tl.show_selected", "tl.show_all")),
            ("Edit", ("tl.undo", "tl.redo", None, "tl.delete", "tl.merge", "tl.split", "tl.spline", "tl.delete_segs",
                      "tl.set_tracked", "tl.remove_keys", "tl.toggle_end", None, "*tl.shift")),
            ("Options", ("tl.auto_center",)),
            ("Config", "@config"),
        )
        pane_menus.PANE_MENUS["dock.browser"] = (
            ("@", ("ob.show.all", "ob.show.points", "ob.show.cameras", "ob.show.groups", "ob.show.lenses")),
            ("Edit", ("ob.add_camera", "ob.add_reference", "ob.add_group", "ob.add_lens", "ob.delete", None,
                      "*ob.to_surveyed", "*ob.copy_ref", "*or.copy_mocap", "*ob.dup_camera", "*ob.dup_lens",
                      "*ob.dup_group", "*ob.dup_point", "*ob.move_points", "*ob.rename", None,
                      ("Add", ("create.group_object", "create.group_mocap", "create.point")))),
            ("View", (("Configure Point Infos", tuple(f"ob.info.{k}" for k in (
                "calc", "survey", "tracking", "weight", "lock", "infinite", "fov", "blend", "autotrack"))), None,
                      "*mt.hide_selected", "*mt.toggle_hide", "*mt.unhide_all", "*mt.unhide_selected", None,
                      "model.show_hidden")),
            ("Config", "@config"),
        )

    def _curve_editor_look(self) -> None:
        g = self.graph
        if self.dock_graph is not None:
            self.dock_graph.setWindowTitle("Curve Editor")
            try:
                g.mode.currentIndexChanged.disconnect()
            except (RuntimeError, TypeError):
                pass
            g.mode.currentIndexChanged.connect(g._mode_changed)
        if theme.studio():
            g.set_tool_rows(False)

    # ----------------------------------------------------------- functions

    def select_all_cvs(self) -> None:
        v = self.graph.view
        v.selected = {r: set(range(len(d.frames))) for r, d in v.data.items() if r in v.refs}
        v.update()

    def deselect_all_cvs(self) -> None:
        self.graph.view.selected = {}
        self.graph.view.update()

    def cvs_smooth(self) -> None:
        from rexjaw.ui.curves.deviation_browser import _join_tangents

        self.graph._run("Set CVs to smooth", lambda r, d, s: _join_tangents(d, s))

    def toggle_list(self) -> None:
        on = self.reg.actions["ce.show_list"].isChecked()
        self.graph.tree.setVisible(on)


def install(window):
    p = Panels(window)
    window.panel_windows = p
    return p
