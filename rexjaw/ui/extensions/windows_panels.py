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

import numpy as np
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from rexjaw.core import browser_edit as BE
from rexjaw.ui import pane_menus, theme
from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.view3d.context import get_context


@dataclass
class PanelOptions:
    browser_show: str = "all"


class Panels(ControlWindow):
    """Actions of the Curve Editor, Timeline Editor and Object Browser."""

    def __init__(self, window):
        super().__init__(window, PanelOptions())
        cp = window.extensions.get("curves_panels")
        self.graph = getattr(cp, "graph", None)
        self.timeline = getattr(cp, "timeline", None)
        self.dock_graph = getattr(cp, "dock_graph", None)
        self._register()
        self._menus()
        if self.graph is not None:
            self._curve_editor_look()

    def _alias(self, aid: str, text: str, src: str, script: bool = False, checkable: bool = False, key: str = ""):
        """An entry with 3DE's wording that runs an action RexJaw has (greyed when it is missing)."""
        a = self.reg.actions.get(src)
        act = self._add(aid, text, (lambda s=src: self.reg.actions[s].trigger()) if a is not None else None,
                        key=key, script=script)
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
        self._add("ce.select_all", "Select All CVs", gfn(self.select_all_cvs), key="Ctrl+A")
        self._add("ce.deselect_all", "Deselect All CVs", gfn(self.deselect_all_cvs), key="Ctrl+Shift+A")
        self._add("ce.invert_selection", "Invert CV Selection", gfn(self.invert_cv_selection), key="Ctrl+I")
        self._add("ce.delete_cvs", "Delete CVs", gfn(lambda: g.delete_keys()), key="Backspace")
        self._add("ce.cv_smooth", "Smooth", gfn(self.cvs_smooth))
        self._add("ce.cv_broken", "Broken", gfn(lambda: g.set_tangent("broken")))
        self._add("ce.cv_linear", "Linear", gfn(lambda: g.set_tangent("linear")))
        self._add("ce.flatten", "Flatten Tangents", gfn(lambda: g.set_tangent("flat")))
        self._add("ce.smooth_tangents", "Smooth Tangents", gfn(lambda: g.set_tangent("smooth")))
        self._add("ce.fix_v", "Fix CVs Vertically", gfn(lambda: g.lock_frames(True)))
        self._add("ce.unfix_v", "Unfix CVs Vertically", gfn(lambda: g.lock_frames(False)))
        self._add("ce.copy", "Clipboard - Copy Selected CVs", gfn(lambda: g.copy()), **s)
        self._add("ce.paste", "Clipboard - Paste CVs", gfn(lambda: g.paste_in_place()), **s)
        self._add("ce.dyn_keys", "Create Dynamic Distortion Keys", gfn(self.dynamic_keys), **s)
        self._add("ce.add_dyn_stop", "Create Dynamic Distortion Stop", gfn(self.add_dynamic_stop), **s)
        self._add("ce.edit_dynamic", "Edit Dynamic Table...", gfn(self._edit_dynamic))
        self._add("ce.bake_dynamic", "Bake Dynamic Table to Animated Curve", gfn(self._bake_dynamic))
        self._add("ce.edit_keys", "Edit Curve Keys...", gfn(lambda: g.edit_keys()), **s)
        self._add("ce.euler", "Euler Flipping Filter", gfn(self.euler_filter), **s)
        self._add("ce.filter", "Filter Curves...", gfn(lambda: g.tool_dialog("filter")), **s)
        self._add("ce.patch", "Patch CVs...", gfn(lambda: g.patch_cvs()), **s)
        self._alias("ce.resample", "Resample Curves...", "curves.bake", **s)
        self._add("ce.reverse", "Reverse Curves...", gfn(self.reverse_curves), **s)
        self._add("ce.transform", "Transform Curves...", gfn(lambda: g.tool_dialog("maths")), **s)
        self._add("ce.export", "Export Curves...", gfn(self.export_curves), **s)
        self._add("ce.import_csv", "Import CSV File...", gfn(self.import_csv), **s)
        self._add("ce.import", "Import Curves...", gfn(self.import_curves), **s)
        self._add("ce.show_list", "Show Curve List", gfn(self.toggle_list), checkable=True, key="L").setChecked(True)
        for k, text in (("raw", "Show Raw Curves"), ("filtered", "Show Filtered Curves")):
            a = self._add(f"ce.rotpos_{k}", text, gfn(lambda k=k: self._rotpos(k)), checkable=True)
            a.setChecked(True)
        self._add("ce.rotpos_global", "Show Curves in Global Space", gfn(self._rotpos_global), checkable=True)
        self._add("ce.show_value", "Show Curve Value", gfn(lambda: self._view_flag("show_value", "ce.show_value")),
                  checkable=True)
        self._add("ce.show_tangents", "Show Tangents",
                  gfn(lambda: self._view_flag("show_tangents", "ce.show_tangents")), checkable=True).setChecked(True)
        self._add("ce.va_grid", "Frame Entire Grid", gfn(self.frame_grid), checkable=True)
        a = self._add("ce.va_cvs", "Frame All CVs", gfn(lambda: g.view.frame_all()), checkable=True)
        a.setChecked(True)
        sync = self._add("ce.sync", "Synchronize With Other Panes",
                         gfn(lambda: g.tree.follow.setChecked(self.reg.actions["ce.sync"].isChecked())),
                         checkable=True, key="S")
        if ok:
            sync.setChecked(g.tree.follow.isChecked())
            g.tree.follow.toggled.connect(lambda on: sync.setChecked(on) if sync.isChecked() != on else None)
        self._add("ce.rot_consistent", "Make Rotation Curves Consistent", gfn(lambda: self.euler_filter(True)))
        self._add("ce.pos_consistent", "Make Position Curves Consistent", self.position_consistent)
        self._alias("ce.postfilter", "Apply Postfilter", "solve.filter_all", **s)
        self._add("ce.zoom_calc", "Calculate Zoom Curve...", self.zoom_calc)
        self._add("ce.zoom_classic", "Classic 'Frame by Frame' Zoom Curve Finetuning", self.zoom_classic)
        self._add("ce.zoom_consistent", "Make 3D Rot/Pos Curves Consistent", self.rotpos_consistent)
        self._add("ce.focus_calc", "Calculate Custom Focus Curve...", self.focus_calc)
        self._add("ce.io_calc", "Calculate Interocular Distance Curve...", self.io_calc)
        self._alias("ce.optimize", "Optimize CVs...", "curves.reduce", **s)

        # Timeline Editor
        self._alias("tl.hide_selected", "Hide Selected Points", "mt.hide_selected")
        self._alias("tl.show_selected", "Show Selected Points", "mt.unhide_selected")
        self._alias("tl.show_all", "Show All Points", "mt.unhide_all")
        self._alias("tl.undo", "Undo Curve Editing", "edit.undo")
        self._alias("tl.redo", "Redo Curve Editing", "edit.redo")
        self._alias("tl.delete", "Delete Selected Curves Entirely", "track.delete_curve")
        self._alias("tl.merge", "Merge Curves", "mt.merge_points")
        self._add("tl.split", "Split Curves", self.split_curves)
        self._alias("tl.spline", "Spline Curve Segments", "track.interpolate")
        self._alias("tl.delete_segs", "Delete Curve Segments", "track.delete_frame")
        self._alias("tl.set_tracked", "Set Curve Segments To Tracked", "mt.set_tracked")
        self._alias("tl.remove_keys", "Remove Keyframes", "track.delete_key")
        self._alias("tl.toggle_end", "Toggle Endframes", "track.end_here")
        self._add("tl.shift", "Shift Curves...", self.shift_curves, **s)
        tl = self.timeline
        self._add("tl.auto_center", "Auto Center", (lambda: self._auto_center()) if tl is not None else None,
                  checkable=True)
        a_red = self._add("tl.red_markings", "Show Red Frame Markings",
                          (lambda: self._toggle_red_markings()) if tl is not None else None,
                          checkable=True)
        if tl is not None:
            a_red.setChecked(tl.show_red_markings)
        self._add("tl.select_all", "Select All Points", (lambda: tl.select_all()) if tl is not None else None,
                  key="Ctrl+A")
        self._add("tl.deselect_all", "Deselect All Points", (lambda: tl.deselect_all()) if tl is not None else None,
                  key="Ctrl+Shift+A")
        self._add("tl.invert_selection", "Invert Selection",
                  (lambda: tl.invert_selection()) if tl is not None else None, key="Ctrl+I")

        # Object Browser
        self._choice("ob.show.", "browser_show", (
            ("all", "Show All"), ("points", "Show Points of Current Pointgroup Only"),
            ("cameras", "Show Cameras Only"), ("groups", "Show Point Groups Only"),
            ("lenses", "Show Lens Objects Only")), lambda: self.w.browser.set_show_only(self.o.browser_show))
        self._alias("ob.add_camera", "Add Sequence Camera...", "create.camera")
        self._alias("ob.add_reference", "Add Reference Camera...", "create.reference")
        self._alias("ob.add_group", "Add Point Group...", "create.group_camera")
        self._alias("ob.add_lens", "Add Lens...", "create.lens")
        self._alias("ob.delete", "Delete...", "edit.delete", key="Delete")
        self._alias("ob.to_surveyed", "Convert To Surveyed", "or.to_surveyed", key="Alt+Q", **s)
        self._add("ob.copy_ref", "Copy Current Frame to Reference Frame", self.copy_to_reference, **s)
        for aid, text, slot in (("ob.dup_camera", "Duplicate Camera...", self.dup_camera),
                                ("ob.dup_lens", "Duplicate Lens", self.dup_lens),
                                ("ob.dup_group", "Duplicate Point Group...", self.dup_group),
                                ("ob.dup_point", "Duplicate Point...", self.dup_points),
                                ("ob.move_points", "Move Points To Another Point Group", self.move_points),
                                ("ob.rename", "Rename Points...", self.rename_points)):
            self._add(aid, text, slot, **s)
        browser = self.w.browser
        self._add("ob.select_all", "Select All", browser.select_all, key="Ctrl+A")
        self._add("ob.deselect_all", "Deselect All", browser.deselect_all, key="Ctrl+Shift+A")
        self._add("ob.invert_selection", "Invert Selection", browser.invert_selection, key="Ctrl+I")
        for k, text in (("calc", "Show Calculation Mode"), ("survey", "Show Survey Mode"),
                        ("tracking", "Show Tracking Modes"), ("weight", "Show Weighting"),
                        ("lock", "Show Locking Status"), ("infinite", "Show Infinite Distant Flag"),
                        ("fov", "Show Valid Outside FOV Flag"), ("blend", "Show Blending Flags"),
                        ("autotrack", "Show Autotracking Flag")):
            known = k in browser.POINT_INFOS
            self._add(f"ob.info.{k}", text, (lambda k=k: self._point_info(k)) if known else None, checkable=True)

    def _rotpos(self, which: str) -> None:
        """View > 3D Rot/Pos Curves: show the raw (unfiltered) solve and/or the
        filtered curves of cameras and object point groups."""
        g = self.graph
        on = self.reg.actions[f"ce.rotpos_{which}"].isChecked()
        setattr(g.tree, "show_raw" if which == "raw" else "show_filtered", on)
        g.tree.rebuild()

    def focus_calc(self) -> bool:
        """Calculate Custom Focus Curve: the lens's focus distance follows the
        selected point (its distance to the camera on every frame)."""
        from rexjaw.core.curves.derived import focus_curve_cmds

        cam = self.w.active_camera()
        ctl = getattr(self.w, "track", None)
        pts = ctl.selected_points() if ctl is not None else self._selected("point")
        if cam is None or len(pts) != 1:
            self.w.statusBar().showMessage("Calculate Custom Focus Curve: select the point the focus follows.", 5000)
            return False
        try:
            return self._run("Calculate custom focus curve", focus_curve_cmds(self.w.session.project, cam, pts[0]))
        except ValueError as exc:
            self.w.statusBar().showMessage(f"Calculate Custom Focus Curve: {exc}", 6000)
            return False

    def io_calc(self) -> bool:
        """Calculate Interocular Distance Curve: the distance between the
        current camera and its stereo partner on every frame."""
        from rexjaw.core.curves.derived import interocular_curve_cmds

        cam = self.w.active_camera()
        if cam is None:
            return False
        try:
            return self._run("Calculate interocular distance curve",
                             interocular_curve_cmds(self.w.session.project, cam))
        except ValueError as exc:
            self.w.statusBar().showMessage(f"Calculate Interocular Distance Curve: {exc}", 6000)
            return False

    def _rotpos_global(self) -> None:
        """View > 3D Rot/Pos Curves > Show Curves in Global Space: object point
        groups show their motion in world space (read-only)."""
        g = self.graph
        g.tree.show_global = self.reg.actions["ce.rotpos_global"].isChecked()
        g.tree.rebuild()

    def _menus(self) -> None:
        """The headers of the three panels (pane_menus builds them after the extensions)."""
        pane_menus.PANE_MENUS["dock.graph_editor"] = (
            ("@", ("ce.reset_view",)),
            ("Edit", ("ce.undo", "ce.redo", None, "ce.select_all", "ce.deselect_all", "ce.delete_cvs",
                      ("Set CVs to", ("ce.cv_smooth", "ce.cv_broken", "ce.cv_linear")), "ce.flatten",
                      "ce.smooth_tangents", "ce.fix_v", "ce.unfix_v", None,
                      "*ce.copy", "*ce.paste", "*ce.dyn_keys", "*ce.add_dyn_stop", "*ce.edit_keys", "*ce.euler",
                      "*ce.filter",
                      "*ce.patch", "*ce.resample", "*ce.reverse", "*ce.transform",
                      ("*File", ("*ce.export", "*ce.import_csv", "*ce.import")), None,
                      "curves.insert_key", "curves.smooth", "curves.lock", "curves.unlock",
                      "ce.edit_dynamic", "ce.bake_dynamic", None, "ce.invert_selection")),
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
            ("@", ("timeline.reset_view", None, "tl.hide_selected", "tl.show_selected", "tl.show_all",
                   None, "tl.red_markings")),
            ("Edit", ("tl.undo", "tl.redo", None, "tl.delete", "tl.merge", "tl.split", "tl.spline", "tl.delete_segs",
                      "tl.set_tracked", "tl.remove_keys", "tl.toggle_end", None, "*tl.shift", None,
                      "tl.select_all", "tl.deselect_all", "tl.invert_selection")),
            ("Options", ("tl.auto_center",)),
            ("Config", "@config"),
        )
        pane_menus.PANE_MENUS["dock.browser"] = (
            ("@", ("ob.show.all", "ob.show.points", "ob.show.cameras", "ob.show.groups", "ob.show.lenses")),
            ("Edit", ("ob.add_camera", "ob.add_reference", "ob.add_group", "ob.add_lens", "ob.delete", None,
                      "*ob.to_surveyed", "*ob.copy_ref", "*or.copy_mocap", "*ob.dup_camera", "*ob.dup_lens",
                      "*ob.dup_group", "*ob.dup_point", "*ob.move_points", "*ob.rename", None,
                      ("Add", ("create.group_object", "create.group_mocap", "create.point")), None,
                      "ob.select_all", "ob.deselect_all", "ob.invert_selection")),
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
        if theme.tool_ui():
            g.set_tool_rows(False)

    # ----------------------------------------------------------- functions

    def select_all_cvs(self) -> None:
        self.graph.view.select_all()

    def deselect_all_cvs(self) -> None:
        self.graph.view.clear_selection()

    def invert_cv_selection(self) -> None:
        self.graph.view.invert_selection()

    def cvs_smooth(self) -> None:
        from rexjaw.ui.curves.deviation_browser import _join_tangents

        self.graph._run("Set CVs to smooth", lambda r, d, s: _join_tangents(d, s))

    # Curve Editor tools (rexjaw.core.curves.curve_tools)

    def _view_flag(self, attr: str, aid: str) -> None:
        setattr(self.graph.view, attr, self.reg.actions[aid].isChecked())
        self.graph.view.update()

    def frame_grid(self) -> None:
        """Frame Entire Grid: the camera's whole frame range across, all values up and down."""
        cam = self.w.active_camera()
        v = self.graph.view
        v.frame_all()
        if cam is not None:
            f0, f1 = float(cam.first_frame), float(cam.last_frame)
            pad = max(1.0, (f1 - f0) * 0.04)
            v.x0, v.x1 = f0 - pad, f1 + pad
            v.update()
        self.reg.actions["ce.va_cvs"].setChecked(False)

    def euler_filter(self, all_rotations: bool = False):
        """Euler Flipping Filter: rotation curves without flips. A node whose
        three rotation curves are all edited gets the Euler solution closest to
        the frame before; a lone rotation curve loses jumps of whole turns.
        all_rotations: every rotation curve of the shown nodes (Calc > Make
        Rotation Curves Consistent)."""
        from rexjaw.core.curves import channels as CH
        from rexjaw.core.curves import curve_tools as CT

        g = self.graph
        p = self.w.session.project
        refs = list(g.targets()) if not all_rotations else list(dict.fromkeys(
            CH.ChannelRef(r.node_id, c) for r in g.view.refs for c in CT.ROTATION_CHANNELS))
        by_node: dict[str, dict[str, object]] = {}
        for r in refs:
            if r.channel in CT.ROTATION_CHANNELS:
                by_node.setdefault(r.node_id, {})[r.channel] = r
        changes = {}
        for nid, chans in by_node.items():
            node = p.try_find(nid)
            datas = {c: CH.read(p, r) for c, r in chans.items()}
            if node is None or any(d is None for d in datas.values()):
                continue
            if len(chans) == 3 and len({tuple(d.frames) for d in datas.values()}) == 1:
                rx, ry, rz = CT.euler_filter_xyz(datas["rx"].frames, datas["rx"].values, datas["ry"].values,
                                                 datas["rz"].values, getattr(node, "rotation_order", "ZXY"))
                for c, vals in zip(CT.ROTATION_CHANNELS, (rx, ry, rz)):
                    d = datas[c]
                    if not np.allclose(vals, d.values):
                        changes[chans[c]] = CT._with_values(d, d.frames, vals)
            else:
                for c, d in datas.items():
                    new = CT.euler_filter(d)
                    if new is not None:
                        changes[chans[c]] = new
        changes = {r: d for r, d in changes.items() if CH.is_writable(p, r)}
        res = CH.commit(self.w.session, changes, "Euler flipping filter")
        g.view.reload()
        g._report(res, "Euler flipping filter")
        return res

    def reverse_curves(self, first: int | None = None, last: int | None = None):
        """Reverse Curves...: the curves played backwards over a frame range."""
        from rexjaw.core.curves import curve_tools as CT

        if first is None or last is None:
            cam = self.w.active_camera()
            f0 = int(cam.first_frame) if cam is not None else 1
            f1 = int(cam.last_frame) if cam is not None else 100
            first, ok = QInputDialog.getInt(self.w, "Reverse Curves", "First frame:", f0, -10 ** 7, 10 ** 7)
            if not ok:
                return None
            last, ok = QInputDialog.getInt(self.w, "Reverse Curves", "Last frame:", max(f1, first), first, 10 ** 7)
            if not ok:
                return None
        return self.graph._run("Reverse curves", lambda r, d, _s: None if d.is_track else CT.reverse(d, first, last))

    def _named_targets(self):
        from rexjaw.core.curves import channels as CH

        p = self.w.session.project
        out = []
        for r in self.graph.targets():
            d = CH.read(p, r)
            node = p.try_find(r.node_id)
            if d is not None and node is not None and not d.is_track:
                out.append((r, node.name, d))
        return out

    def export_curves(self, path: str | None = None) -> int:
        """Export Curves...: the shown (or selected) curves as a text file."""
        from rexjaw.core.curves import curve_tools as CT

        items = self._named_targets()
        if not items:
            self.w.statusBar().showMessage("Export Curves: no curve shown", 4000)
            return 0
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self.w, "Export Curves", "curves.txt", "Text (*.txt)")
            if not path:
                return 0
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(CT.export_text((name, r.channel, d) for r, name, d in items))
        self.w.statusBar().showMessage(f"Exported {len(items)} curve(s) to {path}", 4000)
        return len(items)

    def _write_curves(self, pairs, label: str):
        from rexjaw.core.curves import channels as CH
        from rexjaw.core.curves import curve_tools as CT

        p = self.w.session.project
        changes = {}
        for r, frames, values in pairs:
            if CH.is_writable(p, r):
                changes[r] = CT.as_data(frames, values, CH.read(p, r))
        res = CH.commit(self.w.session, changes, label)
        self.graph.view.reload()
        self.graph._report(res, label)
        return res

    def _one_target(self, title: str):
        refs = [r for r in self.graph.targets() if not r.readonly]
        if len(refs) != 1:
            QMessageBox.information(self.w, title, "Show or select exactly one curve to import into.")
            return None
        return refs[0]

    def import_curves(self, path: str | None = None):
        """Import Curves...: curves from Export Curves' text format, matched to
        the shown curves by node name and channel; a file with one unnamed curve
        goes into the one shown curve."""
        from rexjaw.core.curves import curve_tools as CT

        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.w, "Import Curves", "", "Text (*.txt);;All files (*)")
            if not path:
                return None
        with open(path, encoding="utf-8") as fh:
            curves = CT.import_text(fh.read())
        p = self.w.session.project
        shown = {(p.find(r.node_id).name.replace(" ", "_"), r.channel): r for r in self.graph.view.refs
                 if p.try_find(r.node_id) is not None}
        pairs = []
        if len(curves) == 1 and not curves[0][0]:
            r = self._one_target("Import Curves")
            if r is None:
                return None
            pairs.append((r, curves[0][2], curves[0][3]))
        else:
            for name, chan, f, v in curves:
                r = shown.get((name, chan))
                if r is not None:
                    pairs.append((r, f, v))
        return self._write_curves(pairs, "Import curves")

    def import_csv(self, path: str | None = None):
        """Import CSV File...: frame, value rows into the one shown or selected curve."""
        from rexjaw.core.curves import curve_tools as CT

        r = self._one_target("Import CSV File")
        if r is None:
            return None
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.w, "Import CSV File", "", "CSV (*.csv *.txt);;All files (*)")
            if not path:
                return None
        with open(path, encoding="utf-8") as fh:
            f, v = CT.import_csv(fh.read())
        return self._write_curves([(r, f, v)], "Import CSV")

    # Object Browser / Timeline edits (rexjaw.core.browser_edit)

    def _selected(self, kind: str) -> list:
        """Selected nodes of a kind, in the order the project lists them."""
        p = self.w.session.project
        sel = set(self.w.browser.selected_ids())
        return [n for n in p.iter_nodes() if n.KIND == kind and n.id in sel]

    def _dyn_refs(self):
        from rexjaw.core.curves.channels import DYNAMIC

        return [r for r in self.graph.tree.selected_refs(expand_nodes=False) if r.channel.startswith(DYNAMIC)]

    def _edit_dynamic(self) -> None:
        dyn = self._dyn_refs()
        if dyn:
            self.graph.edit_dynamic(dyn[0])
        else:
            self.graph.status_label.setText("Edit dynamic table: select a dynamic lens channel first")

    def _bake_dynamic(self) -> None:
        dyn = self._dyn_refs()
        if dyn:
            self.graph.bake_dynamic(dyn)
        else:
            self.graph.status_label.setText("Bake dynamic table: select a dynamic lens channel first")

    def _auto_center(self) -> None:
        on = self.reg["tl.auto_center"].isChecked()
        self.timeline.auto_center = on
        if on:
            self.timeline.center_on(self.w.playback.frame)

    def _toggle_red_markings(self) -> None:
        self.timeline.set_red_markings(self.reg["tl.red_markings"].isChecked())

    def _dyn_param_selection(self, lens) -> list[str]:
        if self.graph is not None:
            sel = self.graph.tree.selected_refs()
            got = [
                r.channel.split(":", 1)[1]
                for r in sel
                if r.node_id == lens.id and (r.channel.startswith("dist:") or r.channel.startswith("dyn:"))
            ]
            if got:
                return list(dict.fromkeys(got))
        return list(lens.dynamic)

    def add_dynamic_stop(self):
        """Add or initialize dynamic distortion lookup stop(s) at the current frame."""
        from rexjaw.core.lens.editing import create_dynamic_stop_commands

        cam = self.w.active_camera()
        lens = self.w.session.project.try_find(cam.lens_id) if cam is not None else None
        if lens is None:
            return None
        names = self._dyn_param_selection(lens)
        frame = int(self.w.playback.frame) if getattr(self.w, "playback", None) is not None else int(
            getattr(cam, "first_frame", 1))
        cmds = create_dynamic_stop_commands(lens, names or None, frame, cam)
        if not cmds:
            self.w.statusBar().showMessage("Create Dynamic Distortion Stop: lens has no distortion parameters", 4000)
            return None
        self.w.session.batch("Create dynamic distortion stop", cmds)
        return cmds

    def dynamic_keys(self):
        """Create Dynamic Distortion Keys: bake existing dynamic distortion tables
        into per-frame curves, or initialize tables from focal/focus keyframes when
        Dynamic Lens Distortion is enabled."""
        from rexjaw.core.curves.channels import DYNAMIC, ChannelRef

        cam = self.w.active_camera()
        lens = self.w.session.project.try_find(cam.lens_id) if cam is not None else None
        if lens is None:
            self.w.statusBar().showMessage("Create Dynamic Distortion Keys: the lens has no dynamic distortion", 4000)
            return None
        if getattr(lens, "dynamic", None):
            return self.graph.bake_dynamic([ChannelRef(lens.id, DYNAMIC + k) for k in sorted(lens.dynamic)])
        if getattr(lens, "dynamic_mode", "off") != "off":
            return self.add_dynamic_stop()
        self.w.statusBar().showMessage("Create Dynamic Distortion Keys: the lens has no dynamic distortion", 4000)
        return None

    def _solve_panel(self):
        ext = getattr(self.w, "extensions", {}).get("solve_panel")
        return ext.get("panel") if ext else None

    def _ensure_zoom_mode(self, cam) -> None:
        if getattr(cam, "focal_mode", "fixed") != "animated":
            from rexjaw.core.commands import SetAttr

            self.w.session.run(SetAttr(cam.id, "focal_mode", "animated"))

    def zoom_calc(self, smoothness: float | None = None, refine: bool | None = None, wait: bool = False) -> bool:
        """Calculate Zoom Curve...: solve the active camera's zoom curve
        (switches Focal Length to Dynamic if needed; solves from scratch when
        the camera has no motion yet, or refines when it already does)."""
        from rexjaw.core.geometry import xform

        panel = self._solve_panel()
        cam = self.w.active_camera()
        if panel is None or cam is None:
            return False
        has_motion = xform.has_motion(cam)
        if smoothness is None:
            from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout

            dlg = QDialog(self.w)
            dlg.setWindowTitle("Calculate Zoom Curve")
            form = QFormLayout(dlg)
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1e6)
            sp.setDecimals(3)
            sp.setValue(float(panel.smooth.value()))
            chk_refine = QCheckBox("Refine existing camera motion")
            chk_refine.setChecked(has_motion)
            chk_refine.setEnabled(has_motion)
            form.addRow("Curve Smoothness", sp)
            form.addRow("", chk_refine)
            btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            btns.accepted.connect(dlg.accept)
            btns.rejected.connect(dlg.reject)
            form.addRow(btns)
            if dlg.exec() != QDialog.Accepted:
                return False
            smoothness = sp.value()
            if refine is None:
                refine = chk_refine.isChecked()
        self._ensure_zoom_mode(cam)
        panel.c_zoom.setChecked(True)
        panel.c_focal.setChecked(True)
        panel.smooth.setValue(float(smoothness))
        panel.start(refine=(has_motion if refine is None else bool(refine)), wait=wait)
        return True

    def zoom_classic(self, wait: bool = False) -> bool:
        """Classic 'Frame by Frame' Zoom Curve Finetuning: the focal length of
        each frame calculated on its own (points and smoothing held)."""
        from rexjaw.core.geometry import xform

        panel = self._solve_panel()
        cam = self.w.active_camera()
        if panel is None or cam is None:
            return False
        self._ensure_zoom_mode(cam)
        points = panel.c_points.isChecked()
        smooth = panel.smooth.value()
        panel.c_zoom.setChecked(True)
        panel.c_focal.setChecked(True)
        panel.c_points.setChecked(False)
        panel.smooth.setValue(0.0)
        try:
            panel.start(refine=xform.has_motion(cam), wait=wait)
        finally:
            panel.c_points.setChecked(points)
            panel.smooth.setValue(smooth)
        return True

    def rotpos_consistent(self) -> None:
        """Make 3D Rot/Pos Curves Consistent (after a zoom calc): rotation
        curves without flips, then the position curves with them held."""
        if self.graph is not None:
            self.euler_filter(True)
        self.position_consistent()

    def position_consistent(self) -> int:
        """Make Position Curves Consistent: the current point group's position
        curves (camera or object) recalculated with its rotations held."""
        from rexjaw.core.curves.consistent import position_consistent_cmds

        cam, g = self.w.active_camera(), self._current("group")
        if cam is None or g is None:
            self.w.statusBar().showMessage("Make Position Curves Consistent: needs a camera and a point group.", 5000)
            return 0
        cmds, n = position_consistent_cmds(self.w.session.project, cam, g)
        if cmds:
            self.w.session.batch("Make position curves consistent", cmds)
        self.w.statusBar().showMessage(f"Position curves made consistent on {n} frame(s)", 5000)
        return n

    def _current(self, kind: str):
        sel = self._selected(kind)
        if sel:
            return sel[0]
        p = self.w.session.project
        if kind == "camera":
            return self.w.active_camera()
        if kind == "lens":
            cam = self.w.active_camera()
            return p.try_find(cam.lens_id) if cam is not None and cam.lens_id else (p.lenses[0] if p.lenses else None)
        if kind == "group":
            cur = self.w.browser.current_ids()
            return next((g for g in p.groups if g.id in cur), p.groups[0] if p.groups else None)
        return None

    def _run(self, label: str, cmds, select=None) -> bool:
        if not cmds:
            self.w.statusBar().showMessage(f"{label}: nothing to do", 4000)
            return False
        self.w.session.batch(label, cmds)
        if select:
            self.w.browser.select([n.id for n in select])
        return True

    def copy_to_reference(self) -> bool:
        """Copy Current Frame to Reference Frame: the current frame of the
        current sequence camera as a new reference camera."""
        cam = self.w.active_camera()
        if cam is None or cam.kind == "reference":
            self.w.statusBar().showMessage("Copy Current Frame to Reference Frame: make a sequence camera current",
                                           4000)
            return False
        f = int(self.w.playback.frame)
        pi = self.w.plates.plate(cam.footage) if cam.footage else None
        path = pi.sequence.path(f) if pi is not None and pi.sequence.has(f) else ""
        cmds, new = BE.frame_to_reference(self.w.session.project, cam.id, f, path)
        return self._run("Copy current frame to reference frame", cmds, [new])

    def dup_camera(self) -> bool:
        cam = self._current("camera")
        if cam is None:
            return False
        cmds, new = BE.duplicate_camera(self.w.session.project, cam.id)
        return self._run("Duplicate camera", cmds, [new])

    def dup_lens(self) -> bool:
        lens = self._current("lens")
        if lens is None:
            return False
        cmds, new = BE.duplicate_lens(self.w.session.project, lens.id)
        return self._run("Duplicate lens", cmds, [new])

    def dup_group(self) -> bool:
        g = self._current("group")
        if g is None:
            return False
        cmds, new = BE.duplicate_group(self.w.session.project, g.id)
        return self._run("Duplicate point group", cmds, [new])

    def dup_points(self) -> bool:
        pts = self._selected("point")
        cmds, new = BE.duplicate_points(self.w.session.project, [q.id for q in pts])
        return self._run("Duplicate points", cmds, new)

    def move_points(self, group_id: str | None = None) -> bool:
        pts = self._selected("point")
        p = self.w.session.project
        if not pts:
            return self._run("Move points", [])
        if group_id is None:
            own = {p.group_of(q.id).id for q in pts}
            groups = [g for g in p.groups if g.id not in own or len(own) > 1]
            if not groups:
                return self._run("Move points", [])
            name, ok = QInputDialog.getItem(self.w, "Move Points To Another Point Group", "Point group:",
                                            [g.name for g in groups], 0, False)
            if not ok:
                return False
            group_id = next(g.id for g in groups if g.name == name)
        return self._run("Move points to another point group", BE.move_points(p, [q.id for q in pts], group_id))

    def rename_points(self, base: str | None = None, start: int = 1) -> bool:
        pts = self._selected("point")
        if not pts:
            return self._run("Rename points", [])
        if base is None:
            text, ok = QInputDialog.getText(self.w, "Rename Points", "New name (a number is added):",
                                            text=pts[0].name.rstrip("0123456789") or "point")
            if not ok or not text.strip():
                return False
            base = text.strip()
            start, ok = QInputDialog.getInt(self.w, "Rename Points", "First number:", 1, 0, 10 ** 6)
            if not ok:
                return False
        return self._run("Rename points", BE.rename_points(self.w.session.project, [q.id for q in pts], base, start))

    def split_curves(self) -> bool:
        cam = self.w.active_camera()
        pts = self._selected("point")
        if cam is None or not pts:
            return self._run("Split curves", [])
        frame = int(get_context(self.w).frame)
        cmds, new = [], []
        p = self.w.session.project
        for q in pts:
            c, n = BE.split_point(p, q.id, cam.id, frame)
            cmds += c
            if n is not None:
                new.append(n)
        return self._run("Split curves", cmds, new)

    def shift_curves(self, offset: int | None = None) -> bool:
        cam = self.w.active_camera()
        pts = self._selected("point")
        if cam is None or not pts:
            return self._run("Shift curves", [])
        if offset is None:
            offset, ok = QInputDialog.getInt(self.w, "Shift Curves", "Shift the 2D tracks by frames:", 0,
                                             -10 ** 6, 10 ** 6)
            if not ok:
                return False
        return self._run("Shift curves", BE.shift_tracks(self.w.session.project, [q.id for q in pts], cam.id, offset))

    def _point_info(self, key: str) -> None:
        on = self.reg.actions[f"ob.info.{key}"].isChecked()
        self.w.browser.set_point_info(key, on)

    def toggle_list(self) -> None:
        on = self.reg.actions["ce.show_list"].isChecked()
        self.graph.tree.setVisible(on)


def install(window):
    p = Panels(window)
    window.panel_windows = p
    return p
