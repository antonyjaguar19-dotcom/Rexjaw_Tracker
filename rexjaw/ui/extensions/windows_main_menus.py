"""3DE's main menus, entry for entry: the logo menu (here RexJaw's), Calc,
Playback, Python and Adjustment as 3DEqualizer4 has them, with the entries of
its bundled scripts in orange.

Where RexJaw has the function, the entry runs it (3DE's wording, RexJaw's
action); the others stay in place, greyed out ("Not in RexJaw yet"). RexJaw's
own entries stay at the bottom of each menu, under a separator.
main_window._shape_menus() calls ``shape()`` once every extension has added
its entries.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.menu_look import orange

# 3DE's Export Project submenu: (text, RexJaw action or None)
EXPORT_PROJECT = (("3DS MAX...", None), ("After Effects...", None), ("Alembic...", None),
                  ("Blender...", "pipeline.export.blender"), ("Cinema 4D...", None),
                  ("FBX...", "pipeline.export.fbx"), ("Fusion...", None), ("Houdini...", "pipeline.export.houdini"),
                  ("LightWave...", None), ("Maya...", "pipeline.export.maya"), ("Nuke...", "pipeline.export.nuke"),
                  ("Softimage XSI...", None), ("USD...", "pipeline.export.usd"))
FILE_IMPORT = (("Import 2D Tracks...", "pipeline.import_tracks3de"), ("Import 3ality Metadata", None),
               ("Import Alembic...", "view3d.import_geometry"), ("Import Distortion from STMap Sequence...", None),
               ("Import Kuper...", None), ("Import Lens...", "lens.file_import"), ("Import Matrix...", None),
               ("Import Multiple Reference Frames...", "pipeline.import_ref_frames"), ("Import OBJ Sequence...", "view3d.import_obj_sequence"),
               ("Import Raw LIDAR Scan...", "view3d.import_geometry"),
               ("Import Survey Textfile...", "solve.import_survey"), ("Import USD...", None),
               ("Import Zeiss Extended Metadata...", None))
FILE_EXPORT = (("Export 2D Track Plain Ascii...", "pipeline.export.tracks"),
               ("Export 2D Tracks to After Effects...", "pipeline.export.tracks_ae"), ("Export 2D Tracks to Flame...", None),
               ("Export 2D Tracks...", "pipeline.export.tracks3de"), ("Export 3D Models as OBJ...", "or.export_obj"),
               ("Export Convergence Distance", None), ("Export Distortion as Flame Matchbox Node", None),
               ("Export Distortion to After Effects Mesh Warp...", None), ("Export Kuper...", None),
               ("Export Lens...", "lens.file_export"), ("Export Matrix...", None),
               ("Export Multiple Tracks To Nuke...", "pipeline.export.tracks_nuke"),
               ("Export Nuke CornerPin2D Node Stereo Stabilizing", None),
               ("Export Nuke Grid Warp Rolling Shutter & Distortion...", None),
               ("Export Nuke LD_3DE4 Lens Distortion Node", "pipeline.export.nuke_ld"), ("Export Survey Textfile...", "pipeline.export_survey"))
ASCII = (("Export...", None), ("Import...", "file.open_3de"), ("Merge...", None))
CALC_SCRIPTS = (("Calc LSF - Current Point Group...", None), ("Calc LSF - Single Frame Only", None),
                ("Calc Lens Distortion Overscan Bounding Box", "dg.overscan_box"), ("Convert To Stereo", None),
                ("Extract Overall Motion of Mocap PGroup", None), ("LSF Sequence Tool...", None),
                ("Scale Stereo Project Interocular", None), ("Triangulate Mocap Points From Sync'ed Cameras", None),
                ("Triangulate Points", "solve.triangulate_points"))
PLAYBACK_SCRIPTS = (("Export Fast Buffer Compression File...", None),
                    ("Import Reference Camera Footage...", "pipeline.import_ref_footage"))
ADJUST_SCRIPTS = (("Adjust 2DLUT Samples...", None), ("Adjust Camera Path...", "adjust.script_path"),
                  ("Adjust Curve Vertices...", "adjust.script_cvs"),
                  ("Adjust Distance Constraint...", "adjust.script_distance"),
                  ("Adjust Focus Curve Scale & Offset...", None), ("Adjust I/O Curve Scale & Offset...", None),
                  ("Adjust Multiple Survey Points...", "adjust.script_points"),
                  ("Adjust Near Nodal Camera Move...", None), ("Adjust Piggyback Cameras Constraint...", None),
                  ("Adjust Plane Constraint...", "adjust.script_plane"),
                  ("Adjust Secondary Stereo Zoom Offset...", None),
                  ("Adjust Zoom Curve Scale & Offset...", "adjust.script_zoom"))


@dataclass
class _NoOptions:
    pass


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


class MainMenus(ControlWindow):
    def __init__(self, window):
        super().__init__(window, _NoOptions())
        # 3DE script entries with no RexJaw action of their own yet
        window.reg.add("pipeline.export_survey", "Export Survey Textfile...", self.export_survey,
                       "Surveyed points as name x y z text (reads back with Import Survey)")
        window.reg.add("solve.triangulate_points", "Triangulate Points", self.triangulate,
                       "3D positions of the selected points (or all not calculated) from their tracks, "
                       "cameras held")
        for aid, text, which in (
                ("adjust.script_path", "Adjust Camera Path...", "path"),
                ("adjust.script_cvs", "Adjust Curve Vertices...", "cvs"),
                ("adjust.script_distance", "Adjust Distance Constraint...", "distance"),
                ("adjust.script_points", "Adjust Multiple Survey Points...", "points"),
                ("adjust.script_plane", "Adjust Plane Constraint...", "plane"),
                ("adjust.script_zoom", "Adjust Zoom Curve Scale & Offset...", "zoom")):
            window.reg.add(aid, text, lambda which=which: self.adjust_script(which),
                           "Add parameters to the parameter adjustment window")
        window.reg.add("pipeline.import_ref_frames", "Import Multiple Reference Frames...",
                       lambda: self.import_reference(fill=False), "One reference camera per image")
        window.reg.add("pipeline.import_ref_footage", "Import Reference Camera Footage...",
                       lambda: self.import_reference(fill=True),
                       "Images for the reference cameras that have none (new reference cameras for the rest)")
        window.reg.add("pipeline.import_tracks3de", "Import 2D Tracks...", self.import_tracks,
                       "2D tracks from the matchmove text layout into the current camera")

    def export_survey(self, path: str | None = None) -> int:
        from rexjaw.core.solve.survey import export_survey_text

        p = self.w.session.project
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self.w, "Export Survey Textfile", "survey.txt", "Text (*.txt)")
            if not path:
                return 0
        sel = [i for i in self.w.browser.selected_ids() if getattr(p.try_find(i), "KIND", "") == "point"]
        n = export_survey_text(p, path, sel or None)
        self.w.statusBar().showMessage(f"Exported {n} survey point(s) to {path}", 5000)
        return n

    def triangulate(self) -> int:
        from rexjaw.core.solve.triangulate_tool import triangulate_cmds

        p = self.w.session.project
        sel = [i for i in self.w.browser.selected_ids() if getattr(p.try_find(i), "KIND", "") == "point"]
        ids = sel or [q.id for q in p.points() if not q.solved and q.tracks]
        cmds, done, failed = triangulate_cmds(p, ids)
        if cmds:
            self.w.session.batch("Triangulate points", cmds)
        msg = f"Triangulated {done} point(s)" + (f", {failed} could not be (too few frames or no parallax)"
                                                  if failed else "")
        self.w.statusBar().showMessage(msg, 6000)
        return done

    def import_reference(self, paths=None, fill: bool = False) -> int:
        from rexjaw.core import browser_edit as BE

        w = self.w
        p = w.session.project
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(w, "Reference Frames", "",
                                                    "Images (*.exr *.dpx *.tif *.tiff *.png *.jpg *.jpeg);;"
                                                    "All files (*)")
            if not paths:
                return 0
        cur = w.active_camera()
        lens_id = cur.lens_id if cur is not None else (p.lenses[0].id if p.lenses else "")
        empty = [c for c in p.cameras if c.kind == "reference" and not c.footage] if fill else []
        cmds, made = BE.reference_cameras_cmds(p, paths, lens_id, cur, empty)
        if cmds:
            w.session.batch("Import reference frames", cmds)
        w.statusBar().showMessage(f"{len(made)} reference camera(s)", 5000)
        return len(made)

    def import_tracks(self, path: str | None = None) -> int:
        from rexjaw.core.export.tracks2d import tracks3de_commands

        cam = self.w.active_camera()
        if cam is None:
            QMessageBox.information(self.w, "Import 2D Tracks", "Add a camera first.")
            return 0
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.w, "Import 2D Tracks", "", "Text (*.txt);;All files (*)")
            if not path:
                return 0
        try:
            cmds, n = tracks3de_commands(self.w.session.project, cam, path)
        except (OSError, ValueError, IndexError) as e:
            QMessageBox.warning(self.w, "Import 2D Tracks", f"Cannot read {path}: {e}")
            return 0
        if cmds:
            self.w.session.batch("Import 2D tracks", cmds)
        self.w.statusBar().showMessage(f"Imported {n} 2D track(s)", 5000)
        return n

    def _entry(self, prefix: str, text: str, src: str | None, script: bool = True):
        """3DE's entry: RexJaw's action under 3DE's wording, or greyed when RexJaw has none."""
        if src is not None and src in self.reg.actions:
            act = self._proxy(text, src)
        else:
            act = self._add(f"{prefix}.{_slug(text)}", text, script=script)
        if script:
            orange(act)
        return act

    def _entries(self, prefix, items, script=True):
        return [self._entry(prefix, t, s, script) for t, s in items]

    @staticmethod
    def _clear(menu: QMenu) -> dict:
        """Take every entry off a menu (keeping the submenus alive); id -> action."""
        have = {a.objectName(): a for a in menu.actions() if a.objectName()}
        for a in menu.actions():
            menu.removeAction(a)
        return have

    def shape(self) -> None:
        w, P, reg = self.w, self._proxy, self.reg.actions
        # ----- the logo menu: New Project ... Export Project, File, About..., Exit
        m = w.file_menu
        self._clear(m)
        for text, aid in (("New Project", "file.new"), ("Open Project...", "file.open")):
            m.addAction(P(text, aid))
        m.addMenu(w.recent_menu)
        for text, aid in (("Save Project...", "file.save"), ("Save Project As...", "file.save_as")):
            m.addAction(P(text, aid))
        m.addSeparator()
        m.addMenu(self._menu("Export Project", self._entries("main.export", EXPORT_PROJECT), m))
        fm = QMenu("File", m)
        for title, items in (("Export", FILE_EXPORT), ("Import", FILE_IMPORT), ("3DE Ascii", ASCII)):
            fm.addMenu(self._menu(title, self._entries(f"main.file_{_slug(title)}", items), fm))
        m.addMenu(fm)
        m.addSeparator()
        m.addAction(P("About...", "file.about"))
        m.addAction(P("Exit", "file.quit"))
        m.addSeparator()                         # RexJaw's own
        m.addAction(reg["file.import_footage"])
        w.import_menu.setTitle("Import")
        m.addMenu(w.import_menu)
        w.export_menu.setTitle("Scene Export")
        m.addMenu(w.export_menu)
        rm = getattr(w, "render_menu", None)
        if rm is not None:
            m.addMenu(rm)
        m.addSeparator()
        for aid in ("edit.undo", "edit.redo"):
            m.addAction(reg[aid])
        m.aboutToShow.connect(self._refresh_proxies)

        # ----- Calc: 3DE's entries, its scripts, then RexJaw's
        self._insert_scripts(w.solve_menu, "main.calc", CALC_SCRIPTS, before_id="solve.cancel")
        # ----- Playback
        pm = getattr(w, "playback_menu", None)
        if pm is not None:
            self._insert_scripts(pm, "main.playback", PLAYBACK_SCRIPTS, after_orange=True)
        # ----- Python
        self._insert_scripts(w.tools_menu, "main.python", (("Script DB Installer...", None),), after_orange=True)
        # ----- Adjustment: 3DE's scripts, RexJaw's adjustment window under them
        am = w.adjust_menu
        have = self._clear(am)
        for t, src in ADJUST_SCRIPTS:
            am.addAction(self._entry("main.adjust", t, src))
        if have:
            am.addSeparator()
            for a in have.values():
                am.addAction(a)

    def adjust_script(self, which: str, open_window: bool = True) -> int:
        """The Adjustment menu's scripts: parameters of the selection (or the
        current camera) added to the parameter adjustment window."""
        from rexjaw.core.adjust import script_params as S

        w = self.w
        p = w.session.project
        sel = [p.try_find(i) for i in w.browser.selected_ids()]
        sel = [n for n in sel if n is not None]
        cam = w.active_camera()
        if which == "points":
            keys = S.point_keys([n for n in sel if n.KIND == "point"])
            why = "select survey points first"
        elif which == "distance":
            keys = S.distance_keys([n for n in sel if n.KIND == "constraint"])
            why = "select distance constraints first"
        elif which == "plane":
            keys = S.plane_keys([n for n in sel if n.KIND == "constraint"])
            why = "select plane constraints first"
        elif which == "zoom":
            keys = S.zoom_keys(cam) if cam is not None else []
            why = "make a camera current first"
        elif which == "path":
            keys = S.path_keys(cam) if cam is not None else []
            why = "make a camera current first"
        else:
            g = getattr(getattr(w, "panel_windows", None), "graph", None)
            keys = S.cv_keys(g.view.selection()) if g is not None else []
            why = "select curve keys in the Curve Editor first"
        if not keys:
            w.statusBar().showMessage(f"Adjustment: {why}.", 5000)
            return 0
        cmds = S.add_cmds(p, keys)
        if cmds:
            w.session.batch("Add adjustment parameters", cmds)
        ext = getattr(w, "extensions", {}).get("adjust_window")
        if open_window and ext and "open" in ext:
            ext["open"]()
        w.statusBar().showMessage(f"Adjustment: {len(keys)} parameter(s) in the adjustment window", 5000)
        return len(keys)

    def _insert_scripts(self, menu: QMenu, prefix: str, items, after_orange: bool = False,
                        before_id: str = "") -> None:
        """3DE's script entries where 3DE has them: after the menu's own entries
        (or after its orange ones), RexJaw's orange tools moving under a separator."""
        acts = list(menu.actions())
        first_or = next((i for i, a in enumerate(acts) if a.property("orange")), None)
        anchor = next((i for i, a in enumerate(acts) if before_id and a.objectName() == before_id), None)
        if anchor is not None:
            pos = anchor
            while pos > 0 and acts[pos - 1].isSeparator():
                pos -= 1
        elif after_orange and first_or is not None:
            pos = next((i for i in range(first_or, len(acts)) if not acts[i].property("orange")), len(acts))
        else:
            pos = first_or if first_or is not None else len(acts)
            while pos > 0 and acts[pos - 1].isSeparator():
                pos -= 1
        before = acts[pos] if pos < len(acts) else None
        new = self._entries(prefix, items)
        for a in new:
            menu.insertAction(before, a)
        if before is not None and not before.isSeparator():
            menu.insertSeparator(before)
        menu.aboutToShow.connect(self._refresh_proxies)


def install(window):
    mm = MainMenus(window)
    window.main_menus = mm
    return mm
