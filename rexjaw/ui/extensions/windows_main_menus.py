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
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.menu_look import orange

# 3DE's Export Project submenu: (text, RexJaw action or None)
EXPORT_PROJECT = (("3DS MAX...", "pipeline.export.max"), ("After Effects...", "pipeline.export.aftereffects"), ("Alembic...", "pipeline.export.alembic"),
                  ("Blender...", "pipeline.export.blender"), ("Cinema 4D...", "pipeline.export.cinema4d"),
                  ("FBX...", "pipeline.export.fbx"), ("Fusion...", "pipeline.export.fusion"), ("Houdini...", "pipeline.export.houdini"),
                  ("LightWave...", "pipeline.export.lightwave"), ("Maya...", "pipeline.export.maya"), ("Nuke...", "pipeline.export.nuke"),
                  ("Softimage XSI...", "pipeline.export.xsi"), ("USD...", "pipeline.export.usd"))
FILE_IMPORT = (("Import 2D Tracks...", "pipeline.import_tracks3de"), ("Import 3ality Metadata", "pipeline.import_3ality"),
               ("Import Alembic...", "view3d.import_geometry"), ("Import Distortion from STMap Sequence...", "pipeline.import_stmap_seq"),
               ("Import Kuper...", "pipeline.import_kuper"), ("Import Lens...", "lens.file_import"), ("Import Matrix...", "pipeline.import_matrix"),
               ("Import Multiple Reference Frames...", "pipeline.import_ref_frames"), ("Import OBJ Sequence...", "view3d.import_obj_sequence"),
               ("Import Raw LIDAR Scan...", "view3d.import_geometry"),
               ("Import Survey Textfile...", "solve.import_survey"), ("Import USD...", "pipeline.import_usd"),
               ("Import Zeiss Extended Metadata...", "pipeline.import_zeiss"))
FILE_EXPORT = (("Export 2D Track Plain Ascii...", "pipeline.export.tracks"),
               ("Export 2D Tracks to After Effects...", "pipeline.export.tracks_ae"), ("Export 2D Tracks to Flame...", "pipeline.export.tracks_flame"),
               ("Export 2D Tracks...", "pipeline.export.tracks3de"), ("Export 3D Models as OBJ...", "or.export_obj"),
               ("Export Convergence Distance", "pipeline.export.convergence"), ("Export Distortion as Flame Matchbox Node", "pipeline.export.matchbox"),
               ("Export Distortion to After Effects Mesh Warp...", "pipeline.export.ae_warp"), ("Export Kuper...", "pipeline.export.kuper"),
               ("Export Lens...", "lens.file_export"), ("Export Matrix...", "pipeline.export.matrix"),
               ("Export Multiple Tracks To Nuke...", "pipeline.export.tracks_nuke"),
               ("Export Nuke CornerPin2D Node Stereo Stabilizing", "pipeline.export.cornerpin_stereo"),
               ("Export Nuke Grid Warp Rolling Shutter & Distortion...", "pipeline.export.rs_ld"),
               ("Export Nuke LD_3DE4 Lens Distortion Node", "pipeline.export.nuke_ld"), ("Export Survey Textfile...", "pipeline.export_survey"))
ASCII = (("Export...", "pipeline.export.3de"), ("Import...", "file.open_3de"), ("Merge...", "file.merge_3de"))
CALC_SCRIPTS = (("Calc LSF - Current Point Group...", "solve.lsf_group"), ("Calc LSF - Single Frame Only", "solve.lsf_frame"),
                ("Calc Lens Distortion Overscan Bounding Box", "dg.overscan_box"), ("Convert To Stereo", "solve.convert_stereo"),
                ("Extract Overall Motion of Mocap PGroup", "or.mocap_motion"), ("LSF Sequence Tool...", "solve.lsf_sequence"),
                ("Scale Stereo Project Interocular", "solve.scale_interocular"), ("Triangulate Mocap Points From Sync'ed Cameras", "solve.triangulate_mocap"),
                ("Triangulate Points", "solve.triangulate_points"))
PLAYBACK_SCRIPTS = (("Export Fast Buffer Compression File...", "pipeline.export.fast_buffer"),
                    ("Import Reference Camera Footage...", "pipeline.import_ref_footage"))
ADJUST_SCRIPTS = (("Adjust 2DLUT Samples...", "adjust.script_lut"), ("Adjust Camera Path...", "adjust.script_path"),
                  ("Adjust Curve Vertices...", "adjust.script_cvs"),
                  ("Adjust Distance Constraint...", "adjust.script_distance"),
                  ("Adjust Focus Curve Scale & Offset...", "adjust.script_focus"), ("Adjust I/O Curve Scale & Offset...", "adjust.script_io"),
                  ("Adjust Multiple Survey Points...", "adjust.script_points"),
                  ("Adjust Near Nodal Camera Move...", "adjust.script_nodal"), ("Adjust Piggyback Cameras Constraint...", "adjust.script_piggy"),
                  ("Adjust Plane Constraint...", "adjust.script_plane"),
                  ("Adjust Secondary Stereo Zoom Offset...", "adjust.script_szoom"),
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
                ("adjust.script_zoom", "Adjust Zoom Curve Scale & Offset...", "zoom"),
                ("adjust.script_lut", "Adjust 2DLUT Samples...", "lut"),
                ("adjust.script_focus", "Adjust Focus Curve Scale & Offset...", "focus"),
                ("adjust.script_io", "Adjust I/O Curve Scale & Offset...", "io"),
                ("adjust.script_nodal", "Adjust Near Nodal Camera Move...", "nodal"),
                ("adjust.script_piggy", "Adjust Piggyback Cameras Constraint...", "piggy"),
                ("adjust.script_szoom", "Adjust Secondary Stereo Zoom Offset...", "szoom")):
            window.reg.add(aid, text, lambda which=which: self.adjust_script(which),
                           "Add parameters to the parameter adjustment window")
        window.reg.add("pipeline.import_ref_frames", "Import Multiple Reference Frames...",
                       lambda: self.import_reference(fill=False), "One reference camera per image")
        window.reg.add("pipeline.import_ref_footage", "Import Reference Camera Footage...",
                       lambda: self.import_reference(fill=True),
                       "Images for the reference cameras that have none (new reference cameras for the rest)")
        for aid, text, slot, tip in (
                ("solve.lsf_frame", "Calc LSF - Single Frame Only", self.lsf_frame,
                 "Fit the camera at this frame to the tracks of points with 3D positions"),
                ("solve.lsf_group", "Calc LSF - Current Point Group...", self.lsf_group,
                 "Fit the camera (camera group) or the object group frame by frame"),
                ("solve.lsf_sequence", "LSF Sequence Tool...", self.lsf_sequence,
                 "Fit the current point group over a chosen frame range"),
                ("solve.convert_stereo", "Convert To Stereo", self.convert_stereo,
                 "Give the current camera a stereo partner (right eye)"),
                ("solve.scale_interocular", "Scale Stereo Project Interocular", self.scale_interocular,
                 "Scale the scene so the stereo cameras are the Interocular apart"),
                ("solve.triangulate_mocap", "Triangulate Mocap Points From Sync'ed Cameras", self.triangulate_mocap,
                 "Mocap point positions per frame from the cameras that see them")):
            window.reg.add(aid, text, slot, tip)
        for aid, text, slot in (
                ("pipeline.import_3ality", "Import 3ality Metadata", lambda: self.import_metadata("3ality")),
                ("pipeline.import_zeiss", "Import Zeiss Extended Metadata...", lambda: self.import_metadata("zeiss")),
                ("pipeline.import_stmap_seq", "Import Distortion from STMap Sequence...", self.import_stmap_sequence),
                ("pipeline.import_kuper", "Import Kuper...", self.import_kuper),
                ("pipeline.import_matrix", "Import Matrix...", self.import_matrix),
                ("pipeline.import_usd", "Import USD...", self.import_usd),
                ("pipeline.export.tracks_flame", "Export 2D Tracks to Flame...", self.export_flame_tracks),
                ("pipeline.export.convergence", "Export Convergence Distance", self.export_convergence),
                ("pipeline.export.matchbox", "Export Distortion as Flame Matchbox Node", self.export_matchbox),
                ("pipeline.export.ae_warp", "Export Distortion to After Effects Mesh Warp...", self.export_ae_warp),
                ("pipeline.export.kuper", "Export Kuper...", self.export_kuper),
                ("pipeline.export.matrix", "Export Matrix...", self.export_matrix),
                ("pipeline.export.cornerpin_stereo", "Export Nuke CornerPin2D Node Stereo Stabilizing",
                 self.export_cornerpin_stereo),
                ("pipeline.export.rs_ld", "Export Nuke Grid Warp Rolling Shutter & Distortion...", self.export_rs_ld),
                ("pipeline.export.fast_buffer", "Export Fast Buffer Compression File...", self.export_fast_buffer),
                ("pipeline.script_db", "Script DB Installer...", self.script_db),
                ("file.merge_3de", "Merge 3DEqualizer Scene...", self.merge_3de)):
            window.reg.add(aid, text, slot)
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

    # ----------------------------------------------------------- File menu

    def _cam_or_say(self, what: str):
        cam = self.w.active_camera()
        if cam is None:
            QMessageBox.information(self.w, what, "Make a camera current first.")
        return cam

    def _run(self, what: str, fn):
        """fn() -> message; errors shown in a box."""
        try:
            msg = fn()
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            QMessageBox.warning(self.w, what, str(e))
            return None
        if msg:
            self._msg(str(msg))
        return msg

    def _save(self, what: str, name: str, filt: str, path=None):
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self.w, what, name, filt)
        return path or None

    def _open(self, what: str, filt: str, path=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.w, what, "", filt)
        return path or None

    def _folder(self, what: str, folder=None):
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self.w, what)
        return folder or None

    def export_flame_tracks(self, folder=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export 2D Tracks to Flame")
        folder = cam and self._folder("Export 2D Tracks to Flame", folder)
        if not folder:
            return None
        p = self.w.session.project
        sel = [p.try_find(i) for i in self.w.browser.selected_ids()]
        pts = [n for n in sel if n is not None and n.KIND == "point"] or list(p.points())
        return self._run("Export 2D Tracks to Flame",
                         lambda: f"{len(FT.write_flame_tracks(p, cam, pts, folder))} Flame track file(s) written")

    def export_convergence(self, path=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Convergence Distance")
        path = cam and self._save("Export Convergence Distance", "convergence.txt", "Text (*.txt)", path)
        if path:
            return self._run("Export Convergence Distance",
                             lambda: f"Written {FT.write_convergence(self.w.session.project, cam, path)}")
        return None

    def export_matchbox(self, folder=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Distortion as Flame Matchbox Node")
        folder = cam and self._folder("Flame Matchbox folder", folder)
        if folder:
            return self._run("Flame Matchbox", lambda: "Matchbox written: " + FT.write_flame_matchbox(
                self.w.session.project, cam, folder, float(self.w.playback.frame))[0])
        return None

    def export_ae_warp(self, folder=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Distortion to After Effects")
        folder = cam and self._folder("After Effects distortion folder", folder)
        if folder:
            return self._run("After Effects distortion", lambda: "Written " + FT.write_ae_mesh_warp(
                self.w.session.project, cam, folder, float(self.w.playback.frame))[0])
        return None

    def export_kuper(self, path=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Kuper")
        path = cam and self._save("Export Kuper", "camera.kuper.txt", "Text (*.txt);;All files (*)", path)
        if path:
            return self._run("Export Kuper", lambda: f"Written {FT.write_kuper(self.w.session.project, cam, path)}")
        return None

    def import_kuper(self, path=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Import Kuper")
        path = cam and self._open("Import Kuper", "Text (*.txt *.kup *.csv);;All files (*)", path)
        if not path:
            return None

        def go():
            cmds, n = FT.kuper_commands(self.w.session.project, cam, path)
            self.w.session.batch("Import Kuper", cmds)
            return f"Imported {n} Kuper frame(s)"
        return self._run("Import Kuper", go)

    def export_matrix(self, path=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Matrix")
        path = cam and self._save("Export Matrix", "matrix.txt", "Text (*.txt)", path)
        if path:
            return self._run("Export Matrix", lambda: f"Written {FT.write_matrix(self.w.session.project, cam, path)}")
        return None

    def import_matrix(self, path=None):
        from rexjaw.core import file_tools as FT
        from rexjaw.core.lens import matrix as MX

        cam = self._cam_or_say("Import Matrix")
        path = cam and self._open("Import Matrix", "Text (*.txt);;All files (*)", path)
        if not path:
            return None

        def go():
            data = FT.read_matrix(path)
            p = self.w.session.project
            cmds = []
            for f, m in data.items():
                cmds.append(MX.set_cmd(p, cam.id, f, m, "Import matrix"))
                cmds[-1].do(p)              # later frames build on the earlier ones
            for c in reversed(cmds):
                c.undo(p)
            self.w.session.batch("Import matrix", cmds)
            return f"Imported the matrix of {len(data)} frame(s)"
        return self._run("Import Matrix", go)

    def export_cornerpin_stereo(self, path=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Nuke CornerPin2D")
        path = cam and self._save("Export Nuke CornerPin2D", "stereo_stabilize.nk", "Nuke (*.nk)", path)
        if path:
            return self._run("Export Nuke CornerPin2D", lambda: "Written " + FT.write_nuke_cornerpin_stereo(
                self.w.session.project, cam, path))
        return None

    def export_rs_ld(self, folder=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Nuke Rolling Shutter & Distortion")
        folder = cam and self._folder("Rolling shutter & distortion STMaps folder", folder)
        if folder:
            return self._run("Export Nuke Rolling Shutter & Distortion", lambda: "Written " + FT.write_rs_distortion_stmaps(
                self.w.session.project, cam, folder)[0])
        return None

    def import_metadata(self, kind: str, path=None):
        from rexjaw.core import file_tools as FT

        what = "Import 3ality Metadata" if kind == "3ality" else "Import Zeiss Extended Metadata"
        cam = self._cam_or_say(what)
        path = cam and self._open(what, "Metadata (*.csv *.txt *.json);;All files (*)", path)
        if not path:
            return None

        def go():
            cmds, used = FT.metadata_commands(self.w.session.project, cam, path,
                                              0.001 if kind == "zeiss" else 1.0)
            if not cmds:
                raise ValueError("no focal / focus / interaxial / convergence column found")
            self.w.session.batch(what, cmds)
            return f"Imported {', '.join(used)}"
        return self._run(what, go)

    def import_stmap_sequence(self, paths=None):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Import Distortion from STMap Sequence")
        if cam is None:
            return None
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(self.w, "STMap sequence", "", "STMap (*.exr *.tif *.tiff)")
        if not paths:
            return None

        def go():
            cmds, errs = FT.stmap_sequence_commands(self.w.session.project, cam, paths)
            self.w.session.batch("Import distortion from STMap sequence", cmds)
            return f"Fitted {len(errs)} frame(s), worst {max(errs):.3f} px" if errs else "No frame read"
        return self._run("Import Distortion from STMap Sequence", go)

    def import_usd(self, path=None):
        from rexjaw.core import file_tools as FT

        path = self._open("Import USD", "USD text (*.usda);;All files (*)", path)
        if not path:
            return None

        def go():
            cmds, made = FT.usd_import_commands(self.w.session.project, path)
            self.w.session.batch("Import USD", cmds)
            return f"Imported {len(made)} camera(s)"
        return self._run("Import USD", go)

    def export_fast_buffer(self, path=None, proxy: int = 2):
        from rexjaw.core import file_tools as FT

        cam = self._cam_or_say("Export Fast Buffer Compression File")
        if cam is None or not cam.footage:
            return None
        path = self._save("Export Fast Buffer Compression File", f"{cam.name}_buffer.npz", "Buffer (*.npz)", path)
        if not path:
            return None
        plates = self.w.plates

        def frames():
            for f in range(int(cam.first_frame), int(cam.last_frame) + 1):
                img = plates.frame_blocking(cam, f, 1)
                if img is not None:
                    yield f, img
        return self._run("Fast Buffer", lambda: f"{FT.write_fast_buffer(frames(), path, proxy)} frame(s) written")

    def merge_3de(self, path=None):
        from rexjaw.core import file_tools as FT
        from rexjaw.core.tde import scene_import

        path = self._open("Merge 3DEqualizer Scene", "3DEqualizer scene for RexJaw (*.3de.json *.json)", path)
        if not path:
            return None

        def go():
            res = scene_import.import_scene(path)
            cmds = FT.merge_commands(self.w.session.project, res.project)
            self.w.session.batch("Merge 3DEqualizer scene", cmds)
            return f"Merged {len(cmds)} item(s)"
        return self._run("Merge 3DEqualizer Scene", go)

    # ------------------------------------------------------------- scripts

    def scripts_dir(self):
        from rexjaw.core.config import config_dir

        d = config_dir() / "scripts"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def script_db(self, paths=None) -> int:
        """Script DB Installer: Python scripts copied into RexJaw's scripts
        folder; they are listed under Python > Installed Scripts."""
        import shutil

        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(self.w, "Script DB Installer", "", "Python (*.py)")
        n = 0
        for src in paths or ():
            shutil.copy2(src, self.scripts_dir())
            n += 1
        if n:
            self._msg(f"{n} script(s) installed in {self.scripts_dir()}")
        return n

    def _fill_installed(self, menu: QMenu) -> None:
        menu.clear()
        import re

        from rexjaw.ui.start_dirs import DIRS, FLAGS

        dirs = [self.scripts_dir()] + ([Path(DIRS["python"])] if DIRS.get("python") else [])
        files = sorted({f for d in dirs if d.is_dir() for f in d.glob("*.py")}, key=lambda f: f.name)
        if FLAGS.get("latest_scripts_only"):             # Preferences: Show Latest Python Scripts Only
            newest: dict = {}
            for f in files:
                base = re.sub(r"[_ ]?v\d+$", "", f.stem)
                if base not in newest or f.stat().st_mtime > newest[base].stat().st_mtime:
                    newest[base] = f
            files = sorted(newest.values(), key=lambda f: f.name)
        for f in files:
            menu.addAction(f.stem.replace("_", " "), lambda f=f: self.run_installed(f))
        if files:
            from rexjaw.ui.start_dirs import open_in_editor

            menu.addSeparator()
            ed = menu.addMenu("Edit")
            for f in files:
                ed.addAction(f.stem.replace("_", " "), lambda f=f: open_in_editor(f))
        if not files:
            a = menu.addAction("(none: Script DB Installer...)")
            a.setEnabled(False)

    def run_installed(self, path) -> None:
        import numpy as np

        ns = {"session": self.w.session, "window": self.w, "project": self.w.session.project, "np": np,
              "__name__": "__main__", "__file__": str(path)}
        try:
            exec(compile(open(path, encoding="utf-8").read(), str(path), "exec"), ns)
        except Exception as e:                       # a user script: report, never crash
            QMessageBox.warning(self.w, "Script", f"{path.name}: {e}")

    # ----------------------------------------------------------- Calc scripts

    def _msg(self, text: str, ms: int = 6000) -> None:
        self.w.statusBar().showMessage(text, ms)

    def _current_group(self):
        p = self.w.session.project
        for i in self.w.browser.selected_ids():
            n = p.try_find(i)
            if n is None:
                continue
            if n.KIND == "group":
                return n
            if n.KIND == "point":
                return p.group_of(n.id)
        return next((g for g in p.groups if g.kind == "camera"), None)

    def _lsf(self, frames, label: str) -> int:
        from rexjaw.core.solve.lsf import lsf_cmds

        cam, g = self.w.active_camera(), self._current_group()
        if cam is None or g is None:
            self._msg(f"{label}: needs a camera and a point group.")
            return 0
        cmds, rep = lsf_cmds(self.w.session.project, cam, g, frames)
        done = {k: v for k, v in rep.items() if k != "skipped"}
        if cmds and done:
            self.w.session.batch(label, cmds)
        sk = len(rep["skipped"])
        avg = (sum(done.values()) / len(done)) if done else 0.0
        self._msg(f"{label}: {len(done)} frame(s) fitted, {avg:.3f} px average" +
                  (f", {sk} skipped (fewer than 4 points with 3D positions)" if sk else ""))
        return len(done)

    def lsf_frame(self) -> int:
        return self._lsf([int(self.w.playback.frame)], "Calc LSF - single frame")

    def lsf_group(self) -> int:
        cam = self.w.active_camera()
        if cam is None:
            return 0
        return self._lsf(range(int(cam.first_frame), int(cam.last_frame) + 1), "Calc LSF - current point group")

    def lsf_sequence(self, first: int | None = None, last: int | None = None) -> int:
        cam = self.w.active_camera()
        if cam is None:
            return 0
        if first is None or last is None:
            from PySide6.QtWidgets import QInputDialog

            first, ok = QInputDialog.getInt(self.w, "LSF Sequence Tool", "First frame", int(cam.first_frame))
            if not ok:
                return 0
            last, ok = QInputDialog.getInt(self.w, "LSF Sequence Tool", "Last frame", int(cam.last_frame))
            if not ok:
                return 0
        return self._lsf(range(int(min(first, last)), int(max(first, last)) + 1), "LSF sequence")

    def convert_stereo(self) -> bool:
        from rexjaw.core.solve.stereo_tools import convert_to_stereo_cmds

        cam = self.w.active_camera()
        if cam is None:
            self._msg("Convert To Stereo: no camera.")
            return False
        try:
            cmds, new = convert_to_stereo_cmds(self.w.session.project, cam)
        except ValueError as e:
            self._msg(f"Convert To Stereo: {e}.")
            return False
        self.w.session.batch("Convert to stereo", cmds)
        self._msg(f"{cam.name} and {new.name} are a stereo pair")
        return True

    def scale_interocular(self) -> float:
        from rexjaw.core.solve.stereo_tools import scale_interocular_cmds

        cam = self.w.active_camera()
        try:
            cmds, s = scale_interocular_cmds(self.w.session.project, cam) if cam is not None else ([], 1.0)
        except ValueError as e:
            self._msg(f"Scale Stereo Project Interocular: {e}.")
            return 0.0
        if cmds:
            self.w.session.batch("Scale stereo project interocular", cmds)
            self._msg(f"Scene scaled by {s:.5f}")
        return s

    def triangulate_mocap(self) -> int:
        from rexjaw.core.geometry.mocap import triangulate_cmds

        cmds, done, failed = triangulate_cmds(self.w.session.project)
        if cmds:
            self.w.session.batch("Triangulate mocap points", cmds)
        self._msg(f"Triangulated {done} mocap point(s)" + (f", {failed} seen by fewer than 2 cameras" if failed
                                                          else ""))
        return done

    def import_tracks(self, path: str | None = None, frame_shift: int = 0, create_new: bool = False) -> int:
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
            cmds, n = tracks3de_commands(self.w.session.project, cam, path,
                                         frame_shift=frame_shift, create_new=create_new)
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
        m.addMenu(self._menu("3DE Ascii", self._entries("main.file_3de_ascii", ASCII), m))
        m.addMenu(self._menu("Export Project", self._entries("main.export", EXPORT_PROJECT), m))
        fm = QMenu("File", m)
        for title, items in (("Export", FILE_EXPORT), ("Import", FILE_IMPORT)):
            fm.addMenu(self._menu(title, self._entries(f"main.file_{_slug(title)}", items), fm))
        m.addMenu(fm)
        m.addSeparator()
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
        m.addSeparator()
        m.addAction(P("About...", "file.about"))
        m.aboutToShow.connect(self._refresh_proxies)

        # ----- Calc: 3DE's entries, its scripts, then RexJaw's
        self._insert_scripts(w.solve_menu, "main.calc", CALC_SCRIPTS, before_id="solve.cancel")
        # ----- Playback
        pm = getattr(w, "playback_menu", None)
        if pm is not None:
            reset_act = next((a for a in pm.actions() if a.objectName() == "play.reset_range"), None)
            for a in self._entries("main.playback", PLAYBACK_SCRIPTS):
                pm.insertAction(reset_act, a)
            buf_act = reg.get("play.buffer")
            if buf_act is not None and buf_act in pm.actions():
                pm.insertSeparator(buf_act)
            pm.aboutToShow.connect(self._refresh_proxies)
        # ----- Python
        inst = QMenu("Installed Scripts", w.tools_menu)
        inst.aboutToShow.connect(lambda: self._fill_installed(inst))
        w.tools_menu.addMenu(inst)
        # ----- Adjustment: 3DE's scripts, RexJaw's adjustment window under them
        am = w.adjust_menu
        have = self._clear(am)
        for t, src in ADJUST_SCRIPTS:
            am.addAction(self._entry("main.adjust", t, src))
        extra = [a for aid, a in have.items() if not aid.startswith("adjust.script_")]
        if extra:
            am.addSeparator()
            for a in extra:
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
        elif which in ("focus", "io", "nodal", "piggy", "szoom"):
            fn = {"focus": S.focus_keys, "io": S.io_keys, "nodal": S.nodal_keys, "piggy": S.piggy_keys,
                  "szoom": S.stereo_zoom_keys}[which]
            keys = fn(cam) if cam is not None else []
            why = "make a camera current first"
        elif which == "lut":
            from rexjaw.core.geometry import xform

            lens = xform.lens_of(p, cam) if cam is not None else None
            keys = S.lut_keys(lens) if lens is not None and lens.model not in ("", "none") else []
            why = "the current camera needs a lens with a distortion model"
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
