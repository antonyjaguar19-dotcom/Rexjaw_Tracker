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

from PySide6.QtWidgets import QMenu

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.menu_look import orange

# 3DE's Export Project submenu: (text, RexJaw action or None)
EXPORT_PROJECT = (("3DS MAX...", None), ("After Effects...", None), ("Alembic...", None),
                  ("Blender...", "pipeline.export.blender"), ("Cinema 4D...", None),
                  ("FBX...", "pipeline.export.fbx"), ("Fusion...", None), ("Houdini...", "pipeline.export.houdini"),
                  ("LightWave...", None), ("Maya...", "pipeline.export.maya"), ("Nuke...", "pipeline.export.nuke"),
                  ("Softimage XSI...", None), ("USD...", None))
FILE_IMPORT = (("Import 2D Tracks...", None), ("Import 3ality Metadata", None),
               ("Import Alembic...", "view3d.import_geometry"), ("Import Distortion from STMap Sequence...", None),
               ("Import Kuper...", None), ("Import Lens...", "lens.file_import"), ("Import Matrix...", None),
               ("Import Multiple Reference Frames...", None), ("Import OBJ Sequence...", None),
               ("Import Raw LIDAR Scan...", "view3d.import_geometry"),
               ("Import Survey Textfile...", "solve.import_survey"), ("Import USD...", None),
               ("Import Zeiss Extended Metadata...", None))
FILE_EXPORT = (("Export 2D Track Plain Ascii...", "pipeline.export.tracks"),
               ("Export 2D Tracks to After Effects...", None), ("Export 2D Tracks to Flame...", None),
               ("Export 2D Tracks...", "pipeline.export.tracks3de"), ("Export 3D Models as OBJ...", None),
               ("Export Convergence Distance", None), ("Export Distortion as Flame Matchbox Node", None),
               ("Export Distortion to After Effects Mesh Warp...", None), ("Export Kuper...", None),
               ("Export Lens...", "lens.file_export"), ("Export Matrix...", None),
               ("Export Multiple Tracks To Nuke...", None),
               ("Export Nuke CornerPin2D Node Stereo Stabilizing", None),
               ("Export Nuke Grid Warp Rolling Shutter & Distortion...", None),
               ("Export Nuke LD_3DE4 Lens Distortion Node", None), ("Export Survey Textfile...", None))
ASCII = (("Export...", None), ("Import...", "file.open_3de"), ("Merge...", None))
CALC_SCRIPTS = (("Calc LSF - Current Point Group...", None), ("Calc LSF - Single Frame Only", None),
                ("Calc Lens Distortion Overscan Bounding Box", None), ("Convert To Stereo", None),
                ("Extract Overall Motion of Mocap PGroup", None), ("LSF Sequence Tool...", None),
                ("Scale Stereo Project Interocular", None), ("Triangulate Mocap Points From Sync'ed Cameras", None),
                ("Triangulate Points", None))
PLAYBACK_SCRIPTS = (("Export Fast Buffer Compression File...", None),
                    ("Import Reference Camera Footage...", None))
ADJUST_SCRIPTS = ("Adjust 2DLUT Samples...", "Adjust Camera Path...", "Adjust Curve Vertices...",
                  "Adjust Distance Constraint...", "Adjust Focus Curve Scale & Offset...",
                  "Adjust I/O Curve Scale & Offset...", "Adjust Multiple Survey Points...",
                  "Adjust Near Nodal Camera Move...", "Adjust Piggyback Cameras Constraint...",
                  "Adjust Plane Constraint...", "Adjust Secondary Stereo Zoom Offset...",
                  "Adjust Zoom Curve Scale & Offset...")


@dataclass
class _NoOptions:
    pass


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


class MainMenus(ControlWindow):
    def __init__(self, window):
        super().__init__(window, _NoOptions())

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
        for t in ADJUST_SCRIPTS:
            am.addAction(self._entry("main.adjust", t, None))
        if have:
            am.addSeparator()
            for a in have.values():
                am.addAction(a)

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
