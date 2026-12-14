"""Menus of each panel (3DE style): in the panel's header, right after its name,
"Edit  View  Options ..." as in 3DE's Object Browser, Point Browser and Lineup
view, holding what that panel is for.

The menus hold the application's own actions (rexjaw.ui.actions registry), so
an entry has the same shortcut and on/off state as everywhere else, and an
action whose extension is missing is left out. Panels with nothing to offer get
no menu bar. ``PANE_MENUS``: dock object name -> ((menu title, (action id |
None = separator, ...)), ...). A tuple entry ("Title", (...)) inside a menu is
a submenu. An id or title starting with ``*`` is written in 3DE's script orange.
A menu titled ``@`` is the panel's name itself (3DE: clicking "Deviation
Browser" in the header opens that window's own menu). Items ``"@config"``: the
window's Config menu (Add Pane, view layouts), as the view panes have.
"""
from __future__ import annotations

from PySide6.QtWidgets import QMenu, QMenuBar, QVBoxLayout, QWidget

from rexjaw.ui.menu_look import orange

_TRACK = ("track.run", "track.forward", "track.backward", "track.both", "track.stop", None,
          "track.one_back", "track.one_forward")
_KEYS = ("track.toggle_key", "track.toggle_valid", "track.prev_key", "track.next_key", None,
         "track.delete_key", "track.delete_frame", "track.interpolate")
_CUT = ("track.end_here", ("Delete Curve", ("track.cut_before", "track.cut_after", "track.delete_curve")))

PANE_MENUS: dict[str, tuple] = {
    "dock.browser": (
        ("Edit", (("Add", ("create.camera", "create.reference", "create.lens", None, "create.group_camera",
                           "create.group_object", "create.group_mocap", None, "create.point")),
                  None, "edit.delete")),
        ("View", ("model.show_hidden", "track.show_hidden")),
    ),
    "dock.track_points": (
        ("@", ("ptb.show.all", "ptb.show.points", "ptb.show.cameras", "ptb.show.groups", "ptb.show.lenses")),
        ("Edit", ("ob.add_camera", "ob.add_reference", "ob.add_group", "ob.add_lens", "ob.delete", None,
                  "*ob.to_surveyed", "*ob.copy_ref", "*or.copy_mocap", "*ob.dup_camera", "*ob.dup_lens",
                  "*ob.dup_group", "*ob.dup_point", "*ob.move_points", "*ob.rename", None,
                  "create.point", "track.prev_point", "track.next_point", None,
                  "ptb.select_all", "ptb.deselect_all", "ptb.invert_selection")),
        ("View", (("Configure Point Infos", tuple(f"ob.info.{k}" for k in (
            "calc", "survey", "tracking", "weight", "lock", "infinite", "fov", "blend", "autotrack"))), None,
                  "*mt.hide_selected", "*mt.toggle_hide", "*mt.unhide_all", "*mt.unhide_selected", None,
                  "track.hide", "track.show_hidden")),
        ("Config", "@config"),
    ),
    "dock.attributes": (("@", ("attrs.close",)), ("Config", "@config")),
    "dock.track_settings": (
        ("Track", _TRACK + (None, "track.flip_direction", None) + _CUT),
        ("Keys", _KEYS),
        ("Options", ("track.manual_mode", "track.mask_tool", "track.center_2d", None, "track.zoom_window",
                     "view.image_controls")),
    ),
    "dock.footage": (
        ("File", ("file.import_footage", None, "create.camera", "create.reference")),
        ("Buffer", ("play.buffer", "play.clear_buffer", None, "play.export_buffer", "play.import_buffer",
                    "play.delete_buffer_files")),
    ),
    "dock.graph_editor": (
        ("Edit", ("curves.insert_key", None, "curves.smooth", "curves.reduce", "curves.bake", None,
                  "solve.filter_all", None, "curves.lock", "curves.unlock")),
        ("View", ("curves.deviation", "curves.frame", "curves.isolate")),
        ("*Find", ("*solve.find_outliers", "*solve.disable_outliers")),
    ),
    "dock.deviation_browser": (
        ("@", ("devb.reset_view", None,
               ("Show Point Deviation Curves", ("devb.points.none", "devb.points.selected", "devb.points.active",
                                                "devb.points.non_hidden", "devb.points.all")),
               ("Show Point Weight Curves", ("devb.weights.none", "devb.weights.selected", "devb.weights.all")),
               "devb.show_average", "devb.show_value", None, "*devb.recalc", "*devb.reset_curves")),
        ("Edit", ("devb.delete_cvs", ("Set CVs to", ("devb.cv_smooth", "devb.cv_broken", "devb.cv_linear")),
                  "devb.flatten_tangents", "devb.smooth_tangents", None, "*devb.edit_keys")),
        ("Options", ("devb.sync_panes", "devb.auto_view_all")),
        ("Config", "@config"),
        ("*Find", ("*devb.find_max",)),
    ),
    "dock.timeline": (("View", ("timeline.reset_view",)),),
    "dock.solve": (
        ("Calc", ("solve.run", "solve.refine", "solve.current_frame", None, "solve.cancel")),
        ("Tools", ("adjust.open", None, "solve.find_outliers", "solve.disable_outliers", None,
                   "pivot.solve_group")),
        ("3DE", ("calc.compare_3de", "calc.restore_3de")),
    ),
    "dock.solve_constraints": (("Edit", ("solve.add_constraint",)),),
    "dock.solve_survey": (("File", ("solve.import_survey",)),),
    "dock.solve_outliers": (("Edit", ("solve.find_outliers", "solve.disable_outliers")),),
    "dock.pivot_editor": (("Calc", ("pivot.solve_group",)),),
    "dock.lens_editor": (
        ("Lens", ("lens.library_load", "lens.library_save", None, "lens.file_import", "lens.file_export",
                  "import.lens_metadata", None, "export.lens_stmaps")),
        ("View", ("view.lens_undistort", "view.lens_grid", None, "lens.line_tool", None, "lens.calibration")),
    ),
    "dock.lens_calibration": (
        ("View", ("view.lens_undistort", "view.lens_grid", None, "lens.line_tool")),
    ),
    "dock.view3d_geometry": (
        ("Add", ("view3d.add_cube", "view3d.add_plane", "view3d.add_sphere", "view3d.add_cylinder", None,
                 "view3d.mesh_from_points", "view3d.import_geometry")),
        ("Edit", ("model.select", "model.move", "model.rotate", "model.scale", None, "model.duplicate",
                  None, "view3d.snap_closest", "view3d.snap_ray", None, "model.show_hidden")),
        ("Lineup", ("view3d.lineup", "view3d.lineup_align", "view3d.lineup_align_scale",
                    "view3d.lineup_undo_point", "view3d.lineup_clear", None,
                    "lineup.extract_vertex", "lineup.extract_edge", "lineup.extract_face", None,
                    "lineup.project", "lineup.project_survey", "lineup.show_projected")),
        ("View", ("view3d.overlay_cycle", "view3d.compare_cycle", "view3d.flicker", None,
                  "view3d.project_plate", "view3d.ref_frame")),
    ),
    "dock.script_editor": (("File", ("pipeline.run_script",)),),
}


def _fill(menu: QMenu, items, reg) -> bool:
    """Add actions to a menu; returns whether anything was added."""
    added, pending_sep = False, False
    for it in items:
        if it is None:
            pending_sep = added
            continue
        if isinstance(it, tuple):
            sub = QMenu(it[0].lstrip("*"), menu)
            if it[0].startswith("*"):
                orange(sub)
            if not _fill(sub, it[1], reg):
                continue
            if pending_sep:
                menu.addSeparator()
            menu.addMenu(sub)
        else:
            act = reg.actions.get(it.lstrip("*"))
            if act is None:
                continue
            if it.startswith("*"):
                orange(act)
            if pending_sep:
                menu.addSeparator()
            menu.addAction(act)
        added, pending_sep = True, False
    return added


def menu_bar(dock, spec, reg) -> QMenuBar | None:
    """A thin menu bar for a panel, or None when none of its actions exist."""
    bar = QMenuBar()
    bar.setObjectName("paneMenu")
    bar.setNativeMenuBar(False)
    for title, items in spec:
        if title == "@":
            continue                        # the panel name's menu: title_menu()
        if items == "@config":
            make_cfg = getattr(reg.parent, "dock_config_menu", None)
            cfg = make_cfg(dock) if callable(make_cfg) else getattr(reg.parent, "config_menu", None)
            if cfg is not None:
                bar.addMenu(cfg)
            continue
        m = QMenu(title.lstrip("*"), bar)
        if title.startswith("*"):
            orange(m)
        if _fill(m, items, reg):
            bar.addMenu(m)
    return bar if bar.actions() else None


def title_menu(dock, spec, reg) -> QMenu | None:
    """The menu opened from the panel's name (spec entry "@"), or None."""
    for title, items in spec:
        if title == "@":
            m = QMenu(dock.windowTitle(), dock)
            return m if _fill(m, items, reg) else None
    return None


def install(window) -> None:
    """Put the menu bars on the window's panels (after the extensions added theirs)."""
    for d in window.docks:
        spec = PANE_MENUS.get(d.objectName())
        if not spec or getattr(d, "pane_menu", None) is not None:
            continue
        bar = menu_bar(d, spec, window.reg)
        title = d.titleBarWidget()
        tm = title_menu(d, spec, window.reg)
        if tm is not None:
            d.title_menu = tm
            if hasattr(title, "set_title_menu"):
                title.set_title_menu(tm)
            elif bar is not None:
                bar.insertMenu(bar.actions()[0] if bar.actions() else None, tm)
        if bar is None:
            continue
        if hasattr(title, "set_menu"):
            title.set_menu(bar)          # in the panel's header, after its name (3DE)
        else:
            holder = d.widget()
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)
            lay.addWidget(bar)
            lay.addWidget(holder, 1)
            d.setWidget(box)
        d.pane_menu = bar
        if not hasattr(d, "panel"):
            d.panel = d.widget()
