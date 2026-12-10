"""3D views and split views: pane layouts, pane types, display toggles, framing.

Hotkeys (defaults): 2 toggles the active pane between 2D and 3D, 3 cycles the
split (one, side by side, stacked, four), 4 maximises the active pane / back
to the split, 5 makes the active pane the through-camera view, O frames the
selection and Shift+O frames everything in the 3D panes.
"""
from __future__ import annotations

import logging

from PySide6.QtWidgets import QMenu

from rexjaw.ui.view3d.context import get_context, read_config, write_config
from rexjaw.ui.view3d.panes import LAYOUT_LABELS, LAYOUTS, PANE_LABELS, PANE_TYPES

log = logging.getLogger("rexjaw.view3d")

_TOGGLES = (
    ("show_grid", "Grid"), ("show_axes", "Axes"), ("show_points", "Points (coloured by error)"),
    ("show_names", "Point names"), ("show_frustums", "Camera cones"), ("show_trails", "Motion trails"),
    ("show_meshes", "Geometry"), ("plate_grid", "Grid over the plate (Lineup)"),
    ("camera_distort", "Lens distortion in through-camera view"),
    ("frame_lines", "Frame lines (Lineup)"), ("lineup_bar", "Roll / focal / distortion bar (Lineup)"),
)


class Views:
    def __init__(self, window):
        self.w = window
        self.ctx = get_context(window)
        self.area = window.view_area

    # ------------------------------------------------------------- actions

    def toggle_2d3d(self) -> None:
        p = self.area.active_pane()
        self.area.set_pane_type(p.index, "perspective" if p.kind == "2d" else "2d")

    def through_camera(self) -> None:
        p = self.area.active_pane()
        self.area.set_pane_type(p.index, "perspective" if p.kind == "camera" else "camera")

    def targets(self) -> list:
        """3D panes an action applies to: the active one if 3D, else all visible ones."""
        act = self.area.active_pane()
        if act.kind != "2d" and act.content is not None:
            return [act.content]
        return self.area.views_3d()

    def frame_selected(self) -> None:
        for v in self.targets():
            v.frame_selected()

    def frame_all(self) -> None:
        for v in self.targets():
            v.frame_all()

    def save_state(self, *_a) -> None:
        write_config(panes=self.area.state())

    def refresh(self, *_a) -> None:
        for v in self.area.views_3d():
            v.update()

    # ---------------------------------------------------------------- menus

    def fill_view_menu(self, m: QMenu, pane=None) -> None:
        lay = m.addMenu("Split")
        for name in LAYOUTS:
            a = lay.addAction(LAYOUT_LABELS[name], lambda n=name: self.area.set_layout(n))
            a.setCheckable(True)
            a.setChecked(self.area.layout_name == name)
        idx = pane.index if pane is not None else self.area.active
        tp = m.addMenu("This view shows")
        for k in PANE_TYPES:
            a = tp.addAction(PANE_LABELS[k], lambda k=k, i=idx: self.area.set_pane_type(i, k))
            a.setCheckable(True)
            a.setChecked(self.area.panes[idx].kind == k)
        s = self.ctx.settings
        pick = m.addMenu("Selectable")
        for aid in ("view3d.select_tracks", "view3d.select_geo"):
            a = self.w.reg.actions.get(aid)
            if a is not None:
                pick.addAction(a)
        show = m.addMenu("Show")
        for key, label in _TOGGLES:
            a = show.addAction(label, lambda key=key: self.ctx.set(**{key: not getattr(self.ctx.settings, key)}))
            a.setCheckable(True)
            a.setChecked(bool(getattr(s, key)))
        tr = show.addMenu("Trail range")
        for span, label in ((0, "Whole shot"), (10, "10 frames around"), (25, "25 frames around"),
                            (50, "50 frames around")):
            a = tr.addAction(label, lambda span=span: self.ctx.set(trail_span=span))
            a.setCheckable(True)
            a.setChecked(s.trail_span == span)


def _pane_of(area, widget):
    for p in area.panes:
        if p.content is widget:
            return p
    return None


def install(window):
    area = getattr(window, "view_area", None)
    if area is None:
        log.warning("No split view area; 3D views disabled")
        return None
    from rexjaw.ui.view3d.widget3d import View3DWidget

    ctx = get_context(window)
    views = Views(window)
    area.factory_3d = lambda kind: View3DWidget(ctx, kind)
    ctx.views = views

    def menu_builder(widget):
        m = QMenu(widget)
        for fn in ctx.menu_sections:
            try:
                fn(m, widget)
            except Exception:
                log.exception("3D menu section failed")
        m.addSeparator()
        views.fill_view_menu(m, _pane_of(area, widget))
        m.addSeparator()
        m.addAction(window.reg["view3d.frame_selected"])
        m.addAction(window.reg["view3d.frame_all"])
        return m

    ctx.menu_builder = menu_builder

    sel_acts = {}
    for key, aid, label, tip in (("select_tracks", "view3d.select_tracks", "Select 3D Tracks",
                                  "Clicks and Alt+drag boxes in 3D views select 3D points"),
                                 ("select_geo", "view3d.select_geo", "Select Geometry",
                                  "Clicks and Alt+drag boxes in 3D views select models")):
        a = window.reg.add(aid, label, lambda key=key: ctx.set(**{key: not getattr(ctx.settings, key)}), tip)
        a.setCheckable(True)
        a.setChecked(bool(getattr(ctx.settings, key)))
        sel_acts[key] = a

    def sync_sel():
        for key, a in sel_acts.items():
            a.setChecked(bool(getattr(ctx.settings, key)))

    ctx.changed.connect(sync_sel)

    reg = window.reg
    vm = window.view_menu
    vm.addSeparator()
    sub = vm.addMenu("Views")
    sub.addAction(reg.add("view3d.toggle", "Toggle 2D / 3D", views.toggle_2d3d,
                          "Switch the active view between the plate and 3D", default="2"))
    sub.addAction(reg.add("view3d.cycle_split", "Next split", area.cycle_layout,
                          "One view, two side by side, two stacked, four", default="3"))
    sub.addAction(reg.add("view3d.maximize", "Maximise view", area.toggle_maximize,
                          "Show only the active view, or go back to the split", default="4"))
    sub.addAction(reg.add("view3d.through_camera", "Through camera", views.through_camera,
                          "Look through the solved camera in the active view", default="5"))
    sub.addSeparator()
    sub.addAction(reg.add("view3d.frame_selected", "Frame selection (3D)", views.frame_selected, default="O"))
    sub.addAction(reg.add("view3d.frame_all", "Frame all (3D)", views.frame_all, default="Shift+O"))
    sub.addSeparator()
    dyn = sub.addMenu("Split and display")

    def fill_dyn():
        dyn.clear()
        views.fill_view_menu(dyn)

    dyn.aboutToShow.connect(fill_dyn)
    fill_dyn()

    area.layout_changed.connect(views.save_state)
    area.pane_changed.connect(views.save_state)
    window.playback.frame_changed.connect(views.refresh)
    window.active_camera_changed.connect(views.refresh)
    window.browser.selection_changed.connect(views.refresh)
    window.session.subscribe(lambda: ctx.changed.emit())
    try:
        area.restore(read_config().get("panes", {}))
    except Exception:
        log.exception("Could not restore the view split")
    return views

