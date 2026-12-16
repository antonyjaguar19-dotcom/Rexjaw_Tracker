"""View > Viewport, in the header of every view: what is drawn over the
plate and how it looks.

Everything is a View3DContext setting (saved with the other view settings)
or an existing action (undistorted plate, distortion grid).
"""
from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QMenu

from rexjaw.ui.view3d.context import get_context

_SHOW_2D = (("show_tracks", "2D tracks"), ("show_projected", "Projected points"),
            ("show_frustums", "Other camera cones"))
_SHOW_LINEUP = (("plate_grid", "Ground grid (world XZ plane, height 0)"),
                ("grid_far", "Distant grid lines (bunched up towards the horizon)"),
                ("horizon", "Horizon line (green) and distant lines"),
                ("sky_markers", "Sky crosses and ground dots"),
                ("plate_axes", "World axes (short X / Y / Z)"),
                ("ref_lines", "World X / Y / Z lines (red / green / blue, through the origin)"),
                ("frame_lines", "Frame lines"), ("lineup_hints", "Mouse hints"))
_TRACK_FLAGS = (("show_names", "Point names"), ("show_trails", "Trails"), ("show_all_boxes", "Pattern boxes on all points"))


def build_menu(window, menu: QMenu) -> None:
    """Fill a menu with the viewport's show / look options (rebuilt on every show)."""
    ctx = get_context(window)
    s = ctx.settings
    menu.clear()

    def section(title):
        # QMenu.addSection draws no text in the app's style: a disabled title row instead
        if menu.actions():
            menu.addSeparator()
        a = menu.addAction(title.upper())
        a.setEnabled(False)

    def check(m, label, on, fn, tip=""):
        a = m.addAction(label, fn)
        a.setCheckable(True)
        a.setChecked(bool(on))
        if tip:
            a.setToolTip(tip)
        return a

    def flip(key):
        return lambda: ctx.set(**{key: not getattr(ctx.settings, key)})

    section("Show")
    for key, label in _SHOW_2D:
        check(menu, label, getattr(s, key), flip(key))
    ctl = getattr(window, "track", None)
    if ctl is not None:
        def tflag(attr):
            def fn():
                setattr(ctl, attr, not getattr(ctl, attr))
                window.viewport.update()
            return fn
        for attr, label in _TRACK_FLAGS:
            check(menu, label, getattr(ctl, attr, False), tflag(attr))
    for aid in ("view.lens_undistort", "view.lens_grid"):
        a = window.reg.actions.get(aid)
        if a is not None:
            menu.addAction(a)
    lm = menu.addMenu("Lineup (F5)")
    for key, label in _SHOW_LINEUP:
        check(lm, label, getattr(s, key), flip(key))

    section("Geometry over the plate")
    # what a model shows is its own Show Lines / Show Polygons / Alpha (3DE); these are for the whole view
    names = {"off": "No 3D Models", "wireframe": "3D Models", "transparent": "3D Models, See-Through",
             "projected": "Plate Projected on 3D Models"}
    now = "wireframe" if s.overlay_mode == "shaded" else s.overlay_mode
    om = menu.addMenu(f"Show: {names.get(now, now)}")
    for mode, text in names.items():
        check(om, text, now == mode, lambda mode=mode: ctx.set(overlay_mode=mode))
    wm = menu.addMenu(f"Wire opacity: {int(round(s.wire_opacity * 100))} %")
    for v in (1.0, 0.75, 0.5, 0.25):
        check(wm, f"{int(v * 100)} %", abs(s.wire_opacity - v) < 1e-6, lambda v=v: ctx.set(wire_opacity=v))
    lw = menu.addMenu(f"Wire width: {s.wire_width:g} px")
    for v in (0.5, 1.0, 1.5, 2.0, 3.0):
        check(lw, f"{v:g} px", abs(s.wire_width - v) < 1e-6, lambda v=v: ctx.set(wire_width=v))

    section("Look")

    def pick(key, title):
        def fn():
            c = QColorDialog.getColor(QColor(getattr(ctx.settings, key)), window, title)
            if c.isValid():
                ctx.set(**{key: c.name()})
        return fn

    menu.addAction("Grid colour...", pick("grid_color", "Grid colour"))
    gm = menu.addMenu(f"Grid opacity: {int(round(s.grid_opacity * 100))} %")
    for v in (1.0, 0.82, 0.5, 0.25):
        check(gm, f"{int(v * 100)} %", abs(s.grid_opacity - v) < 1e-6, lambda v=v: ctx.set(grid_opacity=v))
    menu.addAction("Frame lines colour...", pick("frame_color", "Frame lines colour"))
    rm = menu.addMenu(f"Reference lines opacity: {int(round(s.ref_opacity * 100))} %")
    for v in (1.0, 0.75, 0.5, 0.25):
        check(rm, f"{int(v * 100)} %", abs(s.ref_opacity - v) < 1e-6, lambda v=v: ctx.set(ref_opacity=v))
    pm = menu.addMenu(f"3D point size: {s.point_size:g}")
    for v in (3.0, 4.0, 6.0, 8.0, 12.0):
        check(pm, f"{v:g}", abs(s.point_size - v) < 1e-6, lambda v=v: ctx.set(point_size=v))
    menu.addAction("Reset look", lambda: ctx.set(grid_color="#cd3c3c", grid_opacity=0.82, wire_opacity=1.0,
                                                 wire_width=1.0, frame_color="#ebebeb", ref_opacity=0.75))


def install(window):
    """The viewport's show / look options, under View > Viewport (the View menu
    is in the header of every view, as in 3DE)."""
    vp = getattr(window, "viewport", None)
    if vp is None:
        return None
    menu = QMenu(window)
    menu.aboutToShow.connect(lambda: build_menu(window, menu))
    vm = getattr(window, "view_menu", None)
    if vm is not None:
        sub = vm.addMenu("Viewport")
        sub.aboutToShow.connect(lambda: build_menu(window, sub))
    ctx = get_context(window)
    ctx.changed.connect(vp.update)
    return {"menu": menu}
