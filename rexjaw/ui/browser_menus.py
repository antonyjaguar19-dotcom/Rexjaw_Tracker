"""Object Browser and Point Browser context menus matching 3DEqualizer (RC-1..RC-4)."""
from __future__ import annotations

from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QInputDialog, QMenu

from rexjaw.core.commands import AddNode, Command, Macro, RemoveNode, SetLocked
from rexjaw.core.scene import Camera, Lens, Point, PointGroup
from rexjaw.core.track import data as D
from rexjaw.ui.menu_look import orange


class _SetGroupKind(Command):
    def __init__(self, group_id: str, kind: str):
        self.group_id = group_id
        self.kind = kind
        self.old = ""
        self.label = "Point group type"

    def do(self, project) -> None:
        g = project.find(self.group_id)
        self.old = g.kind
        g.kind = self.kind

    def undo(self, project) -> None:
        project.find(self.group_id).kind = self.old

PROXY_OPTIONS = (
    ("Main", "off"),
    ("Proxy 1:2", "1:2"),
    ("Proxy 1:4", "1:4"),
    ("Proxy 1:8", "1:8"),
)

POINT_COLORS = (
    ("Red", "#ff3333", "red"),
    ("Green", "#33ff33", "green"),
    ("Blue", "#3399ff", "blue"),
    ("Yellow", "#ffcc33", "yellow"),
    ("Black", "#000000", "black"),
    ("White", "#ffffff", "white"),
    ("Gray", "#888888", "gray"),
    ("Purple", "#cc33ff", "purple"),
    ("Cyan", "#33ffff", "cyan"),
    ("Light Red", "#ff8080", "light_red"),
    ("Light Green", "#80ff80", "light_green"),
    ("Light Blue", "#80bfff", "light_blue"),
)


def _act(menu: QMenu, label: str, fn=None, *, is_orange: bool = False,
         checkable: bool = False, checked: bool = False, tip: str = "") -> QAction:
    a = menu.addAction(label.replace("&", "&&"))   # "&" is a shortcut marker in Qt
    a.setCheckable(checkable)
    if checkable:
        a.setChecked(checked)
    if tip:
        a.setToolTip(tip)
    if fn is None:
        a.setEnabled(False)
    else:
        a.triggered.connect(lambda _=False, f=fn: f())
    if is_orange:
        orange(a)
    return a


def _trigger_reg(win, aid: str):
    def _go():
        act = win.reg.actions.get(aid)
        if act is not None:
            act.trigger()
    return _go


def _reg_act(win, menu: QMenu, label: str, aid: str, *, is_orange: bool = False,
             fallback_tip: str = "Not available") -> QAction:
    if aid in win.reg.actions:
        src = win.reg.actions[aid]
        a = _act(menu, label, _trigger_reg(win, aid))
        key = src.shortcut().toString(QKeySequence.NativeText)
        if key:
            a.setText(f"{a.text()}\t{key}")
        if is_orange:
            orange(a)
        return a
    return _act(menu, label, None, is_orange=is_orange, tip=fallback_tip)


def _selected_of_kind(win, kind: str, fallback) -> list:
    sel = set(win.browser.selected_ids())
    proj = win.session.project
    nodes = [n for n in proj.iter_nodes() if n.KIND == kind and n.id in sel]
    return nodes if nodes else [fallback]


def _camera_menu(win, cam: Camera, parent=None) -> QMenu:
    """Right-click menu for a Camera in Object Browser (RC-1)."""
    menu = QMenu(parent or win)
    cams = _selected_of_kind(win, "camera", cam)

    _act(menu, "Set Current Camera", lambda c=cam: win.set_active_camera(c.id))
    menu.addSeparator()

    add = menu.addMenu("Add New")
    _reg_act(win, add, "Sequence Camera...", "create.camera")
    _reg_act(win, add, "Reference Camera...", "create.reference")
    _reg_act(win, add, "Autotracking Spline Mask...", "at.add_spline_mask")

    _reg_act(win, menu, "Delete...", "edit.delete")
    menu.addSeparator()

    mod = menu.addMenu("Modify")
    all_en = all(bool(c.enabled) for c in cams)
    _act(
        mod, "Enabled",
        lambda on=not all_en, cs=cams: win.session.set_attrs(
            [(c.id, "enabled", on) for c in cs],
            "Enable camera" if on else "Disable camera",
        ),
        checkable=True, checked=all_en,
    )

    pm = mod.addMenu("Proxy Footage")
    pg = QActionGroup(pm)
    pg.setExclusive(True)
    for label, val in PROXY_OPTIONS:
        pa = _act(
            pm, label,
            lambda v=val, cs=cams: win.session.set_attrs(
                [(c.id, "proxy", v) for c in cs], "Proxy footage",
            ),
            checkable=True, checked=all(c.proxy == val for c in cams),
        )
        pg.addAction(pa)

    lm = mod.addMenu("Lens")
    lg = QActionGroup(lm)
    lg.setExclusive(True)
    lenses = list(win.session.project.lenses)
    if not lenses:
        _act(lm, "(no lenses)", None)
    else:
        for lens in lenses:
            la = _act(
                lm, lens.name,
                lambda lid=lens.id, cs=cams: win.session.set_attrs(
                    [(c.id, "lens_id", lid) for c in cs], "Camera lens",
                ),
                checkable=True, checked=all(c.lens_id == lens.id for c in cams),
            )
            lg.addAction(la)

    menu.addSeparator()
    _reg_act(win, menu, "Duplicate Camera...", "ob.dup_camera", is_orange=True)
    lens_ids = [c.lens_id for c in cams if c.lens_id]
    _act(
        menu, "Select Lens",
        (lambda cs=cams: win.browser.select([c.lens_id for c in cs if c.lens_id])) if lens_ids else None,
        is_orange=True,
    )
    menu.addSeparator()
    _act(menu, "Close", menu.close)
    return menu


def _add_point_set_dialog(win, pts: list[Point]) -> None:
    name, ok = QInputDialog.getText(win, "New Point Set", "Name:")
    name = name.strip()
    if ok and name:
        win.session.run(D.set_point_set_cmd(name, [p.id for p in pts]))


def _filter_points_dialog(win, pts: list[Point]) -> None:
    import fnmatch

    pat, ok = QInputDialog.getText(win, "Filter Points", "Name pattern (wildcards * ?):")
    if not ok:
        return
    pat = pat.strip().lower()
    if not pat:
        win.browser.select([p.id for p in pts])
        return
    glob = pat if any(c in pat for c in "*?[") else f"*{pat}*"
    win.browser.select([p.id for p in pts if fnmatch.fnmatch(p.name.lower(), glob)])


def _fill_select_points(win, menu: QMenu, scope_pts: list[Point]) -> None:
    sub = menu.addMenu("Select")
    _act(sub, "All Points", lambda pts=scope_pts: win.browser.select([p.id for p in pts]))
    _act(sub, "No Points", lambda: win.browser.select([]))

    def _invert():
        cur = set(win.browser.selected_ids())
        win.browser.select([p.id for p in scope_pts if p.id not in cur])

    _act(sub, "Invert Points", _invert)
    _act(sub, "Filter Points...", lambda pts=scope_pts: _filter_points_dialog(win, pts))


def _group_menu(win, grp: PointGroup, parent=None) -> QMenu:
    """Right-click menu for a PointGroup in Object Browser (RC-2)."""
    menu = QMenu(parent or win)
    grps = _selected_of_kind(win, "group", grp)
    scope_pts = [p for g in grps for p in g.points]

    _act(menu, "Set Current Point Group", lambda g=grp: win.set_active_group(g.id))
    menu.addSeparator()

    add = menu.addMenu("Add New")
    _reg_act(win, add, "Point Group...", "create.group_object")
    add.addSeparator()
    _act(add, "Point Set...", lambda pts=scope_pts: _add_point_set_dialog(win, pts))
    _reg_act(win, add, "Point...", "create.point")
    add.addSeparator()
    _reg_act(win, add, "Import Obj File...", "view3d.import_geometry")
    for k, label in (("cube", "Cube"), ("cone", "Cone"), ("cylinder", "Cylinder"), ("sphere", "Sphere")):
        _reg_act(win, add, label, f"view3d.add_{k}")
    add.addSeparator()
    _reg_act(win, add, "Import Raw LIDAR Scan...", "view3d.import_geometry", is_orange=True)
    _reg_act(win, add, "Plane", "view3d.add_plane", is_orange=True)

    _reg_act(win, menu, "Delete...", "edit.delete")
    menu.addSeparator()

    _fill_select_points(win, menu, scope_pts)

    mod = menu.addMenu("Modify")
    all_en = all(bool(g.enabled) for g in grps)
    _act(
        mod, "Enabled",
        lambda on=not all_en, gs=grps: win.session.set_attrs(
            [(g.id, "enabled", on) for g in gs],
            "Enable point group" if on else "Disable point group",
        ),
        checkable=True, checked=all_en,
    )
    tm = mod.addMenu("Point Group Type")
    tg = QActionGroup(tm)
    tg.setExclusive(True)
    for k, label in (("camera", "Camera"), ("object", "Object"), ("mocap", "Mocap")):
        ta = _act(
            tm, label,
            lambda kind=k, gs=grps: win.session.run(
                Macro("Point group type", [_SetGroupKind(g.id, kind) for g in gs])
            ),
            checkable=True, checked=all(g.kind == k for g in grps),
        )
        tg.addAction(ta)

    menu.addSeparator()
    _reg_act(win, menu, "Duplicate Point Group...", "ob.dup_group", is_orange=True)
    _reg_act(win, menu, "Export 2D Tracks...", "pipeline.export.tracks3de", is_orange=True)
    _reg_act(win, menu, "Import 2D Tracks...", "pipeline.import_tracks3de", is_orange=True)
    menu.addSeparator()
    _act(menu, "Close", menu.close)
    return menu


def _lens_menu(win, lens: Lens | None, parent=None) -> QMenu:
    """Right-click menu for a Lens in Object Browser (RC-3)."""
    menu = QMenu(parent or win)
    add = menu.addMenu("Add New")
    _reg_act(win, add, "Lens...", "create.lens")
    _reg_act(win, menu, "Delete...", "edit.delete")
    menu.addSeparator()
    _reg_act(win, menu, "Duplicate Lens", "ob.dup_lens", is_orange=True)
    _reg_act(win, menu, "Export Lens...", "lens.file_export", is_orange=True)
    _reg_act(win, menu, "Import Lens...", "lens.file_import", is_orange=True)
    menu.addSeparator()
    _act(menu, "Close", menu.close)
    return menu


def _group_points_dialog(win, pts: list[Point]) -> None:
    proj = win.session.project
    names = [g.name for g in proj.groups]
    choice, ok = QInputDialog.getItem(win, "Group Points", "Point Group:", names, 0, True)
    choice = choice.strip() if ok else ""
    if not ok or not choice:
        return
    grp = next((g for g in proj.groups if g.name == choice), None)
    cmds: list[Command] = []
    if grp is None:
        cam_id = win.camera_id or (proj.cameras[0].id if proj.cameras else "")
        grp = PointGroup(name=choice, kind="object", camera_id=cam_id)
        cmds.append(AddNode(grp, proj.id))
    gid = grp.id
    for p in pts:
        cur = proj.group_of(p.id)
        if cur is None or cur.id != gid:
            cmds += [RemoveNode(p.id), AddNode(p, gid)]
    if cmds:
        win.session.run(Macro("Group points", cmds))


def point_menu(win, pt: Point | None, parent=None, *, points_panel=None) -> QMenu:
    """Right-click menu for Points in Point Browser and Object Browser (RC-4)."""
    menu = QMenu(parent or win)
    proj = win.session.project
    pts = _selected_of_kind(win, "point", pt) if pt is not None else [
        n for n in proj.iter_nodes() if n.KIND == "point" and n.id in set(win.browser.selected_ids())
    ]
    if points_panel is not None:
        id_set = set(points_panel.visible_point_ids())
        scope_pts = [p for p in proj.points() if p.id in id_set]
    elif pts:
        grp = proj.group_of(pts[0].id)
        scope_pts = list(grp.points) if grp is not None else list(proj.points())
    else:
        scope_pts = list(proj.points())

    add = menu.addMenu("Add New")
    _act(add, "Point Set...", lambda ps=pts: _add_point_set_dialog(win, ps))
    _reg_act(win, add, "Point...", "create.point")
    _reg_act(win, menu, "Delete...", "edit.delete")
    menu.addSeparator()

    _fill_select_points(win, menu, scope_pts)

    sort_m = menu.addMenu("Sort")
    pp_target = points_panel or getattr(getattr(win, "track", None), "points_panel", None)
    _act(
        sort_m, "By Name",
        (lambda t=pp_target: t.set_sort_by_name(True)) if pp_target is not None else None,
        checkable=pp_target is not None,
        checked=bool(getattr(pp_target, "sort_by_name", False)),
    )

    mod = menu.addMenu("Modify")
    cm = mod.addMenu("Color")
    cg = QActionGroup(cm)
    cg.setExclusive(True)
    for label, hx, _k in POINT_COLORS:
        ca = _act(
            cm, label,
            (lambda c=hx, ps=pts: win.session.set_attrs([(p.id, "color", c) for p in ps], "Point color"))
            if pts else None,
            checkable=True,
            checked=bool(pts) and all(p.color.lower() == hx.lower() for p in pts),
        )
        cg.addAction(ca)

    c3 = mod.addMenu("3D Point Color")
    c3g = QActionGroup(c3)
    c3g.setExclusive(True)
    for label, _hx, key in POINT_COLORS:
        a3 = _act(
            c3, label,
            (lambda k=key, ps=pts: win.session.set_attrs([(p.id, "color3d", k) for p in ps], "3D point color"))
            if pts else None,
            checkable=True,
            checked=bool(pts) and all(p.color3d == key for p in pts),
        )
        c3g.addAction(a3)
    c3.addSeparator()
    a_same = _act(
        c3, "Same as 2D Color",
        (lambda ps=pts: win.session.set_attrs([(p.id, "color3d", "same") for p in ps], "3D point color"))
        if pts else None,
        checkable=True,
        checked=bool(pts) and all(p.color3d == "same" for p in pts),
    )
    c3g.addAction(a_same)

    all_hidden = bool(pts) and all(D.is_hidden(proj, p.id) for p in pts)
    _act(
        mod, "Hide From Display Area",
        (lambda on=not all_hidden, ps=pts: win.session.batch(
            "Hide points" if on else "Show points",
            D.set_point_settings_cmds(proj, [p.id for p in ps], hidden=on),
        )) if pts else None,
        checkable=True, checked=all_hidden,
    )

    all_locked = bool(pts) and all(D.is_locked(p) for p in pts)
    _act(
        mod, "Lock 2D Tracking Curve",
        (lambda on=not all_locked, ps=pts: win.session.batch(
            "Lock 2D tracking curve" if on else "Unlock 2D tracking curve",
            [SetLocked(p.id, [D.LOCK_CHANNEL], on) for p in ps],
        )) if pts else None,
        checkable=True, checked=all_locked,
    )

    mod.addSeparator()
    tm = mod.addMenu("Trackingmode")
    tg = QActionGroup(tm)
    tg.setExclusive(True)
    for val, label in (("pattern", "Pattern"), ("marker", "Marker"), ("corner", "Corner")):
        ta = _act(
            tm, label,
            (lambda v=val, ps=pts: win.session.batch(
                "Tracking mode", D.set_point_settings_cmds(proj, [p.id for p in ps], mode=v)
            )) if pts else None,
            checkable=True,
            checked=bool(pts) and all(D.settings_for(proj, p.id).mode == val for p in pts),
        )
        tg.addAction(ta)

    dm = mod.addMenu("Direction")
    dg = QActionGroup(dm)
    dg.setExclusive(True)
    for val, label in (("forward", "Forward Only"), ("backward", "Backward Only"), ("both", "Forward & Backward")):
        da = _act(
            dm, label,
            (lambda v=val, ps=pts: win.session.batch(
                "Tracking direction", D.set_point_settings_cmds(proj, [p.id for p in ps], direction=v)
            )) if pts else None,
            checkable=True,
            checked=bool(pts) and all(D.settings_for(proj, p.id).direction == val for p in pts),
        )
        dg.addAction(da)

    mod.addSeparator()
    calc_m = mod.addMenu("Calculation")
    calc_g = QActionGroup(calc_m)
    calc_g.setExclusive(True)
    ca_active = _act(
        calc_m, "Active",
        (lambda ps=pts: win.session.set_attrs(
            [(p.id, "passive", False) for p in ps] + [(p.id, "triangulation", "default") for p in ps],
            "Point calculation",
        )) if pts else None,
        checkable=True,
        checked=bool(pts) and all((not p.passive) and p.triangulation == "default" for p in pts),
    )
    ca_full = _act(
        calc_m, "Force Full Point Calculation",
        (lambda ps=pts: win.session.set_attrs(
            [(p.id, "passive", False) for p in ps] + [(p.id, "triangulation", "loose") for p in ps],
            "Point calculation",
        )) if pts else None,
        checkable=True,
        checked=bool(pts) and all((not p.passive) and p.triangulation == "loose" for p in pts),
    )
    ca_passive = _act(
        calc_m, "Passive",
        (lambda ps=pts: win.session.set_attrs([(p.id, "passive", True) for p in ps], "Point calculation"))
        if pts else None,
        checkable=True,
        checked=bool(pts) and all(p.passive for p in pts),
    )
    for ca in (ca_active, ca_full, ca_passive):
        calc_g.addAction(ca)

    sm = mod.addMenu("Survey")
    sg = QActionGroup(sm)
    sg.setExclusive(True)
    for val, label in (
        ("free", "Survey Free"),
        ("approximate", "Approximately Surveyed"),
        ("exact", "Exactly Surveyed"),
        ("lineup", "Lineup Only"),
    ):
        sa = _act(
            sm, label,
            (lambda v=val, ps=pts: win.session.set_attrs([(p.id, "survey", v) for p in ps], "Point survey"))
            if pts else None,
            checkable=True,
            checked=bool(pts) and all(p.survey == val for p in pts),
        )
        sg.addAction(sa)

    all_inf = bool(pts) and all(bool(p.infinite) for p in pts)
    _act(
        mod, "Infinitely Distant",
        (lambda on=not all_inf, ps=pts: win.session.set_attrs(
            [(p.id, "infinite", on) for p in ps], "Infinitely distant"
        )) if pts else None,
        checkable=True, checked=all_inf,
    )

    menu.addSeparator()
    _reg_act(win, menu, "Duplicate Point...", "ob.dup_point", is_orange=True)
    _reg_act(win, menu, "Export 2D Tracks...", "pipeline.export.tracks3de", is_orange=True)
    _act(menu, "Group Points...", (lambda ps=pts: _group_points_dialog(win, ps)) if pts else None, is_orange=True)
    _reg_act(win, menu, "Import 2D Tracks...", "pipeline.import_tracks3de", is_orange=True)
    menu.addSeparator()
    _act(menu, "Close", menu.close)
    if points_panel is not None:
        menu.addSeparator()
        points_panel._fill_columns(menu.addMenu("Columns"))
    return menu


def _close(menu: QMenu) -> QMenu:
    menu.addSeparator()
    _act(menu, "Close", menu.close)
    return menu


def _add_model_menu(win, menu: QMenu) -> None:
    add = menu.addMenu("Add New")
    _reg_act(win, add, "Import Obj File...", "view3d.import_geometry")
    for k, label in (("cube", "Cube"), ("cone", "Cone"), ("cylinder", "Cylinder"), ("sphere", "Sphere")):
        _reg_act(win, add, label, f"view3d.add_{k}")
    add.addSeparator()
    _reg_act(win, add, "Import Raw LIDAR Scan...", "view3d.import_geometry", is_orange=True)
    _reg_act(win, add, "Plane", "view3d.add_plane", is_orange=True)


def _model_menu(win, mesh, parent=None, *, header: bool = False) -> QMenu:
    """3D Models row or a 3D model: Add New, Delete...; a model also Reload 3D Models..."""
    menu = QMenu(parent or win)
    _add_model_menu(win, menu)
    _reg_act(win, menu, "Delete...", "edit.delete")
    if not header:
        menu.addSeparator()
        _reg_act(win, menu, "Reload 3D Models...", "or.reload_models", is_orange=True)
    return _close(menu)


def _geo_menu(win, parent=None) -> QMenu:
    """Geo Objects row or a geo object."""
    menu = QMenu(parent or win)
    _reg_act(win, menu, "Delete...", "or.geo_delete")
    menu.addSeparator()
    _reg_act(win, menu, "Geo Line Attributes...", "or.geo_attrs", is_orange=True)
    return _close(menu)


def _constraint_menu(win, parent=None) -> QMenu:
    """Constraints row or a constraint."""
    menu = QMenu(parent or win)
    _reg_act(win, menu, "Delete...", "or.constr_delete")
    menu.addSeparator()
    _reg_act(win, menu, "Constraint Attributes...", "or.constr_attrs", is_orange=True)
    _reg_act(win, menu, "Select Linked Points", "or.select_linked", is_orange=True)
    return _close(menu)


def _points_header_menu(win, grp: PointGroup | None, parent=None) -> QMenu:
    """A point group's Points row."""
    menu = QMenu(parent or win)
    pts = list(grp.points) if grp is not None else list(win.session.project.points())
    add = menu.addMenu("Add New")
    _act(add, "Point Set...", lambda ps=pts: _add_point_set_dialog(win, ps))
    _reg_act(win, add, "Point...", "create.point")
    _reg_act(win, menu, "Delete...", "edit.delete")
    menu.addSeparator()
    _fill_select_points(win, menu, pts)
    sort_m = menu.addMenu("Sort")
    target = getattr(getattr(win, "track", None), "points_panel", None)
    _act(sort_m, "By Name", (lambda t=target: t.set_sort_by_name(True)) if target is not None else None,
         checkable=target is not None, checked=bool(getattr(target, "sort_by_name", False)))
    menu.addSeparator()
    _reg_act(win, menu, "Export 2D Tracks...", "pipeline.export.tracks3de", is_orange=True)
    _reg_act(win, menu, "Import 2D Tracks...", "pipeline.import_tracks3de", is_orange=True)
    return _close(menu)


def header_menu(win, kind: str, group_id: str = "", parent=None) -> QMenu | None:
    """Right-click on an Object Browser header row, as 3DE: Scene, Cameras, Point Groups,
    Lenses, and a point group's Points, 3D Models, Geo Objects and Constraints."""
    proj = win.session.project
    if kind == "scene":
        menu = QMenu(parent or win)
        add = menu.addMenu("Add New")
        _reg_act(win, add, "Sequence Camera...", "create.camera")
        _reg_act(win, add, "Reference Camera...", "create.reference")
        _reg_act(win, add, "Point Group...", "create.group_object")
        _reg_act(win, add, "Lens...", "create.lens")
        _reg_act(win, menu, "Delete...", "edit.delete")
        return _close(menu)
    if kind == "camera":
        menu = QMenu(parent or win)
        add = menu.addMenu("Add New")
        _reg_act(win, add, "Sequence Camera...", "create.camera")
        _reg_act(win, add, "Reference Camera...", "create.reference")
        _reg_act(win, menu, "Delete...", "edit.delete")
        return _close(menu)
    if kind == "group":
        menu = QMenu(parent or win)
        add = menu.addMenu("Add New")
        _reg_act(win, add, "Point Group...", "create.group_object")
        _reg_act(win, menu, "Delete...", "edit.delete")
        return _close(menu)
    if kind == "lens":
        return _lens_menu(win, None, parent)
    if kind == "points":
        g = proj.try_find(group_id) if group_id else None
        return _points_header_menu(win, g if isinstance(g, PointGroup) else None, parent)
    if kind == "models":
        return _model_menu(win, None, parent, header=True)
    if kind == "geo":
        return _geo_menu(win, parent)
    if kind == "constraints":
        return _constraint_menu(win, parent)
    return None


def object_context_menu(win, node, parent=None) -> QMenu | None:
    """Build node-specific Object Browser context menu, or None for default fallback."""
    if isinstance(node, tuple):                 # a header row: (kind, point group id)
        return header_menu(win, node[0], node[1] if len(node) > 1 else "", parent)
    if getattr(node, "KIND", "") == "project":
        return header_menu(win, "scene", "", parent)
    if getattr(node, "KIND", "") == "mesh":
        from rexjaw.core.geometry.geo import is_geo

        return _geo_menu(win, parent) if is_geo(node) else _model_menu(win, node, parent)
    if getattr(node, "KIND", "") == "constraint":
        return _constraint_menu(win, parent)
    if isinstance(node, Camera):
        return _camera_menu(win, node, parent)
    if isinstance(node, PointGroup):
        return _group_menu(win, node, parent)
    if isinstance(node, Lens):
        return _lens_menu(win, node, parent)
    if isinstance(node, Point):
        return point_menu(win, node, parent)
    return None
