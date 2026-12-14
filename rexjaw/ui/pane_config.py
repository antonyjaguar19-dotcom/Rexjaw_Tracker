"""Config menus for panels, view panes and the main menu bar (3DE parity).

Panels (Object Browser, Point Browser, Deviation Browser, Curve Editor,
Timeline Editor, Attribute Editor) get:
    Push Pane Up/Left, Push Pane Down/Right, ---, Move to Separate Window, ---,
    Add Horizontal Pane >, Add Vertical Pane >

View panes (Manual Tracking, 3D Orientation, ...) get the same without
Move to Separate Window. The main menu bar's Config menu has only the two
Add Pane submenus.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtWidgets import QDockWidget, QMenu


def _dock_slots(win, area) -> list[tuple[tuple[list[QDockWidget], QDockWidget | None], QRect]]:
    """Visible non-floating docks in `area`, grouped with their tabified siblings."""
    in_area = [d for d in win.docks if d.isVisible() and not d.isFloating() and win.dockWidgetArea(d) == area]
    in_set = set(in_area)
    seen: set[QDockWidget] = set()
    slots = []
    for d in in_area:
        if d in seen:
            continue
        tabs = [d] + [t for t in win.tabifiedDockWidgets(d) if t in in_set and t is not d]
        for t in tabs:
            seen.add(t)
        active = next((t for t in tabs if t.x() >= 0 and t.y() >= 0), d)
        slots.append(([tabs, active], active.geometry()))
    return slots


def _bounds(slots) -> QRect:
    x0 = min(r.left() for _, r in slots)
    y0 = min(r.top() for _, r in slots)
    x1 = max(r.right() for _, r in slots)
    y1 = max(r.bottom() for _, r in slots)
    return QRect(x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1))


def _node_span(node, orient) -> int:
    if node[0] == "leaf":
        r = node[2]
        return max(24, r.height() if orient == Qt.Vertical else r.width())
    return sum(_node_span(c, orient) for c in node[2])


def _flatten(node):
    if node[0] == "leaf":
        return node
    orient = node[1]
    flat_children, flat_sizes = [], []
    for child, sz in zip(node[2], node[3]):
        c = _flatten(child)
        if c[0] == "split" and c[1] == orient:
            flat_children.extend(c[2])
            flat_sizes.extend(c[3])
        else:
            flat_children.append(c)
            flat_sizes.append(sz)
    return ("split", orient, flat_children, flat_sizes)


def _build_tree(slots, vertical_area: bool):
    if len(slots) == 1:
        return ("leaf", slots[0][0], slots[0][1])
    for y in sorted({r.bottom() for _, r in slots}):
        top = [s for s in slots if s[1].bottom() <= y]
        bot = [s for s in slots if s[1].top() > y]
        if top and bot and len(top) + len(bot) == len(slots):
            t_node, b_node = _build_tree(top, vertical_area), _build_tree(bot, vertical_area)
            return _flatten(("split", Qt.Vertical, [t_node, b_node],
                             [max(24, _bounds(top).height()), max(24, _bounds(bot).height())]))
    for x in sorted({r.right() for _, r in slots}):
        left = [s for s in slots if s[1].right() <= x]
        right = [s for s in slots if s[1].left() > x]
        if left and right and len(left) + len(right) == len(slots):
            l_node, r_node = _build_tree(left, vertical_area), _build_tree(right, vertical_area)
            return _flatten(("split", Qt.Horizontal, [l_node, r_node],
                             [max(24, _bounds(left).width()), max(24, _bounds(right).width())]))
    orient = Qt.Vertical if vertical_area else Qt.Horizontal
    ordered = sorted(slots, key=lambda s: (s[1].top(), s[1].left()) if vertical_area else (s[1].left(), s[1].top()))
    children = [("leaf", s[0], s[1]) for s in ordered]
    sizes = [max(24, s[1].height() if vertical_area else s[1].width()) for s in ordered]
    return ("split", orient, children, sizes)


def _find_path(node, target_dock: QDockWidget) -> list | None:
    if node[0] == "leaf":
        return [node] if target_dock in node[1][0] else None
    for c in node[2]:
        p = _find_path(c, target_dock)
        if p is not None:
            return [node] + p
    return None


def _edge_leaf(node, from_end: bool):
    if node[0] == "leaf":
        return node
    return _edge_leaf(node[2][-1 if from_end else 0], from_end)


def _swap_in_tree(tree, dock: QDockWidget, step: int) -> bool:
    path = _find_path(tree, dock)
    if path is None or len(path) < 2:
        return False
    my_leaf = path[-1]
    step = 1 if step > 0 else -1
    for depth in range(len(path) - 2, -1, -1):
        parent = path[depth]
        child = path[depth + 1]
        children = parent[2]
        idx = children.index(child)
        nxt = idx + step
        if 0 <= nxt < len(children):
            other_leaf = _edge_leaf(children[nxt], from_end=step < 0)
            my_leaf[1][:], other_leaf[1][:] = list(other_leaf[1]), list(my_leaf[1])
            if child[0] == "leaf" and children[nxt][0] == "leaf":
                sizes = parent[3]
                sizes[idx], sizes[nxt] = sizes[nxt], sizes[idx]
            return True
    return False


def _replay_tree(win, area, tree) -> None:
    def first_leaf(n):
        return n if n[0] == "leaf" else first_leaf(n[2][0])

    def collect(n, out):
        if n[0] == "leaf":
            out.append(n[1])
        else:
            for c in n[2]:
                collect(c, out)

    leaves: list = []
    collect(tree, leaves)
    for tabs, _active in leaves:
        for d in tabs:
            win.removeDockWidget(d)

    resizes = []

    def expand(n, placed: bool = False):
        if n[0] == "leaf":
            if not placed:
                win.addDockWidget(area, n[1][0][0])
            return
        _tag, orient, children, sizes = n
        reps = [first_leaf(c)[1][0][0] for c in children]
        if not placed:
            win.addDockWidget(area, reps[0], orient)
        for prev, nxt in zip(reps, reps[1:]):
            win.splitDockWidget(prev, nxt, orient)
        resizes.append((reps, sizes, orient))
        for c in children:
            expand(c, placed=True)

    expand(tree)
    for tabs, active in leaves:
        for d in tabs:
            d.show()
        for t in tabs[1:]:
            win.tabifyDockWidget(tabs[0], t)
            t.show()
        (active or tabs[0]).raise_()
    for reps, sizes, orient in resizes:
        win.resizeDocks(reps, sizes, orient)
    QTimer.singleShot(0, win, win._unclip_dock_tabs)


def push_dock(win, dock: QDockWidget, step: int) -> bool:
    """Swap `dock` with its neighbour pane in the same dock area (step < 0: Up/Left, step > 0: Down/Right)."""
    if dock is None or dock.isFloating() or not dock.isVisible():
        return False
    area = win.dockWidgetArea(dock)
    slots = _dock_slots(win, area)
    if len(slots) < 2:
        return False
    vertical_area = area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea)
    tree = _build_tree(slots, vertical_area)
    if not _swap_in_tree(tree, dock, step):
        return False
    _replay_tree(win, area, tree)
    return True


def move_dock_to_separate_window(win, dock: QDockWidget) -> None:
    """Float `dock` out into its own window."""
    if dock is None:
        return
    dock.setFloating(True)
    dock.show()
    dock.raise_()
    dock.activateWindow()
    QTimer.singleShot(0, win, win._unclip_dock_tabs)


def push_target(win, target, step: int) -> bool:
    if isinstance(target, QDockWidget):
        return push_dock(win, target, step)
    va = getattr(win, "view_area", None)
    if va is None:
        return False
    pane = target if target is not None else va.active_pane()
    return va.push_pane(pane, step)


ADD_PANE_ITEMS = (
    ("Object Browser...", "dock:dock.browser", False),
    ("Deviation Browser...", "dock:dock.deviation_browser", False),
    None,
    ("Timeline Editor...", "dock:dock.timeline", False),
    ("Curve Editor...", "dock:dock.graph_editor", False),
    None,
    ("Attribute Editor...", "dock:dock.attributes", False),
    ("Parameter Adjustment...", "act:adjust.open", False),
    ("Image Controls...", "dock:dock.image_controls", False),
    ("Python Console...", "dock:dock.script_editor", False),
    None,
    ("Align Point To Reference Pattern...", "act:mt.align_ref", True),
    ("Define Point Defaults...", "act:mt.point_defaults", True),
    ("Display Camera Differences...", None, True),
    ("Display Distortion Values...", "act:mt.distortion_values", True),
    ("Display Marker Size...", "act:mt.marker_size", True),
    ("Distortion 2D Lookup Table Tool...", "act:dg.lookup", True),
    ("Distortion Animation Tool...", "act:dg.animate", True),
    ("Image Controls Animation Tool...", "act:mt.anim_img_ctrls", True),
    ("Image Warp", "act:dg.image_warp", True),
    ("LSF Sequence Tool...", "act:solve.lsf_sequence", True),
    ("Nudge Tool Settings...", "act:mt.nudge_settings", True),
    ("Object PGroup Z Distance Tool...", "act:lu.objectpg_z", True),
    ("Push Points Tool...", "act:mt.push_points", True),
    ("Python Command Help...", "act:python.command_help", True),
    ("Rotomation Editor...", "act:lu.rotomation", True),
    ("Transform 3D Camera/Object Move to Poses...", "act:lu.trans_poses", True),
    ("Transform Mask Settings...", "act:at.transform", True),
)


def _open_add_pane_target(win, spec: str, horizontal: bool, target=None) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    kind, name = spec.split(":", 1)
    if kind == "act":
        act = win.reg.actions.get(name)
        if act is not None:
            act.trigger()
        return

    dock = next((d for d in getattr(win, "docks", ()) if d.objectName() == name), None)
    if dock is None:
        return
    dock.setFloating(False)
    if isinstance(target, QDockWidget) and dock is not target and not target.isFloating():
        win.splitDockWidget(target, dock, Qt.Horizontal if horizontal else Qt.Vertical)
    elif win.dockWidgetArea(dock) == Qt.NoDockWidgetArea:
        win.addDockWidget(Qt.LeftDockWidgetArea if horizontal else Qt.BottomDockWidgetArea, dock)
    dock.show()
    dock.raise_()


def fill_add_pane_menu(win, menu: QMenu, horizontal: bool, target=None) -> None:
    """Populate Add Horizontal/Vertical Pane submenu matching 3DE's Config pane list."""
    from rexjaw.ui.menu_look import orange

    menu.clear()
    for item in ADD_PANE_ITEMS:
        if item is None:
            menu.addSeparator()
            continue
        label, spec, is_orange = item
        if spec is None:
            act = menu.addAction(label)
            act.setEnabled(False)
            act.setToolTip("Not in RexJaw yet")
        else:
            act = menu.addAction(
                label,
                lambda _=False, s=spec, h=horizontal, t=target: _open_add_pane_target(win, s, h, t),
            )
        if is_orange:
            orange(act)


def build_config_menu(win, target=None, separate: bool = True, include_push: bool = True, parent=None) -> QMenu:
    """Build a Config menu matching 3DE's layout for a panel, view pane or main menu bar."""
    m = QMenu("Config", parent or win)
    if include_push:
        m.addAction("Push Pane Up/Left", lambda t=target: push_target(win, t, -1))
        m.addAction("Push Pane Down/Right", lambda t=target: push_target(win, t, 1))
        if separate:
            m.addSeparator()
            m.addAction("Move to Separate Window", lambda t=target: move_dock_to_separate_window(win, t))
        m.addSeparator()
    for title, horizontal in (("Add Horizontal Pane", True), ("Add Vertical Pane", False)):
        sub = m.addMenu(title)
        fill_add_pane_menu(win, sub, horizontal, target)
    return m
