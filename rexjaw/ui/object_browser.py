"""Object browser: the project tree of lenses, cameras, point groups and points.

Laid out as 3DEqualizer's: ``Scene`` with its Cameras, Point Groups (3D Models,
Constraints), ``Lenses`` beside it, every row one line ``"name":  details``;
the current camera and its point group are written in yellow."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLineEdit,
    QMenu,
    QStyledItemDelegate,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.scene import LINEUP_COLOR, Node, point_color
from rexjaw.ui import theme

ID_ROLE = Qt.UserRole + 1
HEADER_ROLE = Qt.UserRole + 2    # header rows: (kind, point group id or "")
_HEADERS = {"camera": "Cameras", "lens": "Lenses", "group": "Point Groups"}
# 3DE lists these under each point group
_GROUP_HEADERS = (("points", "Points"), ("models", "3D Models"), ("geo", "Geo Objects"),
                  ("constraints", "Constraints"))
_KIND_LABEL = {"camera": "camera", "object": "object", "mocap": "mocap"}


class _NameDelegate(QStyledItemDelegate):
    """Names as 3DE writes them, ``"seq#1":``; editing still edits the bare name."""

    def displayText(self, value, locale):  # noqa: N802
        text = str(value)
        return f'"{text}":' if text and not text.endswith(_SECTION_MARK) else text.rstrip(_SECTION_MARK)


_SECTION_MARK = "​"      # section rows (Scene, Cameras ...) are written bare


class ObjectBrowser(QWidget):
    # 3DE's View > Configure Point Infos that RexJaw has the data for, in its order
    POINT_INFOS = ("calc", "survey", "tracking", "weight", "lock", "infinite", "fov", "blend", "autotrack")

    selection_changed = Signal(list)  # list of node ids

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "browser")
        self.session = session
        self.tree = QTreeWidget()
        self.tree.setObjectName("objectTree")
        self.tree.setHeaderLabels(["Scene", "Status"])
        self.tree.setHeaderHidden(True)
        self.tree.setItemDelegateForColumn(0, _NameDelegate(self.tree))
        self.current_ids = lambda: set()    # current camera and point group (set by the main window)
        self.show_only = "all"    # 3DE's Object Browser menu: all, points, cameras, groups, lenses
        self.point_infos: tuple[str, ...] = ()    # View > Configure Point Infos (POINT_INFOS)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        # both columns as wide as their text: the details follow the name, as in 3DE
        hd = self.tree.header()
        hd.setStretchLastSection(False)
        from PySide6.QtWidgets import QHeaderView
        hd.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.setIndentation(14)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter points")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._apply_filter())
        self.tree.itemSelectionChanged.connect(self._emit_selection)
        self.tree.itemChanged.connect(self._renamed)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.viewport().installEventFilter(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        lay.addWidget(self.search)
        lay.addWidget(self.tree)
        from rexjaw.ui import theme

        self.search.setVisible(not theme.studio())     # 3DE has no filter here (the Point Browser has)
        self.context_actions: list = []  # set by the main window
        self.context_menu_builder = None
        self._building = False
        session.subscribe(self.rebuild)
        self.rebuild()

    # ------------------------------------------------------------------ build

    def rebuild(self) -> None:
        keep = set(self.selected_ids())
        expanded = self._expanded_ids()
        self._building = True
        self.tree.blockSignals(True)
        self.tree.clear()
        p = self.session.project
        root = self._item(None, p, "")
        root.setText(0, "Scene" + _SECTION_MARK)
        root.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        sections = {k: self._header(root if k != "lens" else None, v, (k, ""))
                    for k, v in _HEADERS.items()}
        current = self.current_ids()
        for lens in p.lenses:
            self._item(sections["lens"], lens, self._lens_state(p, lens))
        for cam in p.cameras:
            self._item(sections["camera"], cam, self._camera_state(p, cam))
        # 3DE: each point group holds its Points, 3D Models, Geo Objects and Constraints
        from rexjaw.core.geometry.geo import is_geo

        subs = {}
        for g in p.groups:
            gi = self._item(sections["group"], g, self._group_state(g))
            subs[g.id] = {k: self._header(gi, text, (k, g.id)) for k, text in _GROUP_HEADERS}
            for pt in g.points:
                it = self._item(subs[g.id]["points"], pt, self._point_state(pt))
                if getattr(pt, "survey_source", "") and pt.survey != "free":
                    it.setToolTip(1, pt.survey_source)
        for it in self._iter_items():
            if it.data(0, ID_ROLE) in current:
                for c in (0, 1):
                    it.setForeground(c, QBrush(QColor(theme.CURRENT)))
        home = self._home_group(p)
        if home is None and (p.meshes or p.constraints):
            # no point group yet (3DE always has one): the old scene-wide rows hold them
            loose = {k: self._header(root, text, (k, "")) for k, text in
                     (("models", "3D Models"), ("geo", "Geo Objects"), ("constraints", "Constraints"))}
            home = ""
            subs[""] = loose
        for m in p.meshes:
            gid = m.group_id if m.group_id in subs and m.group_id else home
            if is_geo(m):
                self._item(subs[gid]["geo"], m, self._geo_state(p, m))
            else:
                self._item(subs[gid]["models"], m, "hidden" if m.display == "hidden" else "")
        owners = {pt.id: g for g in p.groups for pt in g.points}   # a constraint may name a deleted point
        for c in p.constraints:
            g = next((owners[i] for i in c.point_ids if i in owners), None)
            gid = g.id if g is not None and g.id in subs else home
            if gid in subs:
                self._item(subs[gid]["constraints"], c, self._constraint_state(p, c))
        self.tree.expandToDepth(1)   # points are listed in the Point Browser
        it = self._iter_items()
        for item in it:
            nid = item.data(0, ID_ROLE) or item.data(0, HEADER_ROLE)
            if nid in expanded:
                item.setExpanded(True)
            if nid in keep:
                item.setSelected(True)
        self._apply_filter()
        self.tree.blockSignals(False)
        self._building = False
        if set(self.selected_ids()) != keep:
            self._emit_selection()

    # 3DE-style details: "[Main], 67 frames, lens -> ...", "Camera, 21 points", ...

    @staticmethod
    def _lens_state(p, lens) -> str:
        from rexjaw.core.lens import MODELS

        fb = None
        cams = [c for c in p.cameras if c.lens_id == lens.id]
        if cams:
            fb = cams[0].filmback
        model = MODELS.get(lens.model)
        # 3DE: 35.02 mm, 36.00 mm x 20.25 mm, "3DE4 Radial - Standard, Degree 4"
        parts = [f"{lens.focal_mm:.2f} mm"]
        if fb:
            parts.append(f"{fb[0]:.2f} mm x {fb[1]:.2f} mm")
        names = {"classic": "3DE Classic LD Model", "radial_standard_deg4": "3DE4 Radial - Standard, Degree 4",
                 "radial_fisheye_deg8": "3DE4 Radial - Fisheye, Degree 8",
                 "anamorphic_standard_deg4": "3DE4 Anamorphic - Standard, Degree 4",
                 "anamorphic_deg6": "3DE4 Anamorphic, Degree 6",
                 "anamorphic_rescaled_deg4": "3DE4 Anamorphic - Rescaled, Degree 4"}
        label = names.get(lens.model) or (model.label if model is not None and lens.model != "none"
                                          else "No Distortion")
        parts.append(f'"{label}"')
        return ", ".join(parts)

    @staticmethod
    def _camera_state(p, cam) -> str:
        # 3DE: [Main], 72 Frames, 1.00, Lens -> "default lens"
        n = max(0, int(cam.last_frame) - int(cam.first_frame) + 1)
        lens = p.try_find(cam.lens_id) if cam.lens_id else None
        parts = ["[Ref]" if cam.kind == "reference" else "[Main]", f"{n} Frames",
                 f"{float(getattr(cam, 'weight', 1.0)):.2f}"]
        parts.append(f'Lens -> "{lens.name}"' if lens is not None else "Lens -> <undefined>")
        return ", ".join(parts)

    @staticmethod
    def _group_state(g) -> str:
        pts = g.points
        survey = [q for q in pts if q.survey != "free"]
        proj = sum(1 for q in survey if getattr(q, "survey_source", "").startswith("projected"))
        calc = sum(1 for q in pts if q.solved)
        parts = [f"{_KIND_LABEL[g.kind]}, {len(pts)} points"]       # 3DE: Object, 151 points
        if survey:
            parts.append(f"{len(survey)} survey" + (f" ({proj} projected)" if proj else ""))
        del calc
        return ", ".join(parts)

    def set_point_info(self, key: str, on: bool) -> None:
        """3DE's Configure Point Infos: what the point lines show."""
        infos = set(self.point_infos)
        (infos.add if on else infos.discard)(key)
        self.point_infos = tuple(k for k in self.POINT_INFOS if k in infos)
        self.rebuild()

    def _point_infos(self, pt) -> str:
        """The chosen infos of a point, in 3DE's order."""
        from rexjaw.core.track import data as TD
        from rexjaw.core.track import weights as W

        p = self.session.project
        out = []
        for k in self.point_infos:
            if k == "calc":
                out.append("Passive" if pt.passive else "Active")
            elif k == "survey":
                out.append({"free": "Survey Free", "exact": "Exactly Surveyed", "approximate": "Approx. Surveyed",
                            "lineup": "Lineup Only Surveyed"}.get(pt.survey, pt.survey))
            elif k == "tracking":
                try:
                    out.append(TD.settings_for(p, pt.id).mode.capitalize())
                except Exception:          # settings of a half-built point
                    out.append("Pattern")
            elif k == "weight":
                out.append(f"Weight {pt.weight:.2f}")
            elif k == "lock":
                out.append("Locked" if TD.is_locked(pt) else "Unlocked")
            elif k == "infinite":
                out.append("Infinite" if getattr(pt, "infinite", False) else "Finite")
            elif k == "fov":
                out.append("Valid Outside FOV" if getattr(pt, "valid_mode", "") == "always" else "Inside FOV")
            elif k == "autotrack":
                from rexjaw.core.track.autotrack import is_auto

                out.append("Autotracked" if is_auto(p, pt.id) else "Manual")
            elif k == "blend":
                cams = list(pt.tracks) or [c.id for c in p.cameras[:1]]
                flags = []
                for cid in cams:
                    ws = W.settings(pt, cid)
                    if ws.timeline and "Timeline" not in flags:
                        flags.append("Timeline")
                    if ws.position and "Position" not in flags:
                        flags.append("Position")
                out.append("Blending " + ("/".join(flags) if flags else "Off"))
        return ", ".join(out)

    def _point_state(self, pt) -> str:
        """With point infos chosen (View > Configure Point Infos) those, else:
        Active / Passive, survey (and whether it was projected on a model), calc."""
        if self.point_infos:
            return self._point_infos(pt)
        parts = ["passive" if pt.passive else "active"]
        if pt.survey != "free":
            kind = {"exact": "exact", "lineup": "lineup only"}.get(pt.survey, "approx")
            src = getattr(pt, "survey_source", "")
            parts.append(f"survey {kind}" + (" (projected)" if src.startswith("projected") else
                                              " (from model)" if src.startswith("extracted") else ""))
        else:
            parts.append("free")
        if pt.solved:
            parts.append(f"CALC {pt.error_px:.2f} px")
        else:
            n = sum(int(t.valid.sum()) for t in pt.tracks.values())
            parts.append(f"{n} frames" if n else "not tracked")
        return ", ".join(parts)

    def set_show_only(self, what: str) -> None:
        """3DE's "Show All / ... Only" toggles: which objects the tree lists."""
        self.show_only = what
        if what == "points":
            cur = self.current_ids()
            for it in self._iter_items():
                node = self._node(it)
                if node is not None and node.KIND == "group" and node.id in cur:
                    it.setExpanded(True)
        self._apply_filter()

    def _node(self, item):
        nid = item.data(0, ID_ROLE)
        return self.session.project.try_find(nid) if nid else None

    def _shown(self, node) -> bool:
        k, what = node.KIND, self.show_only
        if what == "all":
            return True
        if what == "lenses":
            return k == "lens"
        if what == "cameras":
            return k in ("project", "camera")
        if what == "groups":
            return k in ("project", "group")
        if what == "points":
            cur = self.current_ids()
            if k == "group":
                return node.id in cur
            if k == "point":
                g = next((g for g in self.session.project.groups if node in g.points), None)
                return g is not None and g.id in cur
            return k == "project"
        return True

    def _apply_filter(self) -> None:
        """Hide points whose name does not contain the text, and the objects
        the Show toggle leaves out; a section header goes when it lists nothing."""
        text = self.search.text().strip().casefold()
        headers = []
        for item in self._iter_items():
            node = self._node(item)
            if node is None:
                headers.append(item)
                continue
            hide = not self._shown(node)
            if node.KIND == "point":
                hide = hide or (bool(text) and text not in node.name.casefold())
            item.setHidden(hide)
        for h in headers:
            kids = [h.child(i) for i in range(h.childCount())]
            h.setHidden(self.show_only != "all" and not any(not c.isHidden() for c in kids))

    def _header(self, parent: QTreeWidgetItem | None, text: str, key=None) -> QTreeWidgetItem:
        item = QTreeWidgetItem([text + _SECTION_MARK, ""])
        item.setFlags(Qt.ItemIsEnabled)
        if key is not None:
            item.setData(0, HEADER_ROLE, f"{key[0]}|{key[1]}")
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
        return item

    def _item(self, parent: QTreeWidgetItem | None, node: Node, type_text: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem([node.name, type_text])
        item.setToolTip(1, type_text)
        item.setData(0, ID_ROLE, node.id)
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if node.KIND != "project":
            flags |= Qt.ItemIsEditable
        item.setFlags(flags)
        if node.KIND == "point":
            item.setForeground(0, QBrush(QColor(point_color(node))))
            if getattr(node, "survey", "") == "lineup":
                item.setForeground(1, QBrush(QColor(LINEUP_COLOR)))
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
        return item

    def _iter_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    def _expanded_ids(self) -> set:
        out = set()
        for i in self._iter_items():
            if i.isExpanded():
                key = i.data(0, ID_ROLE) or i.data(0, HEADER_ROLE)
                if key:
                    out.add(key)
        return out

    def header_of(self, item) -> tuple | None:
        """(kind, point group id) of a header row (Cameras, Points, 3D Models ...), else None."""
        h = item.data(0, HEADER_ROLE) if item is not None else None
        return tuple(h.split("|", 1)) if h else None

    @staticmethod
    def _home_group(p):
        """The point group that holds models and constraints not tied to one: 3DE has
        no scene-wide ones. The first camera point group, else the first group."""
        g = next((g for g in p.groups if g.kind == "camera"), None) or (p.groups[0] if p.groups else None)
        return g.id if g is not None else None

    @staticmethod
    def _geo_state(p, m) -> str:
        from rexjaw.core.geometry.geo import geo_points

        try:
            n = len(geo_points(p, m))
        except Exception:
            n = 0
        return f"{n} points"           # 3DE: "<no name>": 0 points

    @staticmethod
    def _constraint_state(p, c) -> str:
        """3DE's row: Distance "a" - "b": 10.0000 cm, Plane "name" - 3 Points; Disabled - first."""
        def nm(i):
            n = p.try_find(i)
            return n.name if n is not None else ""
        if c.kind == "distance":
            a, b = (list(c.point_ids) + ["", ""])[:2]
            text = f'Distance "{nm(a)}" - "{nm(b)}": {c.value:.4f}'
        else:
            text = f"{c.kind.capitalize()} - {len(c.point_ids)} Points"
        return ("Disabled - " if not c.enabled else "") + text

    # -------------------------------------------------------------- selection

    def selected_ids(self) -> list[str]:
        return [i.data(0, ID_ROLE) for i in self.tree.selectedItems() if i.data(0, ID_ROLE)]

    def select(self, node_ids: list[str], *, _programmatic: bool = True) -> None:
        wanted = set(node_ids)
        self._programmatic_select = _programmatic
        self.tree.blockSignals(True)
        for item in self._iter_items():
            item.setSelected(item.data(0, ID_ROLE) in wanted)
        self.tree.blockSignals(False)
        try:
            self._emit_selection()
        finally:
            self._programmatic_select = False

    def _emit_selection(self) -> None:
        if not self._building:
            self.selection_changed.emit(self.selected_ids())

    def _selectable_node_ids(self) -> list[str]:
        root_id = self.session.project.id
        out = []
        for it in self._iter_items():
            nid = it.data(0, ID_ROLE)
            if nid and nid != root_id and (it.flags() & Qt.ItemIsSelectable) and not it.isHidden():
                # Exclude hidden parents as well (e.g. collapsed/filtered groups)
                p = it.parent()
                hidden = False
                while p is not None:
                    if p.isHidden():
                        hidden = True
                        break
                    p = p.parent()
                if not hidden:
                    out.append(nid)
        return out

    def select_all(self) -> None:
        self.select(self._selectable_node_ids(), _programmatic=False)

    def deselect_all(self) -> None:
        self.select([], _programmatic=False)

    def invert_selection(self) -> None:
        cur = set(self.selected_ids())
        self.select([i for i in self._selectable_node_ids() if i not in cur], _programmatic=False)

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is self.tree.viewport() and ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            if not (ev.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier | Qt.AltModifier)):
                pos = ev.position().toPoint()
                it = self.tree.itemAt(pos)
                if it is None:
                    self.tree.clearSelection()
                elif it.data(0, ID_ROLE) is None and pos.x() >= self.tree.visualItemRect(it).left():
                    # Non-selectable section header click (outside expand arrow): deselect
                    self.tree.clearSelection()
        return super().eventFilter(obj, ev)

    # ----------------------------------------------------------------- editing

    def _renamed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._building or column != 0:
            return
        nid = item.data(0, ID_ROLE)
        if not nid:
            return
        new = item.text(0).strip()
        node = self.session.project.try_find(nid)
        if node is None or not new or new == node.name:
            self.rebuild()
            return
        self.session.set_attr(nid, "name", new)

    def _context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return                     # 3DE: a right click on empty space opens nothing
        node = self._node(item)
        if node is not None and not item.isSelected():
            self.select([node.id])
        if self.context_menu_builder is not None:
            header = self.header_of(item)
            menu = self.context_menu_builder(header if node is None and header else node, self.tree)
            if menu is not None:
                menu.exec(self.tree.viewport().mapToGlobal(pos))
                return
        menu = QMenu(self)
        for act in self.context_actions:
            if act is None:
                menu.addSeparator()
            else:
                menu.addAction(act)
        menu.exec(self.tree.viewport().mapToGlobal(pos))
