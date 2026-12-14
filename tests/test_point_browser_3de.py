"""3DE-style Point Browser columns and Object Browser details; projected
points show as survey points everywhere."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.commands import SetAttr, SetResult  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from tests.tde_fake import shot  # noqa: E402


def test_columns_and_statuses():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        q = p.groups[0].points[0]
        w.session.batch("project", [SetAttr(q.id, "survey_pos", q.pos), SetAttr(q.id, "survey", "exact"),
                                    SetResult(q.id, "survey_source", "projected on Floor (frame 3)")])
        app.processEvents()
        from rexjaw.ui.extensions.track_panels import PointsPanel
        panel = w.findChildren(PointsPanel)[0]
        panel.refresh()
        from rexjaw.ui.extensions import track_panels as TP
        t, hh = panel.table, panel.table.horizontalHeader()
        shown = sorted((hh.visualIndex(c), TP.COLUMNS[c]) for c in range(t.columnCount()) if not t.isColumnHidden(c))
        assert [n for _v, n in shown] == list(TP._SHOWN)
        row = next(r for r in range(t.rowCount()) if t.item(r, 0).data(TP.ID_ROLE) == q.id)
        assert t.item(row, TP.C_STATUS).text() == "Active"
        assert t.item(row, TP.C_SURVEY).text() == "Exact, projected"
        assert t.item(row, TP.C_CALC).text() == "(CALC)"
        assert t.item(row, TP.C_INFRAME).text() in ("in frame", "not yet", "ended", "gap")
        assert t.item(row, 5).text().startswith("Pattern")
        # object browser
        tree = w.browser.tree
        texts = {}
        stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
        while stack:
            it = stack.pop()
            texts[it.text(0)] = it.text(1)
            stack += [it.child(i) for i in range(it.childCount())]
        assert texts[q.name].startswith("active, survey exact (projected), CALC")
        assert "1 survey (1 projected)" in texts[p.groups[0].name]
        assert "Frames" in texts[p.cameras[0].name] and "mm" in texts[p.lenses[0].name]
        # typing a survey position by hand: no longer "projected"
        w.session.set_attr(q.id, "survey_pos", (1.0, 2.0, 3.0))
        assert q.survey_source == ""
        w.session.undo()
        assert q.survey_source.startswith("projected")
    finally:
        w.session.undo_stack.set_clean()
        w.close()
