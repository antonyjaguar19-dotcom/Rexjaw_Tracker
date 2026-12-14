"""Phase 7 UI: the parameter adjustment window runs a search and applies a row as one undo step."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from test_phase7_shot import DIST, TRUE_FOCAL, make_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_adjust_window_search_apply_undo(app):
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    s0, _ = make_shot(frames=12, points=40)
    win.session.adopt(s0.project, dirty=False)
    win.session.undo_stack.clear()
    assert win.reg["adjust.open"].shortcut().toString() == "Shift+F6"
    aw = win.extensions["adjust_window"]["open"]()
    p = win.session.project
    lens = p.lenses[0]
    fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
    assert aw.table.rowCount() == len(aw.defs) == 0
    aw.set_param(fk, True, 30.0, 25.0, 45.0, 6)
    aw.set_param(dk, True, 0.0, 0.0, 0.08, 5)
    assert aw.table.rowCount() == len(aw.defs) == 2 and any(d.key == dk for d in aw.defs)
    assert aw.estimate.text().startswith("30 trials")
    aw.mode.setCurrentIndex(aw.mode.findData("brute"))
    before = p.to_dict()
    aw.start(wait=True)
    res = aw.result
    assert res is not None and not res.cancelled, aw.status.text()
    assert p.to_dict() == before                         # nothing applied yet
    assert aw.results.rowCount() == len(res.trials) > 30
    assert aw.results.item(0, aw.results.columnCount() - 1).font().bold()   # best row first, highlighted
    assert aw.chart_param.currentData() == fk and len(aw.chart.xs) > 5
    assert "within 5 %" in aw.uncertainty.text()
    best = res.best
    assert abs(best.values[fk] - TRUE_FOCAL) < 1.0

    depth = win.session.undo_stack.depth
    assert aw.apply_best()
    assert win.session.undo_stack.depth == depth + 1
    assert lens.focal_mm == pytest.approx(best.values[fk])
    win.session.undo()
    assert p.to_dict() == before

    aw.results.selectRow(3)
    row = aw.selected_trial()
    assert aw.apply_selected()
    assert lens.focal_mm == pytest.approx(row.values[fk])
    win.session.undo()

    aw.measure()
    assert "px average" in aw.status.text()

    # Cancel: a long grid stops early and the window stays usable.
    aw.set_param(dk, False)
    aw.set_param(fk, True, 30.0, 20.0, 60.0, 500)
    aw.start()
    aw.cancel()
    while aw.running:
        aw.thread.join(0.02)
        app.processEvents()
    assert aw.result.cancelled and len(aw.result.trials) < 500
    aw.close()
    win.session.undo_stack.set_clean()
    win.close()
