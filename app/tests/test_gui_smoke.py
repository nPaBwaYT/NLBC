import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from fuzzy_app.gui.main_window import MainWindow  # noqa: E402
from fuzzy_app.gui.pages.base import BasePage  # noqa: E402


@pytest.fixture(scope="module")
def app():
    BasePage.show_dialogs = False
    return QApplication.instance() or QApplication([])


def test_main_window_smoke(app, svc, tmp_path):
    w = MainWindow(svc)
    w.show()
    assert len(w.pages) == 6 and w.nav.count() == 6
    a = svc.create_number(10, 0.3).value
    b = svc.create_number(12, 0.6).value
    assert svc.apply_operation(a, b, "add").ok
    name = svc.generate_dataset(200, (5, 20), (0.1, 0.9), 7).value
    assert svc.run_clustering(name, 4).ok
    ops = w.pages[1][1]
    ops.combo_a.setCurrentIndex(ops.combo_a.findData(a))
    ops.combo_b.setCurrentIndex(ops.combo_b.findData(b))
    ops._run()
    clus = w.pages[3][1]
    clus._compare_k()
    clus._run()
    w.pages[0][1].table.selectRow(0)
    # error path through a page must not raise
    svc.run_clustering("ghost", 3)
    w.refresh()
    for i, (_title, page) in enumerate(w.pages):
        page.refresh()
        w.nav.setCurrentRow(i)
        assert w.stack.currentIndex() == i
        app.processEvents()
    viz = w.pages[4][1]
    w.nav.setCurrentRow(4)
    for t in range(viz.tabs.count()):
        viz.tabs.setCurrentIndex(t)
        app.processEvents()
    viz.cluster_combo.setCurrentIndex(2)
    app.processEvents()
    class Ev:  # emulate a click on the heatmap
        inaxes, xdata, ydata = object(), 3.2, 7.4
    viz._on_heat_click(Ev())
    assert "d =" in viz.heat_label.text()
    # α level: slider and spin box stay in sync, α-cut tab reacts to clicks
    viz.alpha_slider.setValue(80)
    assert viz.alpha == 0.8
    viz._draw_alpha_dependent()
    class AlphaEv:
        inaxes, xdata, ydata = object(), 5.0, 1.1
    viz._on_alpha_click(AlphaEv())
    assert "α-срез при α = 0.80" in viz.alpha_label.text()
    # parameter filter: off → everything in the selected cluster; on → narrowed by n
    viz.cluster_combo.setCurrentIndex(0)
    viz._apply_filter()
    assert viz._mask.all()
    viz.filter_panel.setChecked(True)
    lo, hi = viz.filter_panel.spins["n"]
    lo.setValue(10)
    hi.setValue(12)
    viz._apply_filter()
    ns = [f.n for f in svc.get_dataset(name).value.items]
    assert viz._mask.sum() == sum(10 <= n <= 12 for n in ns)
    assert viz.filter_panel.title().endswith(f"показано {viz._mask.sum()} из 200")
    # typed values apply without Enter; Enter/Space bubbling up from a field must not toggle the box
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtTest import QTest
    from fuzzy_app.gui.pages.visualization_page import DEBOUNCE_MS
    lo.selectAll()
    QTest.keyClicks(lo, "11")
    QTest.qWait(DEBOUNCE_MS + 100)
    assert lo.value() == 11 and viz._mask.sum() == sum(11 <= n <= 12 for n in ns)
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            app.sendEvent(viz.filter_panel, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier))
    assert viz.filter_panel.isChecked()
    viz.filter_panel.setFocus()
    if viz.filter_panel.hasFocus():  # the box's own check box still reacts to Space
        QTest.keyClick(viz.filter_panel, Qt.Key.Key_Space)
        assert not viz.filter_panel.isChecked()
        viz.filter_panel.setChecked(True)
    viz.filter_panel.id_edit.setText("no-such-id")
    viz._apply_filter()
    assert not viz._mask.any()  # empty selection draws placeholders without errors
    viz.filter_panel.reset()
    viz._apply_filter()
    assert viz._mask.all()
    # project load replaces state and refreshes
    path = tmp_path / "p.json"
    assert svc.save_project(path).ok
    assert svc.new_project().ok
    assert svc.load_project(path).ok
    assert clus.result_combo.count() == 1
    assert w.statusBar().currentMessage()
    w.close()
