"""Page 1: manual binomial fuzzy numbers."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from fuzzy_app.gui.models import fill_table, setup_table
from fuzzy_app.gui.pages.base import BasePage
from fuzzy_app.gui.plot_widget import PlotWidget, draw_membership
from fuzzy_app.service import FuzzyWorkspaceService, Result

STAT_LABELS = {
    "mean": "Среднее (np)",
    "variance": "Дисперсия",
    "std": "Стд. отклонение",
    "skewness": "Асимметрия",
    "kurtosis": "Эксцесс",
    "mode": "Мода",
    "centroid": "Центроид",
    "support_min": "Носитель: min",
    "support_max": "Носитель: max",
    "height": "Высота",
    "cardinality": "Мощность Σμ",
}


class NumbersPage(BasePage):
    """Table of numbers, edit form, characteristics and plot of μ."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.table = setup_table(QTableWidget())
        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 1000)
        self.n_spin.setValue(10)
        self.p_spin = QDoubleSpinBox()
        self.p_spin.setRange(0.0, 1.0)
        self.p_spin.setSingleStep(0.01)
        self.p_spin.setDecimals(3)
        self.p_spin.setValue(0.5)
        create = QPushButton("Создать")
        update = QPushButton("Изменить выбранную")
        delete = QPushButton("Удалить")
        create.clicked.connect(self._create)
        update.clicked.connect(self._update)
        delete.clicked.connect(self._delete)

        form_box = QGroupBox("Параметры")
        form = QFormLayout(form_box)
        form.addRow("n (число испытаний)", self.n_spin)
        form.addRow("p (вероятность)", self.p_spin)
        buttons = QHBoxLayout()
        for b in (create, update, delete):
            buttons.addWidget(b)
        form.addRow(buttons)

        self.stats = setup_table(QTableWidget(), select_rows=False)
        stats_box = QGroupBox("Характеристики")
        QVBoxLayout(stats_box).addWidget(self.stats)
        self.plot = PlotWidget()

        left = QVBoxLayout()
        left.addWidget(self.table, 2)
        left.addWidget(form_box)
        left.addWidget(stats_box, 2)
        root = QHBoxLayout(self)
        root.addLayout(left, 1)
        root.addWidget(self.plot, 2)
        self.table.itemSelectionChanged.connect(self._selected_changed)
        self.refresh()

    def _selected_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def _create(self) -> None:
        r = self.service.create_number(self.n_spin.value(), self.p_spin.value())
        if self.check(r):
            self._select(r.value)

    def _update(self) -> None:
        id_ = self._selected_id()
        if id_ is None:
            self.check(Result.failure("Выберите величину в таблице."))
            return
        self.check(self.service.update_number(id_, self.n_spin.value(), self.p_spin.value()))

    def _delete(self) -> None:
        id_ = self._selected_id()
        if id_ is not None:
            self.check(self.service.delete_number(id_))

    def _select(self, id_: str) -> None:
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).text() == id_:
                self.table.selectRow(r)
                return

    def _selected_changed(self) -> None:
        id_ = self._selected_id()
        if id_ is None:
            self.stats.setRowCount(0)
            self.plot.empty("Выберите величину")
            return
        number = dict(self.service.list_numbers())[id_]
        self.n_spin.setValue(number.n)
        self.p_spin.setValue(number.p)
        st = number.statistics()
        fill_table(self.stats, ["Характеристика", "Значение"], [[STAT_LABELS.get(k, k), v] for k, v in st.items()])
        ax = self.plot.reset()
        draw_membership(ax, number, f"{id_}: n={number.n}, p={number.p:g}", "tab:blue")
        ax.set_xlabel("k")
        ax.set_ylabel("μ(k)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Функция принадлежности")
        ax.legend()
        ax.grid(alpha=0.3)
        self.plot.draw()

    def refresh(self) -> None:
        selected = self._selected_id()
        nums = self.service.list_numbers()
        self.table.blockSignals(True)
        fill_table(
            self.table,
            ["id", "n", "p", "Мода", "Центроид"],
            [[i, f.n, f.p, f.mode(), f.centroid()] for i, f in nums],
        )
        self.table.blockSignals(False)
        if selected is not None and any(i == selected for i, _ in nums):
            self._select(selected)
        self._selected_changed()
