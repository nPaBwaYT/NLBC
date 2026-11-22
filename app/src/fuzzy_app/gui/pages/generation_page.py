"""Page 3: dataset generation."""

from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from fuzzy_app.gui.models import PandasModel
from fuzzy_app.gui.pages.base import BasePage, reload_combo
from fuzzy_app.gui.plot_widget import PlotWidget
from fuzzy_app.service import COUNT_MAX, COUNT_MIN, FuzzyWorkspaceService

MAX_SEED = 2**31 - 1


def _pspin(value: float) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(0.0, 1.0)
    s.setSingleStep(0.01)
    s.setDecimals(3)
    s.setValue(value)
    return s


def _nspin(value: int) -> QSpinBox:
    s = QSpinBox()
    s.setRange(1, 1000)
    s.setValue(value)
    return s


class GenerationPage(BasePage):
    """Generation form, dataset table and n–p preview."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.count = QSpinBox()
        self.count.setRange(COUNT_MIN, COUNT_MAX)
        self.count.setValue(200)
        self.n_min, self.n_max = _nspin(5), _nspin(20)
        self.p_min, self.p_max = _pspin(0.1), _pspin(0.9)
        self.seed = QSpinBox()
        self.seed.setRange(0, MAX_SEED)
        self.seed.setValue(42)
        self.random_seed = QCheckBox("случайный")
        self.name = QLineEdit()
        self.name.setPlaceholderText("авто (D1, D2, …)")
        self.random_seed.toggled.connect(lambda on: self.seed.setEnabled(not on))

        form_box = QGroupBox("Параметры генерации")
        form = QFormLayout(form_box)
        form.addRow("Количество", self.count)
        row = QHBoxLayout()
        row.addWidget(self.n_min)
        row.addWidget(QLabel("…"))
        row.addWidget(self.n_max)
        form.addRow("n (min … max)", row)
        row = QHBoxLayout()
        row.addWidget(self.p_min)
        row.addWidget(QLabel("…"))
        row.addWidget(self.p_max)
        form.addRow("p (min … max)", row)
        row = QHBoxLayout()
        row.addWidget(self.seed)
        row.addWidget(self.random_seed)
        form.addRow("Seed", row)
        form.addRow("Имя набора", self.name)
        gen = QPushButton("Сгенерировать")
        gen.clicked.connect(self._generate)
        form.addRow(gen)

        self.selector = QComboBox()
        self.selector.currentIndexChanged.connect(self._show_dataset)
        self.info = QLabel("")
        again = QPushButton("Повторить с новым seed")
        again.clicked.connect(lambda: self._regenerate(True))
        same = QPushButton("Повторить с тем же seed")
        same.clicked.connect(lambda: self._regenerate(False))
        delete = QPushButton("Удалить набор")
        delete.clicked.connect(self._delete)
        export = QPushButton("Экспорт CSV…")
        export.clicked.connect(self._export)
        buttons = QHBoxLayout()
        for b in (again, same, delete, export):
            buttons.addWidget(b)

        self.model = PandasModel(headers={"id": "id", "n": "n", "p": "p", "mode": "Мода", "centroid": "Центроид"})
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.verticalHeader().setVisible(False)
        self.plot = PlotWidget()

        left = QVBoxLayout()
        left.addWidget(form_box)
        sel = QHBoxLayout()
        sel.addWidget(QLabel("Набор:"))
        sel.addWidget(self.selector, 1)
        left.addLayout(sel)
        left.addWidget(self.info)
        left.addLayout(buttons)
        left.addWidget(self.view, 1)
        root = QHBoxLayout(self)
        root.addLayout(left, 1)
        root.addWidget(self.plot, 1)
        self.refresh()

    def _generate(self) -> None:
        seed = None if self.random_seed.isChecked() else self.seed.value()
        r = self.service.generate_dataset(
            self.count.value(),
            (self.n_min.value(), self.n_max.value()),
            (self.p_min.value(), self.p_max.value()),
            seed,
            self.name.text() or None,
        )
        if self.check(r):
            self.name.clear()
            self.selector.setCurrentIndex(self.selector.findData(r.value))

    def _current(self) -> str | None:
        return self.selector.currentData()

    def _regenerate(self, new_seed: bool) -> None:
        name = self._current()
        if name is not None:
            self.check(self.service.regenerate_dataset(name, new_seed))

    def _delete(self) -> None:
        name = self._current()
        if name is not None:
            self.check(self.service.delete_dataset(name))

    def _export(self) -> None:
        name = self._current()
        if name is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт набора", f"{name}.csv", "CSV (*.csv)")
        if path:
            self.check(self.service.export_dataset_csv(name, path))

    def refresh(self) -> None:
        reload_combo(self.selector, [(n, n) for n in self.service.list_datasets()])
        self._show_dataset()

    def _show_dataset(self) -> None:
        name = self._current()
        if name is None:
            self.model.set_frame(pd.DataFrame())
            self.info.setText("Наборов нет. Задайте параметры и нажмите «Сгенерировать».")
            self.plot.empty("Нет набора")
            return
        df = self.service.dataset_frame(name).value
        ds = self.service.get_dataset(name).value
        self.model.set_frame(df[["id", "n", "p"]])
        self.info.setText(f"{name}: {len(df)} величин, seed = {ds.params.get('seed')}")
        ax = self.plot.reset()
        ax.scatter(df["n"], df["p"], s=14, alpha=0.7, color="tab:blue")
        ax.set_xlabel("n")
        ax.set_ylabel("p")
        ax.set_title(f"Набор {name}: параметры (n, p)")
        ax.grid(alpha=0.3)
        self.plot.draw()
