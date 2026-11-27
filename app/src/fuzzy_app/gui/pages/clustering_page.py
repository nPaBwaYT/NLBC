"""Page 4: K-medoids clustering."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableView,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fuzzy_app.gui.models import PandasModel, fill_table, setup_table
from fuzzy_app.gui.pages.base import BasePage, reload_combo
from fuzzy_app.gui.plot_widget import PlotWidget
from fuzzy_app.service import FuzzyWorkspaceService

SUMMARY_HEADERS = {
    "cluster": "Кластер",
    "size": "Размер",
    "medoid_id": "Медоид",
    "medoid_n": "n медоида",
    "medoid_p": "p медоида",
    "mean_n": "Средн. n",
    "mean_p": "Средн. p",
    "n_min": "n min",
    "n_max": "n max",
    "p_min": "p min",
    "p_max": "p max",
    "mean_dist_to_medoid": "Средн. расст. до медоида",
}
OBJECT_HEADERS = {
    "id": "id",
    "n": "n",
    "p": "p",
    "cluster": "Кластер",
    "is_medoid": "Медоид",
    "silhouette": "Силуэт",
}
METHODS = [("pam", "K-medoids PAM"), ("alternate", "K-medoids alternate")]
INITS = [("build", "build"), ("random", "random"), ("kmedoids++", "kmedoids++")]


class ClusteringPage(BasePage):
    """Parameters, run/compare buttons and tables of the chosen result."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.dataset = QComboBox()
        self.method = QComboBox()
        for d, t in METHODS:
            self.method.addItem(t, d)
        self.k = QSpinBox()
        self.k.setRange(2, 20)
        self.k.setValue(4)
        # not `self.metric`: it would shadow QWidget.metric(), which Qt calls while painting
        self.metric_combo = QComboBox()
        for m in service.available_metrics():
            self.metric_combo.addItem(m, m)
        self.init = QComboBox()
        for d, t in INITS:
            self.init.addItem(t, d)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(42)
        self.random_seed = QCheckBox("случайный")
        self.random_seed.toggled.connect(lambda on: self.seed.setEnabled(not on))
        self.max_iter = QSpinBox()
        self.max_iter.setRange(1, 10000)
        self.max_iter.setValue(300)
        self.dataset.currentIndexChanged.connect(self._limit_k)

        box = QGroupBox("Параметры")
        form = QFormLayout(box)
        form.addRow("Набор", self.dataset)
        form.addRow("Алгоритм", self.method)
        form.addRow("k (число кластеров)", self.k)
        form.addRow("Метрика", self.metric_combo)
        form.addRow("Инициализация", self.init)
        row = QHBoxLayout()
        row.addWidget(self.seed)
        row.addWidget(self.random_seed)
        form.addRow("Seed", row)
        form.addRow("Макс. итераций", self.max_iter)
        run = QPushButton("Запустить")
        run.clicked.connect(self._run)
        cmp_btn = QPushButton("Сравнить k (2..10)")
        cmp_btn.clicked.connect(self._compare_k)
        form.addRow(run)
        form.addRow(cmp_btn)

        self.result_combo = QComboBox()
        self.result_combo.currentIndexChanged.connect(self._show_result)
        self.labels = {name: QLabel("—") for name in ("J", "Силуэт", "Итераций", "Сошёлся")}
        grid = QGridLayout()
        for i, (name, lab) in enumerate(self.labels.items()):
            grid.addWidget(QLabel(f"{name}:"), 0, 2 * i)
            grid.addWidget(lab, 0, 2 * i + 1)
        self.clusters_view = QTableView()
        self.objects_view = QTableView()
        self.matrix_view = QTableView()
        self.clusters_model = PandasModel(headers=SUMMARY_HEADERS)
        self.objects_model = PandasModel(headers=OBJECT_HEADERS)
        self.matrix_model = PandasModel(decimals=3)
        for view, model in (
            (self.clusters_view, self.clusters_model),
            (self.objects_view, self.objects_model),
            (self.matrix_view, self.matrix_model),
        ):
            view.setModel(model)
            view.horizontalHeader().setStretchLastSection(view is not self.matrix_view)
        self.matrix_view.horizontalHeader().setDefaultSectionSize(52)
        self.k_table = setup_table(QTableWidget(), select_rows=False)
        self.k_plot = PlotWidget()
        self.k_plot.empty("Нажмите «Сравнить k (2..10)»")
        k_tab = QWidget()
        kl = QHBoxLayout(k_tab)
        kl.addWidget(self.k_table, 2)
        kl.addWidget(self.k_plot, 3)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.clusters_view, "Кластеры")
        self.tabs.addTab(self.objects_view, "Объекты")
        self.tabs.addTab(self.matrix_view, "Матрица расстояний")
        self.tabs.addTab(k_tab, "Сравнение k")

        right = QVBoxLayout()
        sel = QHBoxLayout()
        sel.addWidget(QLabel("Результат:"))
        sel.addWidget(self.result_combo, 1)
        right.addLayout(sel)
        right.addLayout(grid)
        right.addWidget(self.tabs, 1)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(box)
        left.addStretch(1)
        root.addLayout(left)
        root.addLayout(right, 1)
        self.refresh()

    def _params(self) -> dict:
        return {
            "metric": self.metric_combo.currentData(),
            "init": self.init.currentData(),
            "method": self.method.currentData(),
            "max_iter": self.max_iter.value(),
            "seed": None if self.random_seed.isChecked() else self.seed.value(),
        }

    def _limit_k(self) -> None:
        name = self.dataset.currentData()
        if name is None:
            return
        view = self.service.get_dataset(name)
        if view.ok:
            self.k.setMaximum(max(2, min(20, len(view.value))))

    def _run(self) -> None:
        name = self.dataset.currentData()
        if name is None:
            self.check(self.service.run_clustering("", self.k.value()))
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            r = self.service.run_clustering(name, self.k.value(), **self._params())
        finally:
            QGuiApplication.restoreOverrideCursor()
        if self.check(r):
            self.result_combo.setCurrentIndex(self.result_combo.findData(
                self.service.clustering_key(name, self.k.value(), r.value.params["metric"], r.value.params["method"])
            ))

    def _compare_k(self) -> None:
        name = self.dataset.currentData()
        if name is None:
            self.check(self.service.compare_k("", range(2, 11)))
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            r = self.service.compare_k(name, range(2, 11), **self._params())
        finally:
            QGuiApplication.restoreOverrideCursor()
        if not self.check(r):
            return
        df: pd.DataFrame = r.value
        fill_table(
            self.k_table,
            ["k", "J", "Силуэт", "Итераций"],
            [[int(x.k), x.objective, x.silhouette, int(x.n_iter)] for x in df.itertuples()],
        )
        ax = self.k_plot.reset()
        ax.plot(df["k"], df["objective"], "o-", color="tab:blue", label="J")
        ax.set_xlabel("k")
        ax.set_ylabel("J", color="tab:blue")
        ax2 = ax.twinx()
        ax2.plot(df["k"], df["silhouette"], "s--", color="tab:red", label="Силуэт")
        ax2.set_ylabel("Средний силуэт", color="tab:red")
        ax.set_title(f"Набор {name}: J и силуэт в зависимости от k")
        ax.grid(alpha=0.3)
        self.k_plot.draw()
        self.tabs.setCurrentIndex(3)

    def refresh(self) -> None:
        reload_combo(self.dataset, [(n, n) for n in self.service.list_datasets()])
        self._limit_k()
        reload_combo(self.result_combo, [(k, k) for k in self.service.list_clusterings()])
        self._show_result()

    def _show_result(self) -> None:
        key = self.result_combo.currentData()
        if key is None:
            for lab in self.labels.values():
                lab.setText("—")
            for m in (self.clusters_model, self.objects_model, self.matrix_model):
                m.set_frame(pd.DataFrame())
            return
        res = self.service.get_clustering(key).value.result
        self.labels["J"].setText(f"{res.objective:.4f}")
        self.labels["Силуэт"].setText("—" if res.silhouette != res.silhouette else f"{res.silhouette:.4f}")
        self.labels["Итераций"].setText(str(res.n_iter))
        self.labels["Сошёлся"].setText("да" if res.converged else "нет")
        self.clusters_model.set_frame(self.service.clustering_summary(key).value)
        self.objects_model.set_frame(self.service.clustering_objects_frame(key).value)
        self.matrix_model.set_frame(self.service.distance_frame(key).value)
