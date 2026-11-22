"""Page 2: arithmetic operations and comparison."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from fuzzy_app.gui.models import fill_table, setup_table
from fuzzy_app.gui.pages.base import BasePage, reload_combo
from fuzzy_app.gui.plot_widget import PlotWidget, draw_membership, points
from fuzzy_app.service import FuzzyWorkspaceService, Result

OPS = [("add", "+  сложение"), ("subtract", "−  вычитание"), ("multiply", "×  умножение"), ("divide", "÷  деление")]
SIGNS = {-1: "A < B", 0: "A = B", 1: "A > B"}


class OperationsPage(BasePage):
    """Choose A, B and an operation; show result, characteristics, comparison and plot."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        self.combo_op = QComboBox()
        for data, text in OPS:
            self.combo_op.addItem(text, data)
        for c in (self.combo_a, self.combo_b):
            c.setMinimumWidth(180)
            c.setMaxVisibleItems(25)
        run = QPushButton("Вычислить")
        cmp_btn = QPushButton("Сравнить A и B")
        run.clicked.connect(self._run)
        cmp_btn.clicked.connect(self._compare_only)

        top = QHBoxLayout()
        for text, w in (("A:", self.combo_a), ("Операция:", self.combo_op), ("B:", self.combo_b)):
            top.addWidget(QLabel(text))
            top.addWidget(w)
        top.addWidget(run)
        top.addWidget(cmp_btn)
        top.addStretch(1)

        self.result_label = QLabel("Результат: —")
        self.result_table = setup_table(QTableWidget(), select_rows=False)
        self.char_table = setup_table(QTableWidget(), select_rows=False)
        self.cmp_table = setup_table(QTableWidget(), select_rows=False)
        self.plot = PlotWidget()
        self.plot.empty("Выберите A, B и операцию")

        res_box = QGroupBox("Результат")
        rl = QVBoxLayout(res_box)
        rl.addWidget(self.result_label)
        rl.addWidget(self.result_table)
        char_box = QGroupBox("Характеристики результата")
        QVBoxLayout(char_box).addWidget(self.char_table)
        cmp_box = QGroupBox("Сравнение A и B")
        QVBoxLayout(cmp_box).addWidget(self.cmp_table)

        left = QVBoxLayout()
        left.addWidget(res_box, 3)
        left.addWidget(char_box, 2)
        left.addWidget(cmp_box, 3)
        body = QHBoxLayout()
        body.addLayout(left, 1)
        body.addWidget(self.plot, 2)
        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(body, 1)
        self.refresh()

    def refresh(self) -> None:
        objs = self.service.list_objects()
        items = [(o.id, o.label) for o in objs]
        reload_combo(self.combo_a, items)
        reload_combo(self.combo_b, items)
        if len(items) > 1 and self.combo_b.currentIndex() == self.combo_a.currentIndex() == 0:
            self.combo_b.setCurrentIndex(1)

    def _ids(self) -> tuple[str, str] | None:
        a, b = self.combo_a.currentData(), self.combo_b.currentData()
        if a is None or b is None:
            self.check(Result.failure("Нет объектов для операции: создайте величины на странице «Величины»."))
            return None
        return a, b

    def _run(self) -> None:
        ids = self._ids()
        if ids is None:
            return
        a, b = ids
        r = self.service.apply_operation(a, b, self.combo_op.currentData())
        if not self.check(r):
            return
        rid = r.value
        result = self.service.get(rid).value
        record = next(x for x in self.service.list_results() if x.id == rid)
        self.result_label.setText(f"Результат {rid} = {record.description}")
        xs, mus = points(result)
        fill_table(self.result_table, ["x", "μ(x)"], [[x, m] for x, m in zip(xs, mus)])
        supp = result.support()
        fill_table(
            self.char_table,
            ["Характеристика", "Значение"],
            [
                ["Высота", result.height()],
                ["Центроид", result.centroid()],
                ["Носитель: min", float(supp.min())],
                ["Носитель: max", float(supp.max())],
                ["Точек в носителе", len(supp)],
            ],
        )
        self._show_comparison(a, b)
        self._plot(a, b, rid, record.description)

    def _compare_only(self) -> None:
        ids = self._ids()
        if ids is None:
            return
        self._show_comparison(*ids)

    def _show_comparison(self, a: str, b: str) -> None:
        r = self.service.compare(a, b)
        if not self.check(r):
            return
        c: dict[str, Any] = r.value
        fill_table(
            self.cmp_table,
            ["Показатель", "Значение"],
            [
                ["Центроид A", c["centroid_a"]],
                ["Центроид B", c["centroid_b"]],
                ["Сравнение по центроиду", SIGNS[c["compare_by_centroid"]]],
                ["Сравнение по носителю", SIGNS[c["compare_by_support"]]],
                ["Расстояние d(A, B)", c["distance"]],
                ["Pos(A ≤ B)", c["possibility_leq_ab"]],
                ["Nec(A ≤ B)", c["necessity_leq_ab"]],
                ["Pos(B ≤ A)", c["possibility_leq_ba"]],
                ["Nec(B ≤ A)", c["necessity_leq_ba"]],
            ],
        )

    def _plot(self, a: str, b: str, rid: str, desc: str) -> None:
        ax = self.plot.reset()
        for obj_id, label, color, marker in ((a, f"A = {a}", "tab:blue", "o"), (b, f"B = {b}", "tab:orange", "s")):
            draw_membership(ax, self.service.get(obj_id).value, label, color, marker, alpha=0.9)
        draw_membership(ax, self.service.get(rid).value, f"{rid} = {desc}", "tab:green", "^")
        ax.set_xlabel("x")
        ax.set_ylabel("μ(x)")
        ax.set_ylim(0, 1.05)
        ax.set_title("A, B и результат операции")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.plot.draw()
