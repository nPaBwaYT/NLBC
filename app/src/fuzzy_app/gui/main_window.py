"""Main window: menu, toolbar, navigation and pages."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QInputDialog,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QToolBar,
)

from fuzzy_app.gui.pages.base import BasePage
from fuzzy_app.gui.pages.clustering_page import ClusteringPage
from fuzzy_app.gui.pages.generation_page import GenerationPage
from fuzzy_app.gui.pages.journal_page import JournalPage
from fuzzy_app.gui.pages.numbers_page import NumbersPage
from fuzzy_app.gui.pages.operations_page import OperationsPage
from fuzzy_app.gui.pages.visualization_page import VisualizationPage
from fuzzy_app.service import FuzzyWorkspaceService, JournalEntry

PROJECT_FILTER = "Проект fuzzy_app (*.json)"


class MainWindow(QMainWindow):
    """Application window; refreshes all pages when the service state changes."""

    def __init__(self, service: FuzzyWorkspaceService) -> None:
        super().__init__()
        self.service = service
        self.project_path: Path | None = None
        self.resize(1250, 780)

        self.pages: list[tuple[str, BasePage]] = [
            ("Величины", NumbersPage(service)),
            ("Операции", OperationsPage(service)),
            ("Генерация", GenerationPage(service)),
            ("Кластеризация", ClusteringPage(service)),
            ("Визуализация", VisualizationPage(service)),
            ("Журнал", JournalPage(service)),
        ]
        self.nav = QListWidget()
        self.nav.setMaximumWidth(170)
        self.stack = QStackedWidget()
        for title, page in self.pages:
            self.nav.addItem(title)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        splitter = QSplitter()
        splitter.addWidget(self.nav)
        splitter.addWidget(self.stack)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.nav.setCurrentRow(0)

        self._build_actions()
        self.statusBar().showMessage("Готово")
        service.subscribe(self.refresh)
        service.journal.subscribe(self._on_entry)
        self._update_title()

    # ---- construction ----
    def _action(self, text: str, slot, shortcut: QKeySequence.StandardKey | None = None, icon=None) -> QAction:  # type: ignore[no-untyped-def]
        act = QAction(text, self)
        if icon is not None:
            act.setIcon(self.style().standardIcon(icon))
        if shortcut is not None:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(lambda _checked=False: slot())
        return act

    def _build_actions(self) -> None:
        st = QStyle.StandardPixmap
        new = self._action("Новый проект", self.new_project, QKeySequence.StandardKey.New, st.SP_FileIcon)
        opn = self._action("Открыть…", self.open_project, QKeySequence.StandardKey.Open, st.SP_DialogOpenButton)
        save = self._action("Сохранить", self.save_project, QKeySequence.StandardKey.Save, st.SP_DialogSaveButton)
        save_as = self._action("Сохранить как…", self.save_project_as)
        exit_ = self._action("Выход", self.close, QKeySequence.StandardKey.Quit)
        exp_ds = self._action("Набор (CSV)…", self.export_dataset)
        exp_cl = self._action("Кластеризация (CSV)…", self.export_clustering)
        exp_j = self._action("Журнал…", self.export_journal)
        about = self._action("О программе", self.about)

        menu = self.menuBar()
        file_menu = menu.addMenu("Файл")
        for a in (new, opn, save, save_as):
            file_menu.addAction(a)
        export_menu = file_menu.addMenu("Экспорт")
        for a in (exp_ds, exp_cl, exp_j):
            export_menu.addAction(a)
        file_menu.addSeparator()
        file_menu.addAction(exit_)
        menu.addMenu("Справка").addAction(about)

        bar = QToolBar("Основная")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for a in (new, opn, save):
            bar.addAction(a)
        bar.addSeparator()
        for i, (title, _page) in enumerate(self.pages):
            bar.addAction(self._action(title, lambda i=i: self.nav.setCurrentRow(i)))
        self.addToolBar(bar)

    # ---- state ----
    def refresh(self) -> None:
        """Refresh every page."""
        for _title, page in self.pages:
            page.refresh()

    def _on_entry(self, entry: JournalEntry) -> None:
        prefix = "Ошибка: " if entry.level == "ERROR" else ""
        self.statusBar().showMessage(prefix + entry.message)

    def _update_title(self) -> None:
        name = self.project_path.name if self.project_path else "без имени"
        self.setWindowTitle(f"Нечёткие биномиальные величины — {name}")

    def _has_data(self) -> bool:
        s = self.service
        return bool(s.list_numbers() or s.list_results() or s.list_datasets())

    # ---- actions ----
    def new_project(self) -> None:
        """Start an empty project (asks for confirmation if there is data)."""
        if self._has_data() and QMessageBox.question(
            self, "Новый проект", "Несохранённые данные будут потеряны. Продолжить?"
        ) != QMessageBox.StandardButton.Yes:
            return
        if self.service.new_project().ok:
            self.project_path = None
            self._update_title()

    def open_project(self) -> None:
        """Open a project file, replacing the current state."""
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект", "", PROJECT_FILTER)
        if path:
            self._report(self.service.load_project(path), path)

    def save_project(self) -> None:
        """Save to the current file or ask for one."""
        if self.project_path is None:
            self.save_project_as()
        else:
            self._report(self.service.save_project(self.project_path), str(self.project_path))

    def save_project_as(self) -> None:
        """Save to a chosen file."""
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить проект", "project.json", PROJECT_FILTER)
        if path:
            self._report(self.service.save_project(path), path)

    def _report(self, result, path: str) -> None:  # type: ignore[no-untyped-def]
        if result.ok:
            self.project_path = Path(path)
            self._update_title()
        else:
            QMessageBox.warning(self, "Ошибка", result.error or "")

    def _choose(self, title: str, items: list[str]) -> str | None:
        if not items:
            QMessageBox.information(self, title, "Нет данных для экспорта.")
            return None
        name, ok = QInputDialog.getItem(self, title, "Выберите:", items, 0, False)
        return name if ok else None

    def _export(self, title: str, items: list[str], suggested, method) -> None:  # type: ignore[no-untyped-def]
        name = self._choose(title, items)
        if name is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, title, suggested(name), "CSV (*.csv)")
        if path:
            r = method(name, path)
            if not r.ok:
                QMessageBox.warning(self, "Ошибка", r.error or "")

    def export_dataset(self) -> None:
        """Export a dataset to CSV."""
        self._export("Экспорт набора", self.service.list_datasets(), lambda n: f"{n}.csv", self.service.export_dataset_csv)

    def export_clustering(self) -> None:
        """Export a clustering result to CSV."""
        self._export(
            "Экспорт кластеризации",
            self.service.list_clusterings(),
            lambda n: n.replace("/", "_") + ".csv",
            self.service.export_clustering_csv,
        )

    def export_journal(self) -> None:
        """Export the journal to CSV."""
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт журнала", "journal.csv", "CSV (*.csv)")
        if path:
            r = self.service.export_journal(path)
            if not r.ok:
                QMessageBox.warning(self, "Ошибка", r.error or "")

    def about(self) -> None:
        """Show the About dialog."""
        QMessageBox.about(
            self,
            "О программе",
            "Нечёткие биномиальные величины\n\nОперации по принципу обобщения Заде, генерация наборов "
            "и кластеризация K-medoids.\nМатематика — в библиотеке fuzzy_binomial.",
        )
