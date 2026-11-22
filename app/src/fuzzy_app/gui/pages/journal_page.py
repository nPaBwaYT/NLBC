"""Page 6: action journal."""

from __future__ import annotations

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from fuzzy_app.gui.models import setup_table
from fuzzy_app.gui.pages.base import BasePage
from fuzzy_app.service import FuzzyWorkspaceService, JournalEntry


class JournalPage(BasePage):
    """Live table of journal entries."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.table = setup_table(QTableWidget(0, 4), select_rows=False)
        self.table.setHorizontalHeaderLabels(["Время", "Уровень", "Действие", "Сообщение"])
        clear = QPushButton("Очистить вид")
        clear.clicked.connect(self.clear_view)
        export = QPushButton("Экспорт…")
        export.clicked.connect(self._export)
        buttons = QHBoxLayout()
        buttons.addWidget(clear)
        buttons.addWidget(export)
        buttons.addStretch(1)
        root = QVBoxLayout(self)
        root.addLayout(buttons)
        root.addWidget(self.table)
        for e in service.journal.entries:
            self._on_entry(e)
        service.journal.subscribe(self._on_entry)

    def _on_entry(self, entry: JournalEntry) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, text in enumerate(
            (entry.timestamp.strftime("%H:%M:%S"), "ошибка" if entry.level == "ERROR" else "инфо", entry.action, entry.message)
        ):
            item = QTableWidgetItem(text)
            self.table.setItem(r, c, item)
        self.table.scrollToBottom()

    def clear_view(self) -> None:
        """Hide current entries (the journal itself is kept)."""
        self.table.setRowCount(0)

    def refresh(self) -> None:
        """Entries arrive live; nothing to re-read."""

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт журнала", "journal.csv", "CSV (*.csv)")
        if path:
            self.check(self.service.export_journal(path))
