"""Base class of application pages."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QComboBox, QMessageBox, QWidget

from fuzzy_app.service import FuzzyWorkspaceService, Result


class BasePage(QWidget):
    """A page bound to the service; subclasses implement :meth:`refresh`."""

    #: show message boxes on errors (switched off in tests)
    show_dialogs = True

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service

    def refresh(self) -> None:
        """Re-read the service state and update widgets."""
        raise NotImplementedError

    def check(self, result: Result[Any]) -> bool:
        """True if ok; otherwise report the error to the user."""
        if not result.ok and self.show_dialogs:
            QMessageBox.warning(self, "Ошибка", result.error or "Неизвестная ошибка")
        return result.ok


def reload_combo(combo: QComboBox, items: list[tuple[str, str]]) -> None:
    """Replace combo contents with (data, text) pairs, keeping the selection if possible."""
    current = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    for data, text in items:
        combo.addItem(text, data)
    idx = combo.findData(current)
    combo.setCurrentIndex(idx if idx >= 0 else (0 if items else -1))
    combo.blockSignals(False)
