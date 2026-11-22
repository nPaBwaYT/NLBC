"""Qt models and table helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem


class PandasModel(QAbstractTableModel):
    """Read-only model over a DataFrame (suitable for large tables)."""

    def __init__(self, df: pd.DataFrame | None = None, headers: Mapping[str, str] | None = None, decimals: int = 4):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()
        self._headers = dict(headers or {})
        self._decimals = decimals

    def set_frame(self, df: pd.DataFrame) -> None:
        """Replace the data."""
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else self._df.shape[1]

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        v = self._df.iat[index.row(), index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return fmt(v, self._decimals)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            name = str(self._df.columns[section])
            return self._headers.get(name, name)
        return str(self._df.index[section]) if not isinstance(self._df.index, pd.RangeIndex) else section + 1


def fmt(v: Any, decimals: int = 4) -> str:
    """Format a cell value for display."""
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, float):
        if math.isnan(v):
            return "—"
        s = f"{v:.{decimals}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    if hasattr(v, "item"):
        return fmt(v.item(), decimals)
    return str(v)


def fill_table(table: QTableWidget, headers: Sequence[str], rows: Sequence[Sequence[Any]], decimals: int = 4) -> None:
    """Fill a QTableWidget with rows of values."""
    table.clearContents()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            item = QTableWidgetItem(fmt(v, decimals))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if not isinstance(v, str):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, c, item)


def setup_table(table: QTableWidget, select_rows: bool = True) -> QTableWidget:
    """Common settings of read-only tables."""
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    if select_rows:
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return table
