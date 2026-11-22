"""Action journal: in-memory entries plus a log file."""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_LOG_PATH = Path.home() / ".local" / "share" / "fuzzy_app" / "fuzzy_app.log"


@dataclass(frozen=True)
class JournalEntry:
    """One journal record."""

    timestamp: datetime
    level: str
    action: str
    message: str


class Journal:
    """Keeps entries in memory, writes them to a log file and notifies subscribers."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.entries: list[JournalEntry] = []
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        self._subscribers: list[Callable[[JournalEntry], None]] = []
        self._logger = logging.getLogger(f"fuzzy_app.journal.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler: logging.FileHandler | None = None
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._handler = logging.FileHandler(self.log_path, encoding="utf-8")
            self._handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self._logger.addHandler(self._handler)
        except OSError as exc:
            self._handler = None
            self._add("ERROR", "journal", f"Не удалось открыть файл журнала {self.log_path}: {exc}")

    def info(self, action: str, message: str) -> None:
        """Record a successful action."""
        self._add("INFO", action, message)

    def error(self, action: str, message: str) -> None:
        """Record an error."""
        self._add("ERROR", action, message)

    def subscribe(self, callback: Callable[[JournalEntry], None]) -> None:
        """Call ``callback(entry)`` for every new entry."""
        self._subscribers.append(callback)

    def export_csv(self, path: Path | str) -> None:
        """Write all entries to a CSV file (time, level, action, message)."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["time", "level", "action", "message"])
            for e in self.entries:
                writer.writerow([e.timestamp.isoformat(sep=" ", timespec="seconds"), e.level, e.action, e.message])

    def close(self) -> None:
        """Release the log file."""
        if self._handler is not None:
            self._logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None

    def _add(self, level: str, action: str, message: str) -> None:
        entry = JournalEntry(datetime.now(), level, action, message)
        self.entries.append(entry)
        self._logger.log(logging.ERROR if level == "ERROR" else logging.INFO, "%s: %s", action, message)
        for cb in list(self._subscribers):
            cb(entry)
