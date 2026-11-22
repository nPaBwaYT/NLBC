"""Project file format: whole workspace state in one JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FORMAT = "fuzzy_app_project"
VERSION = 1


def write_project(path: Path | str, data: dict[str, Any]) -> None:
    """Write the project dict to ``path`` as JSON."""
    payload = {"format": FORMAT, "version": VERSION, **data}
    Path(path).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def read_project(path: Path | str) -> dict[str, Any]:
    """Read and check a project file; raises ValueError for foreign files."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"файл не является корректным JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("файл не является проектом fuzzy_app")
    if data.get("version") != VERSION:
        raise ValueError(f"неподдерживаемая версия проекта: {data.get('version')!r}")
    return data
