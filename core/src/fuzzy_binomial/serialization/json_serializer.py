"""JSON (de)serialization with a ``type`` discriminator."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fuzzy_binomial.clustering.kmedoids import ClusteringResult
from fuzzy_binomial.exceptions import SerializationError
from fuzzy_binomial.generation.generator import FuzzyDataset
from fuzzy_binomial.models.binomial import BinomialFuzzyNumber
from fuzzy_binomial.models.discrete import DiscreteFuzzyNumber

_TYPES: dict[str, Any] = {
    "binomial": BinomialFuzzyNumber,
    "discrete": DiscreteFuzzyNumber,
    "dataset": FuzzyDataset,
    "clustering": ClusteringResult,
}


def object_to_dict(obj: Any) -> dict[str, Any]:
    """Dict with a ``type`` field for any supported object."""
    if isinstance(obj, tuple(_TYPES.values())):
        return obj.to_dict()
    raise SerializationError(f"cannot serialize object of type {type(obj).__name__}")


def object_from_dict(d: Mapping[str, Any]) -> Any:
    """Inverse of :func:`object_to_dict`."""
    if not isinstance(d, Mapping) or "type" not in d:
        raise SerializationError("missing 'type' field")
    cls = _TYPES.get(d["type"])
    if cls is None:
        raise SerializationError(f"unknown type {d['type']!r}")
    try:
        return cls.from_dict(d)
    except (KeyError, TypeError) as exc:
        raise SerializationError(f"malformed {d['type']} object: {exc!r}") from exc


def to_json(obj: Any, indent: int | None = None) -> str:
    """Serialize a supported object to a JSON string (floats round-trip exactly)."""
    try:
        return json.dumps(object_to_dict(obj), indent=indent, allow_nan=False)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, SerializationError):
            raise
        raise SerializationError(f"cannot encode to JSON: {exc}") from exc


def from_json(s: str) -> Any:
    """Deserialize an object from a JSON string."""
    try:
        d = json.loads(s)
    except json.JSONDecodeError as exc:
        raise SerializationError(f"invalid JSON: {exc}") from exc
    return object_from_dict(d)


def save_json(obj: Any, path: str | Path, indent: int | None = None) -> None:
    """Write ``obj`` to a JSON file."""
    Path(path).write_text(to_json(obj, indent=indent), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Read an object from a JSON file."""
    return from_json(Path(path).read_text(encoding="utf-8"))
