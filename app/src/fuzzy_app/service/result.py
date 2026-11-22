"""Result type returned by every service method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Result(Generic[T]):
    """Outcome of a service call: either a value or a readable error text."""

    ok: bool
    value: T | None = None
    error: str | None = None

    @staticmethod
    def success(value: T | None = None) -> Result[T]:
        """Successful result carrying ``value``."""
        return Result(True, value, None)

    @staticmethod
    def failure(message: str) -> Result[T]:
        """Failed result with a message intended for the user."""
        return Result(False, None, message)
