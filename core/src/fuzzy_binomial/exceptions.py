"""Exception hierarchy of the library."""

from __future__ import annotations


class FuzzyError(Exception):
    """Base class for all library errors."""


class InvalidParameterError(FuzzyError, ValueError):
    """Invalid argument (n, p, ranges, counts, metric names...)."""


class InvalidFuzzyNumberError(FuzzyError, ValueError):
    """Malformed discrete fuzzy number (empty, NaN, mu outside [0, 1]...)."""


class FuzzyZeroDivisionError(FuzzyError, ZeroDivisionError):
    """Division by a fuzzy number whose support contains only zero."""


class ClusteringError(FuzzyError, ValueError):
    """Invalid clustering input (k, distance matrix) or state."""


class SerializationError(FuzzyError, ValueError):
    """Cannot serialize or deserialize an object."""
